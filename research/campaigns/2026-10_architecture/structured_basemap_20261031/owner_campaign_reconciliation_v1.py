"""Read-only resource and file inventory for campaign closeout.

This does not certify scientific completion, re-run models, open dataset rows,
retire files, or alter the queue. A snapshot while jobs run is explicitly
provisional. Required artifact hashes and scientific scope still need their
per-question completion reviews and the final independent audit.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import resource
import shutil
import stat
import subprocess
import time

from .durable_common import ROOT, bind, immutable


def load_snapshot(path):
    raw = path.read_bytes()
    return json.loads(raw), dict(path=str(path), sha256=hashlib.sha256(raw).hexdigest())


def process(pid):
    """A state-file PID alone is not evidence of a live campaign worker."""
    if not isinstance(pid, int) or pid <= 0:
        return dict(pid=pid, exists=False)
    try:
        command = (Path('/proc')/str(pid)/'cmdline').read_bytes().replace(b'\0', b' ').decode()
        fields = (Path('/proc')/str(pid)/'stat').read_text().rsplit(')', 1)[1].split()
        return dict(pid=pid, exists=True, command=command, state=fields[0],
                    start_ticks=int(fields[19]), CPU_ticks=int(fields[11])+int(fields[12]),
                    campaign_command='structured_basemap_20261031' in command,
                    live=fields[0] not in ('Z', 'X'))
    except (FileNotFoundError, ProcessLookupError):
        return dict(pid=pid, exists=False)


def amount(row):
    return dict(gpu_stage_seconds=float(row.get('gpu_stage_seconds', 0)),
                cpu_seconds=float(row.get('charged_cpu_seconds', row.get('cpu_seconds', 0))))


def campaign_processes():
    found = []
    for path in Path('/proc').iterdir():
        if not path.name.isdigit() or int(path.name) == os.getpid():
            continue
        try:
            argv = (path/'cmdline').read_bytes().decode().split('\0')
        except (FileNotFoundError, ProcessLookupError, PermissionError):
            continue
        if any(a == '-m' and argv[i+1].startswith('experiments.structured_basemap_20261031.')
               for i,a in enumerate(argv[:-1])):
            observed = process(int(path.name))
            if observed.get('live'):
                found.append(observed)
    return found


def inventory(root):
    """Stat owned files without following symlinks or reading scientific arrays."""
    rows, vanished, seen = [], [], set()
    physical = 0
    for folder, dirs, files in os.walk(root, followlinks=False):
        dirs.sort()
        for name in sorted(files):
            path = Path(folder)/name
            try:
                s = path.lstat()
            except FileNotFoundError:
                vanished.append(str(path))
                continue
            link = stat.S_ISLNK(s.st_mode)
            if not link and not stat.S_ISREG(s.st_mode):
                continue
            inode = (s.st_dev, s.st_ino)
            unique = inode not in seen
            if unique:
                physical += s.st_blocks*512
                seen.add(inode)
            relative = path.relative_to(root)
            rows.append(dict(path=str(path), bytes=s.st_size, allocated_bytes=s.st_blocks*512,
                inode=list(inode), counted_inode=unique, symlink=link,
                link_target=os.readlink(path) if link else None,
                area='scratch' if 'scratch' in relative.parts else
                     'retained' if 'retained' in relative.parts else 'other'))
    return dict(root=str(root), files=rows, unique_allocated_bytes=physical,
                vanished_during_scan=vanished,
                scope='Current file presence and stat sizes, not a historical storage peak or payload hash audit. Symlink targets are not traversed.')


def reconcile():
    run = ROOT/'owner-execution'
    started = datetime.now(timezone.utc).isoformat()
    totals = defaultdict(lambda: dict(gpu_stage_seconds=0., cpu_seconds=0.))
    records, receipt_ids, receipt_paths, issues = [], defaultdict(list), [], []
    paths = [(p, 'legacy_task') for p in sorted((ROOT/'jobs').glob('*/receipt.json'))]
    paths += [(p, 'owner_task') for p in sorted((run/'jobs').glob('*/receipt.json'))]
    paths += [(p, 'administrative') for p in sorted((ROOT/'accounting').glob('*.json'))]
    for path, origin in paths:
        row, binding = load_snapshot(path)
        phase = row.get('phase', 'unspecified')
        charge = amount(row)
        if any(v < 0 for v in charge.values()):
            issues.append(dict(kind='negative_charge', file=binding))
        for key, value in charge.items():
            totals[phase][key] += value
        entry = dict(binding=binding, origin=origin, phase=phase,
                     card=row.get('card_id', row.get('pending_card_id')), bucket=row.get('bucket_id'),
                     id=row.get('id'), status=row.get('status'), charges=charge,
                     charge_basis={k:row[k] for k in ('basis','accounting','conservative','note','notes',
                         'measured_child_cpu_seconds','reason','components') if k in row})
        if origin != 'administrative':
            receipt_paths.append(str(path))
            receipt_ids[(phase, row.get('id'))].append(str(path))
            entry['producer_bindings'] = {}
            for key in ('spec', 'result'):
                b = row.get(key)
                if not isinstance(b, dict) or not {'path','sha256'} <= b.keys():
                    continue
                target = Path(b['path'])
                observed = bind(target) if target.is_file() else None
                exact = observed == {'path':b['path'], 'sha256':b['sha256']}
                entry['producer_bindings'][key] = dict(expected=b, observed=observed, exact=exact)
                if not exact:
                    issues.append(dict(kind='receipt_binding_missing_or_changed', receipt=binding, field=key, expected=b))
        records.append(entry)
    duplicate_ids = {str(k):v for k,v in receipt_ids.items() if len(v) > 1}
    states = []
    for folder in (ROOT/'jobs', run/'jobs'):
        for path in sorted(folder.glob('*/state.json')):
            row, binding = load_snapshot(path)
            if row.get('status') != 'running':
                continue
            observed = process(row.get('pid'))
            states.append(dict(binding=binding, task=path.parent.name, process=observed,
                receipt_exists=(path.parent/'receipt.json').is_file()))
    services = {}
    for unit in ('basemap-structured-owner-20261101.service', 'basemap-structured-owner-brief.timer'):
        p = subprocess.run(['systemctl','--user','show',unit,'-p','ActiveState','-p','SubState','-p','MainPID'],
                           capture_output=True, text=True, timeout=10)
        services[unit] = dict(returncode=p.returncode, properties=dict(
            line.split('=',1) for line in p.stdout.splitlines() if '=' in line), error=p.stderr)
    pending = []
    for folder in (ROOT/'queue', run/'queue'):
        jobs = ROOT/'jobs' if folder == ROOT/'queue' else run/'jobs'
        for path in sorted(folder.glob('*.json')):
            row, binding = load_snapshot(path)
            if 'id' in row and not (jobs/row['id']/'receipt.json').exists():
                pending.append(dict(spec=binding, id=row['id'], phase=row.get('phase'),
                                    dependencies=row.get('dependencies', [])))
    ledger, ledger_binding = load_snapshot(ROOT/'ledger.json')
    state, state_binding = load_snapshot(ROOT/'state.json')
    artifacts = {phase:inventory(ROOT/('phase-'+phase.lower())) for phase in ('A','B')}
    live_processes = campaign_processes()
    receipt_paths_after = sorted(str(p) for folder in (ROOT/'jobs',run/'jobs') for p in folder.glob('*/receipt.json'))
    changed_sources = [r['binding']['path'] for r in records
                       if not Path(r['binding']['path']).is_file() or bind(r['binding']['path']) != r['binding']]
    limits = dict(A=dict(gpu_stage_seconds=16*3600, cpu_seconds=180*3600),
                  B=dict(gpu_stage_seconds=48*3600, cpu_seconds=240*3600))
    holds = ledger.get('phase_B_live_accounting', {}).get('unmeasured_external_holds', {})
    hold_totals = dict(gpu_stage_seconds=sum(x.get('gpu_seconds',0) for x in holds.values()),
                       cpu_seconds=sum(x.get('cpu_seconds',0) for x in holds.values()))
    return dict(schema='campaign-reconciliation-v1', started_utc=started,
        ended_utc=datetime.now(timezone.utc).isoformat(), scientific_completion_certified=False,
        snapshot_while_work_may_continue=True, settled_recorded_charges=dict(totals), limits=limits,
        recorded_charges_within_limits={p:all(totals[p][k] <= v for k,v in cap.items()) for p,cap in limits.items()},
        B_settled_plus_external_allowances={k:totals['B'][k]+hold_totals[k] for k in hold_totals},
        costs_excluded_from_settled_totals='Live tasks, snapshot execution itself and unmetered model/tool/startup overhead. Historical conservative charges are retained at their recorded amounts; totals are not all measured CPU.',
        external_allowances=dict(records=holds, totals=hold_totals,
            scope='Existing unmeasured allowances, not receipts or proven upper bounds; no refund or duplicate charge.'),
        charge_records=records, duplicate_task_receipt_ids=duplicate_ids, binding_issues=issues,
        observer_source=bind(Path(__file__).resolve()),
        receipt_set_unchanged_during_scan=sorted(receipt_paths)==receipt_paths_after,
        charge_sources_changed_during_scan=changed_sources,
        running_states_and_process_observations=states, pending_specs=pending, service_observations=services,
        live_campaign_module_processes=live_processes,
        quiescent_observed=not states and not pending and not live_processes and not changed_sources and all(
            s['returncode']==0 and s['properties'].get('ActiveState')=='inactive' for s in services.values()),
        artifacts=artifacts, free_bytes={v:shutil.disk_usage(v).free for v in ('/data','/data2')},
        volume_floors_satisfied=all(shutil.disk_usage(v).free >= 60*1024**3 for v in ('/data','/data2')),
        ledger=ledger_binding, state=state_binding,
        inherited_cost_scope='Existing producer costs are not charged again. Ledger inherited_costs is not a complete inventory of inherited information or unknown historical production costs; retain per-question disclosures.',
        remaining_audit_scope=['Independent scientific completion and exact original consumer coverage',
            'Required retained artifact hashes and justified retirements in per-question records',
            'Historical memory/storage peaks and inherited/external unmeasured costs retain stated limitations',
            'Final quiescence, pending queue dispositions and final administrative charge reconciliation'])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('--require-quiescent', action='store_true')
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError('Use a distinct immutable snapshot path: '+str(args.output))
    started = time.process_time()
    result = reconcile()
    result['observer_CPU_seconds_before_publication'] = time.process_time()-started
    result['observer_peak_RSS_bytes'] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024
    immutable(args.output, result)
    print(json.dumps(dict(output=bind(args.output), totals=result['settled_recorded_charges'],
        pending_specs=len(result['pending_specs']), running_states=len(result['running_states_and_process_observations']),
        binding_issues=len(result['binding_issues']), duplicate_task_ids=len(result['duplicate_task_receipt_ids']),
        quiescent=result['quiescent_observed'], CPU_seconds=time.process_time()-started)))
    if args.require_quiescent and not result['quiescent_observed']:
        raise SystemExit('Snapshot retained; final quiescence has not been established.')


if __name__ == '__main__':
    main()
