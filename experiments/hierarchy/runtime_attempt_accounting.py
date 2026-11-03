"""Audit attempt lineage, live resources and retained evidence without scoring."""
from collections import Counter
from datetime import datetime, timezone
import os
from pathlib import Path
import shutil
import subprocess
import time

from hierarchy_common import H, C, checked, guard, now, read, sha, write, process_identity

OUT = H / os.environ.get('HIERARCHY_ACCOUNTING_NAME', 'runtime-attempt-accounting-v1')


def check():
    guard(float(os.environ['HIERARCHY_STUDY_DEADLINE']))


def alive(expected):
    actual = process_identity(expected['pid'])
    return actual if actual and actual['start_ticks'] == expected['start_ticks'] and actual['state'] != 'Z' else None


def units():
    listing = subprocess.check_output(['systemctl', '--user', 'list-units', '--all', '--type=service',
        '--no-legend', '--plain', '--no-pager', 'hierarchy*'], text=True)
    names = [line.split()[0] for line in listing.splitlines() if line.strip()]
    if not names:
        return []
    output = subprocess.check_output(['systemctl', '--user', 'show', *names,
        '--property=Id', '--property=MainPID', '--property=CPUUsageNSec', '--property=MemoryPeak',
        '--property=ActiveState', '--property=LoadState', '--property=ActiveEnterTimestamp',
        '--property=InactiveEnterTimestamp'], text=True)
    return [dict(line.split('=', 1) for line in block.splitlines() if '=' in line)
            for block in output.strip().split('\n\n') if block.strip()]


def run():
    started = time.monotonic()
    contract = read(H / 'contract.json')
    contract_sha = sha(H / 'contract.json')
    bindings = {str(H / 'contract.json'): contract_sha}
    issues = []
    prelaunch_failures = []
    for path in sorted(H.glob('*/prelaunch-failure.json')):
        failure = read(path)
        prelaunch_failures.append({'study': path.parent.name, 'receipt_sha256': sha(path), **failure})
    admitted_manifests = {read(p)['release_manifest_sha256'] for p in H.glob('*/launch.json')}
    releases = {}
    for manifest_path in sorted(H.glob('code*/manifest.json')):
        check()
        digest = sha(manifest_path)
        entries = read(manifest_path)
        bad = []
        for name, expected in entries.items():
            path = manifest_path.parent / name
            if not path.is_file() or sha(path) != expected:
                bad.append(name)
        record = {'path': str(manifest_path), 'files': len(entries), 'sha256': digest, 'changed_or_missing': bad}
        releases.setdefault(digest, []).append(record)
        known_prelaunch = [r for r in prelaunch_failures if r['release_manifest_sha256'] == digest]
        preserved_nonadmitted_failure = bool(bad == ['manifest.json'] and len(known_prelaunch) == 1
            and digest not in admitted_manifests and entries['manifest.json'] ==
            known_prelaunch[0]['empty_self_entry_sha256'] ==
            'e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855')
        record['preserved_nonadmitted_prelaunch_failure'] = preserved_nonadmitted_failure
        if bad and not preserved_nonadmitted_failure:
            issues.append({'kind': 'release_integrity', **record})
    write(OUT / 'release-integrity.json', releases)
    service_records = units()
    progress = read(H / 'progress.json')
    services_by_pid = {int(r.get('MainPID', '0')): r for r in service_records if int(r.get('MainPID', '0')) > 0}
    services_by_name = {r['Id']: r for r in service_records}
    attempts = []
    active_groups = set()
    known_controllers = set()
    for launch_path in sorted(H.glob('*/launch.json')):
        check()
        folder = launch_path.parent
        launch = read(launch_path)
        record = {'study': folder.name, 'launch_utc': launch['utc'], 'launch_sha256': sha(launch_path),
                  'controller_identity': launch['controller'], 'worker_identity': launch['worker'],
                  'deadline_timestamp': launch['deadline_timestamp'],
                  'release_manifest_sha256': launch['release_manifest_sha256']}
        if launch['contract_sha256'] != contract_sha:
            issues.append({'study': folder.name, 'kind': 'contract_changed'})
        if launch['release_manifest_sha256'] not in releases:
            issues.append({'study': folder.name, 'kind': 'unresolved_code_manifest'})
        if launch['deadline_timestamp'] > contract['fit_cutoff_timestamp']:
            issues.append({'study': folder.name, 'kind': 'deadline_exceeds_original_fit_cutoff'})
        controller, worker = alive(launch['controller']), alive(launch['worker'])
        if not (folder / 'terminal.json').exists() and (not controller or not worker):
            # Completion can race a process observation. Recheck the same identity,
            # without interpreting observation loss as a restart authorization.
            time.sleep(.2)
            controller, worker = alive(launch['controller']), alive(launch['worker'])
        if (folder / 'terminal.json').exists():
            terminal = read(folder / 'terminal.json')
            record.update(status=terminal['status'], terminal_sha256=sha(folder / 'terminal.json'),
                          terminal_utc=terminal['utc'], monitor_wall_seconds_including_wait=terminal['seconds'],
                          peak_group_RSS_bytes=terminal.get('peak_group_RSS_bytes'),
                          GPU_used=terminal.get('GPU_used'), returncode=terminal.get('returncode'))
            for key in ['minimum_available_host_bytes', 'minimum_free_bytes']:
                if key in terminal:
                    record[key] = terminal[key]
            if terminal['status'] == 'complete':
                if not (folder / 'summary.json').exists() or sha(folder / 'summary.json') != terminal['summary_sha256']:
                    issues.append({'study': folder.name, 'kind': 'summary_missing_or_changed'})
                else:
                    summary = read(folder / 'summary.json')
                    record['summary_sha256'] = terminal['summary_sha256']
                    record['worker_timing_fields'] = {key: summary[key] for key in
                        ['seconds', 'active_seconds', 'seconds_including_queue'] if key in summary}
                    if summary['status'] != 'complete' or terminal['returncode'] != 0:
                        issues.append({'study': folder.name, 'kind': 'invalid_success_terminal'})
                if worker:
                    issues.append({'study': folder.name, 'kind': 'worker_live_after_success_terminal'})
            else:
                record['failure_trace'] = terminal.get('error')
                record['stop_reason'] = read(folder / 'stop-reason.json') if (folder / 'stop-reason.json').exists() else None
                if worker:
                    issues.append({'study': folder.name, 'kind': 'worker_live_after_failure_terminal'})
        else:
            record['status'] = 'live_or_waiting' if controller and worker else 'observation_unresolved'
            record['observed_controller'] = controller
            record['observed_worker'] = worker
            if not controller or not worker:
                issues.append({'study': folder.name, 'kind': 'live_attempt_observation_unresolved'})
            if controller:
                known_controllers.add(controller['pid'])
                active_groups.add(controller['process_group'])
            if worker:
                active_groups.add(worker['process_group'])
            if (folder / 'resource-progress.json').exists():
                resource = read(folder / 'resource-progress.json')
                record['resource_monitor_utc'] = resource['utc']
                record['peak_group_RSS_bytes'] = resource['peak_group_RSS_bytes']
                record['minimum_available_host_bytes'] = resource['minimum_available_host_bytes']
                record['minimum_free_bytes'] = resource['minimum_free_bytes']
        unit_name = progress['studies'].get(folder.name, {}).get('unit')
        service = services_by_pid.get(launch['controller']['pid']) if controller else services_by_name.get(unit_name)
        if service:
            record['systemd_observation'] = service
        attempts.append(record)
    live_processes = []
    unrelated_script_processes = []
    allowed_thread_keys = ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMBA_NUM_THREADS', 'NUMEXPR_NUM_THREADS']
    for proc in Path('/proc').iterdir():
        if not proc.name.isdigit():
            continue
        pid = int(proc.name)
        ident = process_identity(pid)
        if not ident or ident['state'] == 'Z':
            continue
        try:
            cmdline = (proc / 'cmdline').read_bytes().split(b'\0')
            exact_scripts = [x.decode('utf8', 'replace') for x in cmdline
                             if x.startswith(str(H / 'code-v').encode()) and x.endswith(b'.py')]
            if ident['process_group'] not in active_groups:
                if exact_scripts:
                    unrelated_script_processes.append({'identity': ident, 'scripts': exact_scripts})
                continue
            status = (proc / 'status').read_text().splitlines()
            rss = int(next(line.split()[1] for line in status if line.startswith('VmRSS:'))) * 1024
            stat = (proc / 'stat').read_text().rsplit(')', 1)[1].split()
            env = dict(x.split(b'=', 1) for x in (proc / 'environ').read_bytes().split(b'\0') if b'=' in x)
            live_processes.append({**ident, 'RSS_bytes': rss, 'CPU_seconds_alive_process':
                (int(stat[11])+int(stat[12])) / os.sysconf('SC_CLK_TCK'),
                'thread_limits': {key: env[key.encode()].decode() for key in allowed_thread_keys if key.encode() in env}})
        except (FileNotFoundError, ProcessLookupError, PermissionError, StopIteration):
            continue
    # A terminal may have appeared during the /proc scan; re-observe before
    # calling a process untracked. Preserve ambiguous observations for review.
    if unrelated_script_processes:
        issues.append({'kind': 'untracked_campaign_script_processes', 'processes': unrelated_script_processes})
    available = guard(float(os.environ['HIERARCHY_STUDY_DEADLINE']))
    live_rss = sum(x['RSS_bytes'] for x in live_processes)
    if live_rss > 96 * 2**30:
        issues.append({'kind': 'live_aggregate_RSS_limit', 'RSS_bytes': live_rss})
    free = {v: shutil.disk_usage(v).free for v in ['/data', '/data2']}
    allocated = int(subprocess.check_output(['du', '-s', '--block-size=1', str(H)], text=True).split()[0])
    if allocated > 60 * 2**30:
        issues.append({'kind': 'campaign_output_upper_bound_exceeded', 'allocated_bytes': allocated})
    prior = C / 'campaign-completion-audit-v1.json'
    prior_receipt = read(prior)
    bindings[str(prior)] = sha(prior)
    retention_path = H / 'prior-evidence-retention-v1/policy.json'
    checked(retention_path, '4b6c0f0da4c07f78908fa88c514db1a2293de03dbb448e6ffac620a20bbc7332')
    retention = read(retention_path)
    bindings[str(retention_path)] = sha(retention_path)
    retained = []
    for path, expected in prior_receipt['evidence_sha256'].items():
        check()
        exists = Path(path).is_file()
        actual = sha(path) if exists else None
        record = {'path': path, 'expected_sha256': expected, 'actual_sha256': actual,
                  'resolution': 'unchanged_in_place' if actual == expected else None}
        policy = retention['entries'].get(path)
        if actual != expected and policy and exists:
            assert policy['expected_prior_sha256'] == expected
            if policy['kind'] == 'historical_library_bytes_archived':
                checked(policy['archive'], expected)
                record.update(resolution='exact_historical_library_archive', archive=policy['archive'])
            elif policy['kind'] == 'mutable_runtime_coordination':
                assert path == '/home/enjalot/code/latent-labs/coordination/gpu-openalex.json'
                checked(policy['producer'], policy['producer_sha256'])
                state = read(path)
                assert state['agent'] == 'openalex' and isinstance(state['current'], list)
                datetime.fromisoformat(state['updated'].replace('Z', '+00:00'))
                record.update(resolution='documented_mutable_runtime_register', original_bytes_preserved=False)
        retained.append(record)
        if record['resolution'] is None:
            issues.append({'kind': 'prior_evidence_not_preserved', 'path': path})
    assert len(retained) == 334
    reclaim_path = C / 'reclamation-20261018-v1/complete.json'
    reclaim = read(reclaim_path)
    bindings[str(reclaim_path)] = sha(reclaim_path)
    gpu = subprocess.check_output(['nvidia-smi', '--query-compute-apps=pid,used_gpu_memory',
                                  '--format=csv,noheader'], text=True).strip()
    write(OUT / 'attempts.json', attempts)
    write(OUT / 'prelaunch-failures.json', prelaunch_failures)
    write(OUT / 'systemd-observations.json', service_records)
    write(OUT / 'live-processes.json', live_processes)
    write(OUT / 'prior-evidence-recheck.json', retained)
    write(OUT / 'input-bindings.json', bindings)
    write(OUT / 'summary.json', {
        'status': 'complete', 'utc': now(), 'seconds': time.monotonic()-started,
        'snapshot_audit_passed': not issues, 'issues': issues,
        'attempts': len(attempts), 'attempt_status_counts': dict(Counter(x['status'] for x in attempts)),
        'additional_prelaunch_failures': len(prelaunch_failures),
        'preserved_nonadmitted_code_failures': sum(r['preserved_nonadmitted_prelaunch_failure']
            for rows in releases.values() for r in rows),
        'code_release_manifests': sum(len(x) for x in releases.values()),
        'live_group_RSS_bytes': live_rss, 'available_host_bytes': available,
        'free_disk_bytes': free, 'campaign_allocated_bytes_upper_bound': allocated,
        'reclaimed_net_allocated_bytes': reclaim['net_allocated_reclamation_bytes'],
        'prior_evidence_files_rehashed': len(retained),
        'prior_retention_resolutions': dict(Counter(x['resolution'] for x in retained)),
        'GPU_process_observation': gpu,
        # The controller updates resource-progress until this worker exits.
        # It is a sampled observation, not an immutable audit output binding.
        'files': {p.name: sha(p) for p in OUT.glob('*.json')
                  if p.name not in ['summary.json', 'resource-progress.json']},
        'scope': 'Snapshot of all campaign launch receipts, frozen releases, terminal/worker integrity, live process groups and preserved prior evidence. Not a completion audit or a claim of continuous resource-limit proof.',
        'cost_interpretation': 'Monitor elapsed includes dependency wait and overlapping work; do not sum it as campaign wall time or compute cost. Worker timing fields retain their original scope. systemd CPU counters are cumulative only for units observed here; absent counters are unknown, not zero. Per-process CPU excludes exited children. RSS sum counts shared mappings more than once. Allocated campaign bytes count unique inodes inside the root, including any externally hardlinked retained inputs, so are a conservative new-output measure.',
        'original_deadlines_unchanged': True, 'production_promotion': False,
    })


if __name__ == '__main__':
    run()
