"""Read-only evidence and resource inventory; pending work cannot pass closeout."""
from .common import *
from .scheduler import alive, disk_used, memory_available
from collections import Counter, defaultdict
import ast
import shutil
import time


REQUIRED = {
    'training_work': [
        'support-update-factorial-v1', 'common-horizon-prefix-v3',
        'rank-sampling-controls-v1', 'neural-control-density-v1',
        'neural-score-identity-audit-v1'],
    'fresh_confirmation': ['fresh-query-identity-audit-v1',
                           'actual4m-seed-effect-audit-v1',
                           'fresh-primary-confirmation-v2'],
    'hard_query_routing': ['matched-cost-routing-oracle-v1',
                          'learned-routing-v1', 'router-prediction-diagnostics-v1'],
    'umap_mechanisms': ['umap-window-fit-review-v1', 'umap-window-evaluation-v1',
                       'umap-work-evaluation-v1', 'umap-control-density-v1'],
    'composition_cost_dimension': ['density-halving-retrieval-v1',
        'composition-density-regions-v1', 'local-request-costs-v1',
        'construction-cost-inventory-v1', 'dimensional-halving-comparison-v1'],
}


class Sources:
    def __init__(self):
        self.snapshots = {}
        self.imports = {}
        self.verified_objects = set()

    def snapshot(self, binding):
        path = binding['path']
        if path not in self.snapshots:
            value = read(path)
            digest = hashlib.sha256(json.dumps(value['files'], sort_keys=True).encode()).hexdigest()
            assert digest == value['identity_sha256'] == binding['identity_sha256']
            self.snapshots[path] = value
        return self.snapshots[path]

    def source(self, digest):
        path = ROOT/'code/objects'/digest
        if digest not in self.verified_objects:
            assert sha(path) == digest
            self.verified_objects.add(digest)
        return path.read_text()

    def dependencies(self, relative, digest):
        key = (relative, digest)
        if key not in self.imports:
            package = relative.removesuffix('.py').replace('/', '.').split('.')[:-1]
            modules = []
            for node in ast.walk(ast.parse(self.source(digest))):
                if isinstance(node, ast.Import):
                    modules.extend(a.name for a in node.names)
                elif isinstance(node, ast.ImportFrom):
                    base = '.'.join(package[:len(package)-node.level+1]) if node.level else ''
                    base = '.'.join(v for v in [base, node.module] if v)
                    modules.append(base)
                    modules.extend(base+'.'+a.name for a in node.names if a.name != '*')
            self.imports[key] = modules
        return self.imports[key]

    def closure(self, entries, files):
        todo = list(entries)
        seen = set()
        while todo:
            relative = todo.pop()
            if relative in seen or relative not in files:
                continue
            seen.add(relative)
            for ancestor in Path(relative).parents:
                package_init = str(ancestor/'__init__.py')
                if package_init in files:
                    todo.append(package_init)
            for module in self.dependencies(relative, files[relative]):
                candidates = [module.replace('.', '/')+'.py',
                              module.replace('.', '/')+'/__init__.py']
                # The qualified neural runner adds this explicit directory to sys.path.
                if '.' not in module:
                    candidates.append('experiments/sandbox/'+module+'.py')
                todo.extend(p for p in candidates if p in files)
        return seen

    def review(self, path, receipt):
        before = self.snapshot(receipt['source_snapshot_before'])['files']
        after = self.snapshot(receipt['source_snapshot_after'])['files']
        changed = sorted(p for p in before.keys() | after.keys() if before.get(p) != after.get(p))
        assert changed == sorted(receipt['source_files_changed_during_job'])
        spec_path = path.parent/'spec.json'
        spec = read(spec_path)
        assert hashlib.sha256(json.dumps(spec, sort_keys=True).encode()).hexdigest() == receipt['spec_sha256']
        entries = []
        for i, value in enumerate(spec['argv']):
            if i and spec['argv'][i-1] == '-m':
                entries.append(value.replace('.', '/')+'.py')
            elif value.endswith('.py'):
                candidate = Path(value)
                if candidate.is_absolute() and candidate.is_relative_to(REPO):
                    entries.append(str(candidate.relative_to(REPO)))
        assert entries and all(p in before for p in entries), (receipt['id'], entries)
        reached = self.closure(entries, before) | self.closure(entries, after)
        overlap = sorted(set(changed) & reached)
        return dict(job=receipt['id'], receipt=bind(path), entry_files=entries,
            reachable_files=len(reached), changed_files=changed,
            changed_statically_reachable_files=overlap,
            status='requires_review' if overlap else 'passed',
            before=receipt['source_snapshot_before'], after=receipt['source_snapshot_after'])


def frozen_source_bindings():
    found = defaultdict(set)
    def walk(value, origin):
        if isinstance(value, dict):
            if (isinstance(value.get('path'), str) and value['path'].endswith('.py')
                    and isinstance(value.get('sha256'), str)):
                found[(value['path'], value['sha256'])].add(origin)
            for child in value.values():
                walk(child, origin)
        elif isinstance(value, list):
            for child in value:
                walk(child, origin)
    for path in sorted((ROOT/'registrations').glob('*.json')):
        walk(read(path), path.name)
    rows = []
    old = read(ROOT/'registrations/density-halving-scoring-v1.json')
    new_path = ROOT/'registrations/density-halving-scoring-v2.json'
    new = read(new_path)
    superseded = {(old[k]['path'], old[k]['sha256']): new[k] for k in ['source', 'scorer']}
    for (path, digest), origins in sorted(found.items()):
        current = bind(path) if Path(path).exists() else None
        status = 'passed' if current == dict(path=path, sha256=digest) else 'requires_review'
        record = dict(binding=dict(path=path, sha256=digest), registrations=sorted(origins),
                      current=current, status=status)
        if status != 'passed' and (path, digest) in superseded:
            # Explicit historical exception, not a blanket acceptance of stale hashes.
            assert origins == {'density-halving-scoring-v1.json'}
            assert current == superseded[(path, digest)] and 'v1' in new['amendment']
            retained = ROOT/'code/objects'/digest
            assert sha(retained) == digest
            for case in old['cases']:
                identifier = 'composition-score-'+case['key']
                assert not (ROOT/'queue'/f'{identifier}.json').exists()
                assert (ROOT/'queue-cancelled'/f'{identifier}.json').exists()
                assert read(ROOT/'jobs'/identifier/'receipt.json')['status'] == 'failed'
            record.update(status='superseded_with_retained_source', retained_source=bind(retained),
                          amendment=bind(new_path))
        rows.append(record)
    return rows


def main():
    started = time.perf_counter()
    sources = Sources()
    receipts = []
    source_reviews = []
    failed = []
    for path in sorted((ROOT/'jobs').glob('*/receipt.json')):
        value = read(path)
        receipts.append(value)
        if value['status'] == 'complete':
            source_reviews.append(sources.review(path, value))
        else:
            failed.append(dict(job=value['id'], receipt=bind(path), reason=value.get('reason'),
                               active=(ROOT/'queue'/f"{value['id']}.json").exists()))
    active = []
    output_errors = []
    for path in sorted((ROOT/'queue').glob('*.json')):
        entry = read(path)
        spec = read(checked(entry['spec']))
        folder = ROOT/'jobs'/spec['id']
        rp, sp = folder/'receipt.json', folder/'state.json'
        state = read(rp) if rp.exists() else read(sp) if sp.exists() else {}
        status = state.get('status', 'waiting_dependencies')
        live = None
        if status == 'running':
            live = bool(alive(state.get('controller', {})) and alive(state.get('child', {})))
            if not live:
                status = 'requires_live_process_review'
        active.append(dict(job=spec['id'], queue=bind(path), status=status, verified_live=live,
                           reason=state.get('reason'), elapsed_seconds=state.get('elapsed_seconds', 0)))
        if status == 'complete':
            for output in spec['expected_outputs']:
                if not Path(output).exists():
                    output_errors.append(dict(job=spec['id'], missing=output))
    required = {}
    for track, names in REQUIRED.items():
        required[track] = []
        for name in names:
            path = ROOT/'reports'/f'{name}.json'
            required[track].append(dict(name=name, status=read(path).get('status') if path.exists() else 'missing',
                                        evidence=bind(path) if path.exists() else None))
    bindings = frozen_source_bindings()
    campaign = read(ROOT/'campaign.json')
    completed_cpu = sum(v.get('charged_cpu_seconds', v.get('cpu_seconds', 0)) for v in receipts)
    completed_gpu = sum(v.get('gpu_stage_seconds', 0) for v in receipts)
    completed_wall = sum(v.get('wall_seconds', 0) for v in receipts)
    cpu_live_upper, gpu_live, reserved_memory = 0., 0., 0.
    for value in active:
        if value['status'] == 'running':
            spec = read(ROOT/'jobs'/value['job']/'spec.json')
            cpu_live_upper += value['elapsed_seconds']*(spec['threads']+1)
            gpu_live += value['elapsed_seconds'] if spec['gpu'] else 0.
            reserved_memory += spec['memory_gib']
    counts = dict(Counter(v['status'] for v in active))
    evidence_finished = all(v['status'] in ['complete', 'passed'] for rows in required.values() for v in rows)
    source_ok = (all(v['status'] == 'passed' for v in source_reviews)
                 and all(v['status'] != 'requires_review' for v in bindings))
    no_work_pending = all(v['status'] == 'complete' for v in active)
    audit_passed = evidence_finished and source_ok and no_work_pending and not output_errors
    timestamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S.%fZ')
    path = ROOT/'audits/completion-v1'/f'{timestamp}.json'
    value = dict(schema='scale-explained-completion-audit-v1', status='passed' if audit_passed else 'pending',
        source=bind(__file__), campaign=bind(ROOT/'campaign.json'), required_reports=required,
        numerical_work_complete=no_work_pending, all_required_reports_complete=evidence_finished,
        evidence_ready_for_final_synthesis=audit_passed,
        human_synthesis_required='Review full-budget results, cost scope, negative gates and remaining limitations before marking the goal complete.',
        counts=counts, active_jobs=active, missing_completed_outputs=output_errors,
        retained_failed_attempts=failed, source_review_passed=source_ok,
        source_reviews=source_reviews, frozen_python_bindings=bindings,
        source_review_scope='Conservative static imports in both retained source snapshots, including function-local imports and parent package initializers; registered Python source hashes also checked. Dynamic imports outside these bindings and external packages rely on each numerical producer\'s own runtime and qualification receipts. This is not a runtime import trace.',
        resources=dict(retained_receipt_count=len(receipts), charged_CPU_core_hours=completed_cpu/3600,
            GPU_stage_hours=completed_gpu/3600, summed_job_wall_hours=completed_wall/3600,
            live_CPU_core_hours_upper_estimate=cpu_live_upper/3600,
            live_GPU_stage_hours=gpu_live/3600, live_reserved_memory_GiB=reserved_memory,
            allocated_campaign_bytes=disk_used(ROOT), host_available_bytes=memory_available(),
            free_bytes={str(p):shutil.disk_usage(p).free for p in [ROOT, Path('/')]},
            cap=campaign['resources'],
            scope='Retained campaign scheduler receipts include failed jobs exactly once; live estimates are separate. Historical construction ancestry is separate. Metadata orchestration outside scheduled jobs is not included in these resource totals.'),
        created_utc=now(), audit_elapsed_seconds=time.perf_counter()-started)
    immutable(path, value)
    write(ROOT/'audits/completion-latest.json', dict(status=value['status'], audit=bind(path), updated_utc=now()))
    print(json.dumps(dict(path=str(path), status=value['status'], counts=counts,
                          source_review_passed=source_ok, resources=value['resources'])))


if __name__ == '__main__':
    main()
