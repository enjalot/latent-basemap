"""Read-only audit of current immutable jobs and producer dependencies."""
from .common import *
from .scheduler_phase_v3 import validate
from collections import defaultdict, Counter


def run():
    contract = read(ROOT/'campaign.json')
    previous_path = ROOT/'reports/queue-preflight-20261024T2137Z-v2.json'
    previous = read(previous_path)
    jobs, errors = {}, []
    producers = defaultdict(list)
    for p in (ROOT/'queue').glob('*.json'):
        item = read(p); identifier = item['id']
        if (ROOT/'queue-cancelled'/p.name).exists() or (ROOT/'jobs'/identifier/'receipt.json').exists():
            continue
        try:
            assert bind(item['job']['path']) == item['job']
            spec = read(item['job']['path']); validate(spec, contract)
        except Exception as exc:
            errors.append(dict(job=identifier, error=repr(exc))); continue
        jobs[identifier] = (item, spec)
        for output in spec['expected_outputs']:
            producers[output].append(identifier)
        producers[str(ROOT/'jobs'/identifier/'receipt.json')].append(identifier)
    implicit = {}
    for entry in previous['implicit_exports_resolved']:
        identifier = entry['producer_job']
        if identifier not in jobs:
            continue
        assert bind(entry['producer_core']['path']) == entry['producer_core']
        assert jobs[identifier][0]['job'] == entry['producer_spec']
        implicit[entry['artifact']] = entry
    extension_path = ROOT/'registrations/queue-side-exports-r06-v1.json'
    extension = read(extension_path)
    assert extension['status'] == 'audited'
    extra_path = ROOT/'registrations/queue-side-exports-r07-4m-v1.json'
    extra = read(extra_path); assert extra['status'] == 'audited'
    for entry in extension['entries'] + extra['entries']:
        identifier = entry['producer_job']
        if identifier not in jobs:
            continue
        for key in ['producer_core', 'fit_export_core', 'fit_registration', 'parent_fit']:
            assert bind(entry[key]['path']) == entry[key]
        assert jobs[identifier][0]['job'] == entry['producer_spec']
        implicit[entry['artifact']] = entry
    missing, failed, resolved = [], [], []
    edges = defaultdict(set)
    for identifier, (item, spec) in jobs.items():
        for dep in item['dependencies']:
            p = Path(dep)
            if p.exists():
                if p.suffix == '.json':
                    data = read(p)
                    if isinstance(data, dict) and data.get('status') in ['failed','rejected','aborted','error']:
                        failed.append(dict(job=identifier, dependency=dep, status=data['status']))
                continue
            owners = producers.get(dep, [])
            if not owners and dep in implicit:
                owners = [implicit[dep]['producer_job']]
                resolved.append(implicit[dep])
            if not owners:
                missing.append(dict(job=identifier, dependency=dep))
            else:
                edges[identifier].update(owners)
    duplicates = [dict(artifact=p, producers=sorted(set(ids))) for p, ids in producers.items()
                  if len(set(ids)) > 1 and not Path(p).exists()]
    visited, stack, cycles = set(), [], []
    def visit(identifier):
        if identifier in stack:
            cycles.append(stack[stack.index(identifier):]+[identifier]); return
        if identifier in visited:
            return
        stack.append(identifier)
        for dependency in sorted(edges[identifier]):
            visit(dependency)
        stack.pop(); visited.add(identifier)
    for identifier in sorted(jobs):
        visit(identifier)
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    out = ROOT/'reports'/('queue-preflight-'+stamp+'-v5.json')
    unresolved = bool(errors or missing or failed or duplicates or cycles)
    result = dict(status='needs_review' if unresolved else 'passed', observed_utc=now(),
        pending_jobs=len(jobs), active_spec_validation_errors=errors, missing_producers=missing,
        pending_dependencies_on_failed_json=failed, duplicate_pending_producers=duplicates,
        dependency_cycles=cycles, implicit_exports_resolved=list({x['artifact']:x for x in resolved}.values()),
        implicit_export_categories=dict(Counter(x['kind'] for x in {x['artifact']:x for x in resolved}.values())),
        previous_bound_side_export_audit=bind(previous_path), additional_side_exports=[bind(extension_path), bind(extra_path)], source=bind(Path(__file__)),
        interpretation='Read-only queue/producer audit. Missing scheduler receipts are resolved automatically to live queued jobs. Previously audited side exports require unchanged producer code and spec bindings. No numerical success is inferred.')
    write(out, result)
    print(json.dumps(dict(path=str(out), status=result['status'], pending_jobs=len(jobs),
        invalid_specs=len(errors), missing=len(missing), failed_dependencies=len(failed),
        duplicates=len(duplicates), cycles=len(cycles), missing_examples=missing[:8])), flush=True)


if __name__ == '__main__':
    run()
