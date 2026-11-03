"""UNINSTALLED withdrawal-aware complete-roster writer for the reviewed architecture controller.

This module never runs a numerical task or manufactures a reviewer approval.
The complete admission is durable before any queue entry; replay repairs only
missing queue entries with exactly the originally reviewed specifications.
"""
from .durable_common import *
from . import operations_b_v2 as op
from . import architecture_resources as resources
from datetime import timedelta
import math
import fcntl
import resource
import shutil
import signal
import sys
import time


CIRCULAR_SPEC_FIELDS = {'registration', 'admission_review', 'execution_review'}


def passed(binding):
    value = read(checked(binding))
    assert value['status'] == 'passed' and not value['unresolved_material_objections']
    return value


def validate_dependencies(candidates):
    """Future dependencies must join an admitted producer's exact output path."""
    all_specs = resources.committed_specs(candidates)
    edges = {}
    for spec in candidates:
        parents = []
        for dependency in spec.get('dependencies', []):
            producer = dependency.get('producer_task_id')
            if producer is None:
                assert 'sha256' in dependency, 'Existing dependency requires a byte identity'
                checked(dependency)
                continue
            assert 'sha256' not in dependency and producer != spec['id']
            assert producer in all_specs, 'Uncommitted producer'
            assert dependency['path'] in all_specs[producer]['outputs'], 'Dependency is not a producer output'
            receipt = ROOT / 'jobs' / producer / 'receipt.json'
            if receipt.exists():
                assert read(receipt)['status'] == 'complete', 'Failed producer requires a separately reviewed recovery'
                resources.producer_dependency(dependency,candidates)
            parents.append(producer)
        edges[spec['id']] = parents
    # Also include previously admitted dependency edges: new tasks cannot
    # close a cycle through an old incomplete producer.
    for ident, spec in all_specs.items():
        edges.setdefault(ident, [d['producer_task_id'] for d in spec.get('dependencies', []) if 'producer_task_id' in d])
    visiting, complete = set(), set()
    def visit(ident):
        assert ident not in visiting, 'Cyclic production dependency'
        if ident in complete:
            return
        visiting.add(ident)
        for parent in edges.get(ident, []):
            assert parent in all_specs
            visit(parent)
        visiting.remove(ident)
        complete.add(ident)
    for ident in edges:
        visit(ident)


def validate_forecast(registration, specs):
    if specs[0]['kind'] != 'production':
        assert specs[0]['kind'] in ('qualification', 'closeout')
        return None
    binding = registration['measured_forecast']
    forecast = read(checked(binding))
    assert forecast['status'] == 'measured_pending_independent_admission' and forecast['complete_path']
    assert forecast['card_registration'] == specs[0]['card_registration']
    assert set(forecast['required_paths']) <= set(forecast['covered_paths'])
    assert forecast['required_paths'] and forecast['qualification_receipts']
    for evidence in forecast['qualification_receipts']:
        assert read(checked(evidence))['status'] == 'complete'
    by_id = {s['id']: s for s in specs}
    assert set(forecast['task_costs']) == set(by_id), 'Forecast omits or substitutes a task'
    for ident, costs in forecast['task_costs'].items():
        assert costs['variable_headroom'] >= 1.25
        for key in ('gpu_variable_seconds', 'cpu_variable_seconds', 'gpu_fixed_seconds', 'cpu_fixed_seconds'):
            assert math.isfinite(costs[key]) and costs[key] >= 0
        assert costs['measurements'], 'Unmeasured task path'
        for evidence in costs['measurements']:
            checked(evidence)
        gpu = costs['gpu_variable_seconds'] * costs['variable_headroom'] + costs['gpu_fixed_seconds']
        cpu = costs['cpu_variable_seconds'] * costs['variable_headroom'] + costs['cpu_fixed_seconds']
        assert gpu <= by_id[ident]['gpu_seconds_bound'] and cpu <= by_id[ident]['cpu_seconds_bound']
        assert by_id[ident]['measured_forecast'] == binding
    return forecast


def validate_storage(registration, specs, admission_id):
    """Reserve whole remaining admitted lifetimes, not just visible queue files."""
    storage = registration['storage_forecast']
    growth = storage['additional_peak_gib']
    assert math.isfinite(growth) and growth >= max(s['new_disk_gib'] for s in specs)
    assert storage['lifetime_inventory'], 'Missing simultaneous allocation/retirement inventory'
    checked(storage['lifetime_inventory'])
    others = same_card = 0.0
    own_scopes=op.canonical_scopes([p for s in specs for p in s['disk_paths']])
    for path in (ROOT / 'admissions').glob('B-*.json'):
        admission = read(path)
        if admission['id'] == admission_id:
            continue
        prior_specs=[read(checked(b)) for b in admission['specs']]
        retained_specs=[spec for spec in prior_specs if not resources.prelaunch_withdrawn(spec)]
        pending=[spec for spec in retained_specs if not (ROOT/'jobs'/spec['id']/'receipt.json').exists()]
        if pending:
            # Keep complete lifetime growth conservatively for a partially pending
            # admission; a wholly withdrawn no-attempt admission releases none
            # of its historical bytes or charges, only its unused commitment.
            for prior in op.canonical_scopes([p for spec in retained_specs for p in spec['disk_paths']]):
                assert not any(p.is_relative_to(prior) or prior.is_relative_to(p) for p in own_scopes),'Unfinished admissions have overlapping numerical write ownership'
            materialized=max(0,op.scope_bytes(admission['storage_paths'])-admission['initial_storage_scope_bytes'])
            remaining=max(0,admission['storage_incremental_peak_gib']*GIB-materialized)
            others += remaining
            if admission['card_id']==specs[0]['card_id']:
                same_card += remaining
    additional = growth*GIB + others
    assert op.owned_usage('A') <= 6 * GIB
    assert op.owned_usage('B') + additional <= 6 * GIB, 'Remaining phase-B physical commitments'
    assert op.usage() + additional <= 12 * GIB, 'Combined A/B physical commitments'
    card = resources.authority(specs[0])['cards'][specs[0]['card_id']]
    assert op.scope_bytes(resources.card_paths(specs[0]['card_id'], specs)) + growth * GIB + same_card <= card['physical_gib_cap'] * GIB
    free = {volume: shutil.disk_usage(volume).free for volume in ('/data', '/data2')}
    assert free['/data'] >= 60 * GIB and free['/data2'] - additional >= 60 * GIB
    # Only this admission's task scopes earn materialized-growth credit.
    # Older card scopes must not reduce its new reservation.
    paths=[p for s in specs for p in [*s['disk_paths'],str(ROOT/'jobs'/s['id']),
            *(str(ROOT/'code'/b['sha256']) for b in s['sources'])]]
    paths += [str(ROOT/'admissions'/(admission_id+'.json')),
              str(ROOT/'card-clocks'/(specs[0]['card_id']+'.json')),
              *(str(ROOT/'queue'/('gpu' if s['gpu'] else 'cpu')/(s['id']+'.json')) for s in specs)]
    return dict(storage_incremental_peak_gib=growth, other_unmaterialized_bytes=others,
                same_card_unmaterialized_bytes=same_card,storage_paths=sorted(set(paths)),
                initial_storage_scope_bytes=op.scope_bytes(paths),numerical_write_scopes=list(map(str,own_scopes)),free_bytes=free)


def validate_wall(specs):
    remaining = [s for s in resources.committed_specs(specs).values()
                 if not (ROOT / 'jobs' / s['id'] / 'receipt.json').exists()]
    # Full remaining time for running tasks is deliberately conservative.
    serial = sum(s['seconds'] + 20 for s in remaining)
    if remaining:
        stop = min(datetime.fromisoformat(s['deadline_utc']) for s in remaining)
        assert datetime.now(timezone.utc) + timedelta(seconds=serial + 60) < stop, 'Remaining serialized roster cannot close before its earliest stop'
    return serial


def _enqueue(review_path, manifest_path):
    review_binding = bind(review_path)
    review = passed(review_binding)
    assert review['admission_writer'] == bind(__file__)
    assert review['controller_source'] == bind(op.__file__)
    assert review['resource_policy_source'] == bind(resources.__file__)
    core = passed(review['core_review'])
    assert review['core_review'] != review_binding, 'Core and final execution reviews must be distinct'
    assert core['controller_source'] == bind(op.__file__)
    registration_binding = review['registration']
    registration = read(checked(registration_binding))
    assert registration['phase'] == 'B' and registration['status'] == 'registered'
    assert core['registration'] == registration_binding
    assert core['card_registration'] == review['card_registration'] == registration['card_registration']
    for key in ('scientific_roster', 'scorer_roster'):
        assert core[key] == registration[key]
        checked(registration[key])
    manifest = read(manifest_path)
    assert manifest['phase'] == 'B' and manifest['registration'] == registration_binding
    specs = [(checked(b), read(checked(b))) for b in manifest['specs']]
    ids = [s['id'] for _, s in specs]
    assert specs and len(ids) == len(set(ids))
    assert set(ids) == {s['id'] for s in review['permitted_spec_bodies']} == {s['id'] for s in registration['job_roster']}
    assert len(specs) == len(review['permitted_spec_bodies']) == len(registration['job_roster'])
    assert len({s['kind'] for _, s in specs}) == len({s['card_id'] for _, s in specs}) == 1
    admission_id = registration['admission_id']
    assert admission_id.startswith('B-') and '/' not in admission_id and len(admission_id) <= 120
    for path, spec in specs:
        assert path.is_absolute() and path == path.resolve() and path.is_relative_to(ROOT / 'specs')
        assert spec['registration'] == registration_binding and spec['execution_review'] == review_binding
        assert spec['admission_review'] == review['core_review'] and spec['admission_id'] == admission_id
        assert spec['card_registration'] == registration['card_registration'] and spec['sources'] == registration['sources']
        assert {k: v for k, v in spec.items() if k not in CIRCULAR_SPEC_FIELDS} == next(s for s in registration['job_roster'] if s['id'] == spec['id'])
        resources.review_allowlist(spec)
    numerical = [s for _, s in specs]
    forecast = validate_forecast(registration, numerical)
    if forecast is not None:
        assert review['measured_forecast'] == core['measured_forecast'] == registration['measured_forecast']
        assert core['complete_roster_measured_admission'] and review['complete_roster_measured_admission']
    with op.locked('.admission.lock'):
        state = read(ROOT / 'state.json')
        assert state['phase_a_complete'] and state['phase_b_numerical_authorized']
        for _, spec in specs:
            op.validate(spec, check_dependencies=False, allow_unadmitted_clock=True, extra_specs=numerical)
        admission_path = ROOT / 'admissions' / (admission_id + '.json')
        # A committed admission can only be replayed byte-for-byte. Its
        # original storage reservation already covers the missing queues.
        if admission_path.exists():
            record = read(admission_path)
            for key, expected in [('execution_review', review_binding), ('registration', registration_binding),
                                  ('specs', [bind(p) for p, _ in specs]),('id',admission_id),('phase','B'),
                                  ('core_review',review['core_review']),('card_id',numerical[0]['card_id'])]:
                assert record[key] == expected
            assert record['status'] == 'admitted_complete_reviewed_roster'
            assert record['card_clock']==bind(ROOT/'card-clocks'/(numerical[0]['card_id']+'.json'))
            # All failures, including timeout, go directly to the bounded
            # outer recovery handler before any further filesystem work.
            validate_dependencies(numerical)
            serial=validate_wall(numerical)
        else:
            validate_dependencies(numerical)
            serial=validate_wall(numerical)
            assert all(not (ROOT / 'jobs' / ident / 'state.json').exists() for ident in ids), 'A new admission cannot relabel an attempted identity'
            storage = validate_storage(registration, numerical, admission_id)
            card = numerical[0]['card_id']
            clock = ROOT / 'card-clocks' / (card + '.json')
            if not clock.exists():
                immutable(clock, dict(card_id=card, card_registration=registration['card_registration'],
                    first_admitted_numerical_utc=now(), first_admission_id=admission_id,
                    basis='Conservative first durable admission intent, before the atomic admission. A crash before admission keeps this earlier clock; queue delay never resets it.'))
            record = dict(id=admission_id, phase='B', card_id=card,status='admitted_complete_reviewed_roster',
                execution_review=review_binding, core_review=review['core_review'], registration=registration_binding,
                specs=[bind(p) for p, _ in specs], card_clock=bind(clock),
                committed_resources=resources.spending(numerical), retained_gib=resources.retained_commitment(numerical),
                remaining_numerical_serial_seconds=serial,
                scheduling_limitation='Conservative serialization before the earliest remaining deadline can defer unrelated cards. A scheduling rejection is not scientific evidence.',
                created_utc=now(), **storage)
            immutable(admission_path, record)
        # A partially written queue does not release any resource commitment.
        # All subsequent queue writes bind the same complete admission.
        for path, spec in specs:
            immutable(ROOT / 'queue' / ('gpu' if spec['gpu'] else 'cpu') / (spec['id'] + '.json'),
                      dict(spec=bind(path), admission=bind(admission_path)))
        with op.locked('.state.lock'):
            state = read(ROOT / 'state.json')
            state['admitted_tasks'] = sorted(set(state.get('admitted_tasks', [])) | set(ids))
            state.update(updated_utc=now())
            write(ROOT / 'state.json', state)
    return admission_path


def enqueue(review_path, manifest_path):
    """Bounded metadata transaction; interrupted work retains its full charge."""
    state = read(ROOT / 'state.json')
    assert state['phase_a_complete'] and state['phase_b_numerical_authorized']
    start = time.monotonic()
    os.sched_setaffinity(0,{min(os.sched_getaffinity(0))})
    ident = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ') + '-' + str(os.getpid())
    charge = ROOT / 'accounting' / ('B-admission-writer-' + ident + '.json')
    previous = signal.signal(signal.SIGALRM, lambda *_: (_ for _ in ()).throw(TimeoutError('Admission metadata bound')))
    signal.alarm(360)
    metadata_guard=None
    finalization_started=None
    try:
        metadata_guard=(ROOT/'.metadata-budget.lock').open('a')
        fcntl.flock(metadata_guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
        with (ROOT/'.admission.lock').open('a') as guard:
            # Do not occupy an uncharged blocking wait before reservation.
            fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
            assert resources.spending()['cpu_seconds'] + 425 <= (240 - 8) * 3600
            immutable(charge, dict(phase='B', bucket_id='reserve', cpu_seconds=425, gpu_stage_seconds=0,
                status='running_full_bound_charged',basis='One metadata worker;360second work bound plus65second finalization allowance.',started_utc=now()))
        return _enqueue(review_path, manifest_path)
    except Exception as error:
        finalization_started=time.monotonic()
        signal.signal(signal.SIGALRM,lambda *_:os._exit(124))
        signal.alarm(60)
        # Includes failures before the inner replay branch (e.g. altered
        # clock/source or resource authority). No failure removes a durable
        # admission or rewrites its original queue/spec identities.
        existing=None
        try:
            candidate=read(checked(read(manifest_path)['registration']))['admission_id']
            if candidate.startswith('B-') and '/' not in candidate:
                path=ROOT/'admissions'/(candidate+'.json')
                if path.exists():existing=bind(path)
        except Exception:
            pass
        disposition=ROOT/'admission-holds'/('writer-'+ident+'.json')
        write(disposition,dict(status='review_required_replay_blocked' if existing else 'admission_failed_requires_review',
            existing_admission=existing,commitments_preserved=True,reason=str(error),updated_utc=now()))
        raise RuntimeError('Admission/replay did not complete; see '+str(disposition)) from error
    finally:
        if finalization_started is None:
            finalization_started=time.monotonic()
            signal.signal(signal.SIGALRM,lambda *_:os._exit(124))
            signal.alarm(60)
        # Exception reporting and settlement share one absolute finalization
        # window; do not reset the one-shot alarm after recovery-hold I/O.
        elapsed=finalization_started-start
        usage = resource.getrusage(resource.RUSAGE_SELF)
        write(charge, dict(phase='B', bucket_id='reserve', cpu_seconds=elapsed+65,
                          gpu_stage_seconds=0, status='settled_with_bounded_finalization_allowance', ended_utc=now(),
                          measured_process_cpu_seconds=usage.ru_utime+usage.ru_stime,
                          basis='Allocated one-core metadata wall time plus65seconds; finalization hard stop60seconds. Failed pre-reservation contention is included. Not charged again to task receipts.'))
        signal.alarm(0)
        if metadata_guard is not None:metadata_guard.close()
        signal.signal(signal.SIGALRM, previous)


if __name__ == '__main__':
    print(enqueue(*sys.argv[1:]))
