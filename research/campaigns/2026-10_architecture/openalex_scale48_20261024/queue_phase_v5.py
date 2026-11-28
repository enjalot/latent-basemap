"""Reserve capacity for ready canonical CPU fits and retain all hard admission.

The existing scheduler still owns admission, process identity, resource limits,
timeouts and receipts. This controller only decides which immutable spec gets
the next opportunity to request those resources.
"""
from .common import *
from . import queue_phase_v3 as original
from .queue_phase_v4 import transition_policies as neural_transitions
from .umap_memory_phases import transition as umap_transition, POLICY as UMAP_POLICY
from .memory_phases import memory_limit
from .scheduler import alive
import fcntl
import time
import sys


def bound_reason(job, contract, stamp, completed_gpu_seconds):
    boundary = contract['new_fit_cutoff_utc'] if job['is_fit'] else contract['deadline_utc']
    if stamp+job['seconds']+30 > datetime.fromisoformat(boundary).timestamp():
        return 'declared runtime no longer fits before the applicable cutoff'
    if job['gpu'] and completed_gpu_seconds+job['seconds']+20 > contract['resources']['gpu_stage_hours_cap']*3600:
        return 'declared runtime exceeds remaining GPU-stage budget'
    return None


def cpu_reservation(ready_cpu, running, eligible_ids, pending_gpu, cap):
    # A spectral fit already holding its initial cap gets its opportunity
    # first. Once it enters the measured smaller phase, another may overlap.
    if any(s['id'] in eligible_ids and memory_limit(s) > 40 for s in running):
        return None
    if not ready_cpu:
        return None
    selected = min(ready_cpu, key=lambda v: (v[0], v[1]))
    if pending_gpu is not None and pending_gpu[2]['memory_gib']+selected[2]['memory_gib'] > cap:
        return None
    return selected


def fits_cpu(job, used_memory, used_threads, launched_memory, launched_threads,
             hold_gpu_memory, hold_gpu_threads, pending_cpu, cpu_launched, limits):
    reserve = pending_cpu is not None and not cpu_launched and job['id'] != pending_cpu[1]
    cm = pending_cpu[2]['memory_gib'] if reserve else 0
    ct = pending_cpu[2]['threads'] if reserve else 0
    return (used_memory+launched_memory+job['memory_gib']+hold_gpu_memory+cm <= limits['host_memory_job_aggregate_gib']
        and used_threads+launched_threads+job['threads']+hold_gpu_threads+ct <= limits['cpu_threads_total_cap'])


def qualify():
    from unittest.mock import patch
    from datetime import timedelta
    limits = dict(host_memory_job_aggregate_gib=102, cpu_threads_total_cap=24)
    cpu = (54, 'large', dict(id='large', memory_gib=64, threads=4))
    small = dict(id='small', memory_gib=16, threads=4)
    assert fits_cpu(small, 24, 4, 0, 0, 0, 0, None, False, limits)
    assert not fits_cpu(small, 24, 4, 0, 0, 0, 0, cpu, False, limits)
    assert fits_cpu(cpu[2], 24, 4, 0, 0, 0, 0, cpu, False, limits)
    assert fits_cpu(cpu[2], 38, 8, 0, 0, 0, 0, cpu, False, limits)
    assert not fits_cpu(cpu[2], 40, 8, 0, 0, 0, 0, cpu, False, limits)
    assert fits_cpu(dict(id='tiny', memory_gib=2, threads=1), 24, 4, 64, 4, 0, 0, cpu, True, limits)
    assert cpu_reservation([cpu], [], {'large'}, None, 102) == cpu
    running = [dict(id='current', spec=dict(memory_gib=64))]
    with patch(__name__+'.memory_limit', return_value=64):
        assert cpu_reservation([cpu], running, {'current', 'large'}, None, 102) is None
    with patch(__name__+'.memory_limit', return_value=22):
        assert cpu_reservation([cpu], running, {'current', 'large'}, None, 102) == cpu
    gpu = (50, 'gpu', dict(memory_gib=64))
    assert cpu_reservation([cpu], [], {'large'}, gpu, 102) is None
    stamp = datetime.now(timezone.utc)
    contract = dict(new_fit_cutoff_utc=(stamp+timedelta(seconds=1000)).isoformat(),
        deadline_utc=(stamp+timedelta(seconds=2000)).isoformat(), resources=dict(gpu_stage_hours_cap=1))
    short = dict(is_fit=True, gpu=True, seconds=100)
    assert bound_reason(short, contract, stamp.timestamp(), 0) is None
    assert bound_reason(dict(short, seconds=1000), contract, stamp.timestamp(), 0) is not None
    assert bound_reason(short, contract, stamp.timestamp(), 3500) is not None
    assert bound_reason(dict(short, is_fit=False, seconds=1500), contract, stamp.timestamp(), 0) is None
    write(ROOT/'reports/queue-phase-v5-qualification-v1.json', dict(status='passed',
        ready_cpu_fit_prevents_small_job_starvation=True, no_double_reservation_after_launch=True,
        initial_spectral_fit_blocks_second_reservation=True, post_spectral_phase_allows_next_fit=True,
        incompatible_ready_gpu_keeps_priority=True, cutoff_and_gpu_budget_ineligible_jobs_do_not_reserve=True,
        enforcing_scheduler=bind(Path(__file__).with_name('scheduler_phase_v3.py')),
        phase_core=bind(Path(__file__).with_name('memory_phases.py')),
        umap_phase_core=bind(Path(__file__).with_name('umap_memory_phases.py')),
        neural_policy_dispatch=bind(Path(__file__).with_name('queue_phase_v4.py')),
        original_launch=bind(Path(original.__file__)), source=bind(Path(__file__)), completed_utc=now()))


def run():
    proof = read(ROOT/'reports/queue-phase-v5-qualification-v1.json')
    assert proof['status'] == 'passed' and proof['source'] == bind(Path(__file__))
    for key in ['enforcing_scheduler', 'phase_core', 'umap_phase_core', 'neural_policy_dispatch', 'original_launch']:
        assert bind(proof[key]['path']) == proof[key]
    handle = (ROOT/'.queue.lock').open('a')
    fcntl.flock(handle, fcntl.LOCK_EX|fcntl.LOCK_NB)
    children = {}
    while time.time() < datetime.fromisoformat(read(ROOT/'campaign.json')['deadline_utc']).timestamp():
        contract = read(ROOT/'campaign.json')
        limits = contract['resources']
        running = []
        for path in (ROOT/'jobs').glob('*/state.json'):
            state = read(path)
            if state['status'] == 'running' and (alive(state.get('controller', {})) or alive(state.get('child', {}))):
                running.append(state)
        neural_transitions(running)
        umap_transition(running)
        used_memory = sum(memory_limit(s) for s in running)
        used_threads = sum(s['spec']['threads'] for s in running)
        running_ids = {s['id'] for s in running}
        has_gpu = any(s['spec']['gpu'] for s in running)
        eligible_cpu = set(read(UMAP_POLICY)['jobs'])
        completed_gpu = sum(read(p).get('gpu_stage_seconds', 0.) for p in (ROOT/'jobs').glob('*/receipt.json'))
        items = []
        ready_gpu = []
        ready_cpu = []
        stamp = time.time()
        for path in (ROOT/'queue').glob('*.json'):
            item = read(path)
            if (ROOT/'queue-cancelled'/path.name).exists() or (ROOT/'jobs'/item['id']/'receipt.json').exists():
                continue
            spec = read(item['job']['path'])
            reason = bound_reason(spec, contract, stamp, completed_gpu)
            items.append((path, item, spec, reason))
            if item['id'] in running_ids or reason is not None or not all(Path(d).exists() for d in item['dependencies']):
                continue
            if spec['gpu']:
                ready_gpu.append((item['priority'], item['id'], spec))
            elif item['id'] in eligible_cpu:
                ready_cpu.append((item['priority'], item['id'], spec))
        pending_gpu = min(ready_gpu, key=lambda v: (v[0], v[1])) if ready_gpu and not has_gpu else None
        pending_cpu = cpu_reservation(ready_cpu, running, eligible_cpu, pending_gpu, limits['host_memory_job_aggregate_gib'])
        gm = pending_gpu[2]['memory_gib'] if pending_gpu else 0
        gt = pending_gpu[2]['threads'] if pending_gpu else 0
        launched_memory = launched_threads = 0
        gpu_attempted = cpu_launched = False
        active = []
        blocked = []
        items.sort(key=lambda v: (not v[2]['gpu'], v[1]['priority'], v[0].name))
        for path, item, spec, bound in items:
            identifier = item['id']
            folder = ROOT/'jobs'/identifier
            if identifier in running_ids:
                active.append(identifier)
                continue
            if any(not Path(dep).exists() for dep in item['dependencies']):
                blocked.append(dict(id=identifier, reason='missing prerequisite'))
                continue
            state = read(folder/'state.json') if (folder/'state.json').exists() else {}
            if state and state.get('status') != 'deferred':
                blocked.append(dict(id=identifier, reason='interrupted job needs review'))
                continue
            if bound is not None:
                blocked.append(dict(id=identifier, reason=bound))
                continue
            if spec['gpu']:
                if has_gpu:
                    blocked.append(dict(id=identifier, reason='GPU job already active'))
                    continue
                if gpu_attempted:
                    continue
                gpu_attempted = True
            elif not fits_cpu(spec, used_memory, used_threads, launched_memory, launched_threads,
                              gm, gt, pending_cpu, cpu_launched, limits):
                reason = ('capacity reserved for ready CPU fit '+pending_cpu[1]) if pending_cpu and not cpu_launched else (
                    'capacity reserved for ready GPU job '+pending_gpu[1] if pending_gpu else 'waiting for CPU/RAM capacity')
                blocked.append(dict(id=identifier, reason=reason))
                continue
            if time.time()-children.get(identifier, 0) < 30:
                continue
            assert bind(item['job']['path']) == item['job']
            original.start(item['job']['path'])
            children[identifier] = time.time()
            if not spec['gpu']:
                launched_memory += spec['memory_gib']
                launched_threads += spec['threads']
                if pending_cpu and identifier == pending_cpu[1]:
                    cpu_launched = True
            time.sleep(.2)
        write(ROOT/'queue-status.json', dict(updated_utc=now(), active=active, blocked=blocked,
            reserved_for_ready_gpu=pending_gpu[1] if pending_gpu else None,
            reserved_for_ready_cpu_fit=pending_cpu[1] if pending_cpu and not cpu_launched else None))
        time.sleep(10)
    write(ROOT/'queue-status.json', dict(status='deadline_reached', updated_utc=now()))


if __name__ == '__main__':
    {'qualify': qualify, 'run': run}[sys.argv[1]]()
