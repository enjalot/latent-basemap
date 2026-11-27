"""Bounded CPU-fit backfill only while long CPU jobs already block the GPU."""
from .common import *
from . import queue_phase_v15 as previous
from .queue_phase_v11 import injected
from .memory_phases import memory_limit
import sys

QUAL = ROOT/'reports/queue-phase-v16-qualification-v1.json'


def future_reservation(ready_gpu, running):
    value = previous.adapted().__globals__['future_reservation'](ready_gpu, running)
    if value is None:
        return None
    long_cpu = [s for s in running if not s['spec']['gpu'] and s['spec']['seconds'] > 600]
    return dict(value, long_cpu_memory=sum(memory_limit(s) for s in long_cpu),
                long_cpu_threads=sum(s['spec']['threads'] for s in long_cpu))


def fits_with_future(job, used_memory, used_threads, launched_memory, launched_threads,
                     hold_gpu_memory, hold_gpu_threads, pending_cpu, cpu_launched, limits, future):
    ordinary = previous.adapted().__globals__['fits_with_future']
    qualifies = (future and not future['gpu_fit_running'] and not job['gpu'] and job['is_fit']
        and job['seconds'] <= 600 and job['memory_gib'] <= 8 and job['threads'] <= 4
        and future.get('projection_pieces_running', 0) == 0)
    if qualifies:
        gm = max(hold_gpu_memory, future['memory'])
        gt = max(hold_gpu_threads, future['threads'])
        blocked_by_long_jobs = (
            future['long_cpu_memory'] + gm > limits['host_memory_job_aggregate_gib']
            or future['long_cpu_threads'] + gt > limits['cpu_threads_total_cap'])
        if blocked_by_long_jobs:
            if pending_cpu and not cpu_launched and job['id'] != pending_cpu[1]:
                c = pending_cpu[2]
                if (used_memory+launched_memory+c['memory_gib'] > limits['host_memory_job_aggregate_gib']
                    or used_threads+launched_threads+c['threads'] > limits['cpu_threads_total_cap']):
                    pending_cpu = None
            # Actual used/launching resources still go through the old checks.
            # Short jobs cannot keep this exception alive after a long job ends.
            hold_gpu_memory = hold_gpu_threads = 0
            future = None
    return ordinary(job, used_memory, used_threads, launched_memory, launched_threads,
        hold_gpu_memory, hold_gpu_threads, pending_cpu, cpu_launched, limits, future)


def adapted():
    return injected(previous.adapted(), future_reservation=future_reservation, fits_with_future=fits_with_future)


def qualify():
    old = previous.adapted().__globals__['fits_with_future']
    limits = dict(host_memory_job_aggregate_gib=102, cpu_threads_total_cap=24)
    short = dict(id='short-source-fit', gpu=False, is_fit=True, seconds=600, memory_gib=4, threads=4)
    future = dict(id='next-gpu-fit', memory=38, threads=4, gpu_fit_running=False,
        projection_pieces_running=0, long_cpu_memory=80, long_cpu_threads=12)
    args = (80, 12, 0, 0, 32, 4, None, False, limits, future)
    assert not old(short, *args) and fits_with_future(short, *args)
    assert not fits_with_future(short, 100, 12, 0, 0, 32, 4, None, False, limits, future)
    assert not fits_with_future(short, 80, 22, 0, 0, 32, 4, None, False, limits, future)
    # Once the long blockers release, bounded jobs cannot sustain their own refill.
    released = dict(future, long_cpu_memory=64, long_cpu_threads=4)
    assert not fits_with_future(short, 76, 24, 0, 0, 38, 4, None, False, limits, released)
    assert not fits_with_future(short, 80, 12, 0, 0, 32, 4, None, False, limits,
                                dict(future, projection_pieces_running=1))
    for changed in [dict(short, seconds=601), dict(short, memory_gib=9), dict(short, threads=5),
                    dict(short, gpu=True), dict(short, is_fit=False)]:
        assert fits_with_future(changed, *args) == old(changed, *args)
    cpu = (60, 'canonical', dict(id='canonical', memory_gib=16, threads=4))
    assert not fits_with_future(short, 80, 18, 0, 0, 32, 4, cpu, False, limits, future)
    fixtures = 0
    for used in [0, 38, 64, 80, 100]:
        for threads in [0, 12, 24]:
            for state in [None, dict(future, gpu_fit_running=True), released]:
                a = (used, threads, 0, 0, 0, 0, None, False, limits, state)
                assert fits_with_future(short, *a) == old(short, *a)
                fixtures += 1
    assert read(previous.QUAL)['status'] == 'passed'
    immutable(QUAL, dict(status='passed', source=bind(Path(__file__)), previous=bind(previous.__file__),
        previous_qualification=bind(previous.QUAL), unchanged_policy_fixtures=fixtures,
        observed_trigger='Wikipedia spectral64GiB plus voxel16GiB already block a32GiB ready GPU job and38GiB next neural fit. Short source fits were also blocked despite idle CPU capacity.',
        scope='CPU fits<=600s,<=8GiB,<=4threads only; no projection pieces draining; no active GPU fit; existing long CPU jobs alone must block the reserved GPU capacity.',
        no_short_job_self_sustaining_refill=True, actual_resource_caps_and_fit_cutoff_unchanged=True,
        immediately_runnable_cpu_reservation_preserved=True,
        tradeoff='A long-job release can wait at most the remaining600s of admitted short fits. No active child is preempted. Scientific job specs, seeds, numerical code and receipts remain unchanged.',
        completed_utc=now()))
    print('Bounded source-fit backfill qualified', fixtures, flush=True)


def run():
    q = read(QUAL)
    assert q['status'] == 'passed' and q['source'] == bind(Path(__file__))
    assert q['previous'] == bind(previous.__file__) and q['previous_qualification'] == bind(previous.QUAL)
    injected(previous.run, adapted=adapted)()


if __name__ == '__main__':
    {'qualify': qualify, 'run': run}[sys.argv[1]]()
