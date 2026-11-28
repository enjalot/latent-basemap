"""Allow short CPU backfill while a reserved fit cannot yet fit.

Actual resource admission remains unchanged. A CPU diagnostic bounded by600s
may use idle capacity when existing running jobs already block the reservation.
It cannot consume capacity for a fit that can start immediately. Long CPU jobs
and additional CPU fits retain the v8 GPU-fit protection.
"""
from .common import *
from . import queue_phase_v8 as previous
from . import queue_phase_v7 as phase7
from . import queue_phase_v5 as original
import types
import sys

QUAL=ROOT/'reports/queue-phase-v9-qualification-v1.json'


def fits_with_future(job,used_memory,used_threads,launched_memory,launched_threads,
                     hold_gpu_memory,hold_gpu_threads,pending_cpu,cpu_launched,limits,future):
    if not job['is_fit'] and job['seconds']<=600:
        used=used_memory+launched_memory;threads=used_threads+launched_threads
        cap=limits['host_memory_job_aggregate_gib'];tc=limits['cpu_threads_total_cap']
        if used+hold_gpu_memory>cap or threads+hold_gpu_threads>tc:
            hold_gpu_memory=hold_gpu_threads=0
        if pending_cpu and not cpu_launched and job['id']!=pending_cpu[1]:
            c=pending_cpu[2]
            if used+hold_gpu_memory+c['memory_gib']>cap or threads+hold_gpu_threads+c['threads']>tc:
                pending_cpu=None
    return previous.fits_with_future(job,used_memory,used_threads,launched_memory,launched_threads,
        hold_gpu_memory,hold_gpu_threads,pending_cpu,cpu_launched,limits,future)


def adapted():
    function=previous.adapted()
    namespace=dict(function.__globals__,fits_with_future=fits_with_future)
    return types.FunctionType(function.__code__,namespace,function.__name__,function.__defaults__,function.__closure__)


def qualify():
    limits=dict(host_memory_job_aggregate_gib=102,cpu_threads_total_cap=24)
    short=dict(id='short',gpu=False,is_fit=False,memory_gib=8,threads=2,seconds=600)
    future=dict(id='nextgpu',memory=38,threads=4,gpu_fit_running=False)
    # Two ongoing CPU fits reserve86GiB,already blocking the38GiB GPU fit.
    assert not previous.fits_with_future(short,86,8,0,0,38,4,None,False,limits,future)
    assert fits_with_future(short,86,8,0,0,38,4,None,False,limits,future)
    # If the38GiB GPU fit can start now,its capacity remains protected.
    assert not fits_with_future(short,64,4,0,0,38,4,None,False,limits,future)
    # No actual overcommit,regardless of a blocked reservation.
    assert not fits_with_future(dict(short,memory_gib=17),86,8,0,0,38,4,None,False,limits,future)
    assert not fits_with_future(dict(short,threads=17),86,8,0,0,38,4,None,False,limits,future)
    cpu=(60,'nextcpu',dict(id='nextcpu',is_fit=True,memory_gib=64,threads=4,seconds=25200))
    assert fits_with_future(short,60,8,0,0,0,0,cpu,False,limits,None)
    assert not fits_with_future(short,38,8,0,0,0,0,cpu,False,limits,None)
    assert not fits_with_future(dict(short,seconds=601),86,8,0,0,38,4,None,False,limits,future)
    assert not fits_with_future(cpu[2],38,8,0,0,0,0,None,False,limits,dict(future,memory=22,threads=0))
    adapted()
    assert read(previous.QUAL)['status']=='passed'
    immutable(QUAL,dict(status='passed',short_backfill_only_for_already_blocked_reservations=True,
        immediately_runnable_fit_capacity_preserved=True,actual_memory_and_thread_limits_preserved=True,
        both_gpu_and_cpu_reservation_fixtures=True,long_cpu_and_fit_guards_retained=True,
        maximum_backfill_job_bound_seconds=600,
        scheduling_tradeoff='An unexpectedly early release can wait for an already-started short job,at most its remaining600s hard bound. No running work is interrupted. This avoids idle CPU capacity and stalled scientific readouts during spectral memory reservations.',
        previous_qualification=bind(previous.QUAL),previous_adapter=bind(previous.__file__),
        source=bind(Path(__file__)),completed_utc=now()))


def run():
    q=read(QUAL);assert q['status']=='passed' and q['source']==bind(Path(__file__))
    assert q['previous_adapter']==bind(previous.__file__) and q['previous_qualification']==bind(previous.QUAL)
    p=read(previous.QUAL)
    assert p['previous_adapter']==bind(phase7.__file__) and p['previous_qualification']==bind(phase7.QUAL)
    p=read(phase7.QUAL)
    for key in ['controller_core','phase_qualification','phase_core','enforcing_scheduler']:
        assert bind(p[key]['path'])==p[key]
    for binding in read(p['phase_qualification']['path'])['policies'].values():assert bind(binding['path'])==binding
    adapted()()


if __name__=='__main__':
    {'qualify':qualify,'run':run}[sys.argv[1]]()
