"""Allow <=600s CPU research fits beside active GPU training when a CPU reservation is blocked."""
from .common import *
from . import queue_phase_v9 as previous
from .queue_phase_v5 import bound_reason
import types
import sys


QUAL = ROOT/'reports/queue-phase-v10-qualification-v1.json'


def fits_with_future(job,used_memory,used_threads,launched_memory,launched_threads,
                     hold_gpu_memory,hold_gpu_threads,pending_cpu,cpu_launched,limits,future):
    if (not job['gpu'] and job['is_fit'] and job['seconds']<=600 and future
            and future['gpu_fit_running'] and pending_cpu and not cpu_launched
            and job['id']!=pending_cpu[1]):
        c = pending_cpu[2]
        if (used_memory+launched_memory+hold_gpu_memory+c['memory_gib']>limits['host_memory_job_aggregate_gib']
                or used_threads+launched_threads+hold_gpu_threads+c['threads']>limits['cpu_threads_total_cap']):
            pending_cpu = None
    return previous.fits_with_future(job,used_memory,used_threads,launched_memory,launched_threads,
        hold_gpu_memory,hold_gpu_threads,pending_cpu,cpu_launched,limits,future)


def injected(function, **dependencies):
    return types.FunctionType(function.__code__,dict(function.__globals__,**dependencies),
        function.__name__,function.__defaults__,function.__closure__)


def adapted():
    return injected(previous.adapted(), fits_with_future=fits_with_future)


def qualify():
    limits = dict(host_memory_job_aggregate_gib=102,cpu_threads_total_cap=24)
    short = dict(id='research',gpu=False,is_fit=True,memory_gib=8,threads=4,seconds=600)
    cpu = (56,'canonical',dict(id='canonical',gpu=False,is_fit=True,memory_gib=64,threads=4,seconds=15000))
    future = dict(id='nextgpu',memory=0,threads=0,gpu_fit_running=True)
    args = (82,12,0,0,0,0,cpu,False,limits,future)
    assert not previous.fits_with_future(short,*args) and fits_with_future(short,*args)
    assert not fits_with_future(short,38,8,0,0,0,0,cpu,False,limits,future)
    assert not fits_with_future(short,95,8,0,0,0,0,cpu,False,limits,future)
    assert not fits_with_future(short,82,21,0,0,0,0,cpu,False,limits,future)
    assert not fits_with_future(dict(short,seconds=601),*args)
    assert not fits_with_future(short,*args[:-1],dict(future,gpu_fit_running=False))
    assert not fits_with_future(cpu[2],*args)
    for used in [0,38,82,95]:
        for fit in [True,False]:
            for seconds in [600,601,1200]:
                candidate = dict(short,is_fit=fit,seconds=seconds)
                # No change without active GPU training or a CPU reservation.
                for pending,active in [(cpu,False),(None,True),(None,False)]:
                    a = (used,8,0,0,0,0,pending,False,limits,dict(future,gpu_fit_running=active))
                    assert fits_with_future(candidate,*a) == previous.fits_with_future(candidate,*a)
    contract = read(ROOT/'campaign.json')
    cutoff = datetime.fromisoformat(contract['new_fit_cutoff_utc']).timestamp()
    assert bound_reason(short,contract,cutoff-100,0) == 'declared runtime no longer fits before the applicable cutoff'
    adapted(); assert read(previous.QUAL)['status'] == 'passed'
    immutable(QUAL,dict(status='passed',source=bind(Path(__file__)),previous_adapter=bind(previous.__file__),
        previous_qualification=bind(previous.QUAL),active_gpu_fit_required=True,
        only_already_blocked_cpu_reservations_waived=True,immediately_runnable_canonical_fit_capacity_preserved=True,
        actual_memory_and_thread_limits_preserved=True,original_fit_classification_and_cutoff_retained=True,
        maximum_backfill_seconds=600,no_active_job_preemption=True,
        observed_trigger='At 00:17 UTC, GPU N3 (38GiB) plus two optimizer-phase UMAP fits (22GiB each) reserved82GiB. The600s8GiB R9 probe was blocked only by a64GiB canonical CPU fit that could not yet start.',
        scheduling_tradeoff='An earlier-than-expected resource release may wait for at most the remaining600s short-fit bound. All scientific specs, enforcement, receipts and fit cutoffs remain unchanged.',
        completed_utc=now()))


def run():
    q = read(QUAL)
    assert q['status']=='passed' and q['source']==bind(Path(__file__))
    assert q['previous_adapter']==bind(previous.__file__) and q['previous_qualification']==bind(previous.QUAL)
    injected(previous.run,adapted=adapted)()


if __name__=='__main__': {'qualify':qualify,'run':run}[sys.argv[1]]()
