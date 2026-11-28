"""Protect a ready GPU fit while transient GPU scoring is running.

Additional CPU fits may overlap an active GPU fit under existing hard limits.
While GPU work is transient, they also leave room for the next ready GPU fit.
"""
from .common import *
from . import queue_phase_v7 as previous
from . import queue_phase_v5 as original
import types
import sys

QUAL=ROOT/'reports/queue-phase-v8-qualification-v1.json'


def future_reservation(ready_gpu,running):
    result=previous.future_reservation(ready_gpu,running)
    if result is not None:
        result['gpu_fit_running']=any(r['spec']['gpu'] and r['spec']['is_fit'] for r in running)
    return result


def fits_with_future(job,used_memory,used_threads,launched_memory,launched_threads,
                     hold_gpu_memory,hold_gpu_threads,pending_cpu,cpu_launched,limits,future):
    protect=(future is not None and ((not job['is_fit'] and job['seconds']>=1200)
                                    or (job['is_fit'] and not future['gpu_fit_running'])))
    if protect:
        hold_gpu_memory=max(hold_gpu_memory,future['memory'])
        hold_gpu_threads=max(hold_gpu_threads,future['threads'])
    return original.fits_cpu(job,used_memory,used_threads,launched_memory,launched_threads,
                             hold_gpu_memory,hold_gpu_threads,pending_cpu,cpu_launched,limits)


def adapted():
    function=previous.adapted()
    namespace=dict(function.__globals__,future_reservation=future_reservation,fits_with_future=fits_with_future)
    return types.FunctionType(function.__code__,namespace,function.__name__,function.__defaults__,function.__closure__)


def qualify():
    limits=dict(host_memory_job_aggregate_gib=102,cpu_threads_total_cap=24)
    pending=(60,'nextfit',dict(id='nextfit',gpu=True,is_fit=True,memory_gib=38,threads=4,seconds=16000))
    score=dict(id='fixture-scoring-v8',spec=dict(gpu=True,is_fit=False,memory_gib=16,threads=4))
    future=future_reservation([pending],[score])
    assert future==dict(id='nextfit',memory=22,threads=0,gpu_fit_running=False)
    cpu=dict(id='nextcpu',gpu=False,is_fit=True,memory_gib=64,threads=4,seconds=25200)
    args=(38,8,0,0,0,0,None,False,limits)
    assert original.fits_cpu(cpu,*args)
    assert not fits_with_future(cpu,*args,future)
    active_fit=dict(id='fixture-training-v8',spec=dict(score['spec'],is_fit=True))
    training=future_reservation([pending],[active_fit])
    assert training['gpu_fit_running'] and fits_with_future(cpu,*args,training)
    long=dict(id='density',gpu=False,is_fit=False,memory_gib=16,threads=8,seconds=2400)
    assert not fits_with_future(long,80,8,0,0,0,0,None,False,limits,training)
    assert fits_with_future(dict(long,seconds=600),80,8,0,0,0,0,None,False,limits,training)
    assert fits_with_future(cpu,*args,None)==original.fits_cpu(cpu,*args)
    assert future_reservation([],[]) is None
    adapted()
    prior=previous.QUAL;assert read(prior)['status']=='passed'
    immutable(QUAL,dict(status='passed',transient_gpu_work_cannot_admit_a_cpu_fit_that_blocks_the_ready_gpu_fit=True,
        additional_cpu_fit_overlap_with_active_gpu_fit_preserved=True,long_cpu_diagnostic_guard_retained=True,
        short_cpu_diagnostics_unchanged=True,no_active_job_preemption=True,
        original_controller_code_object_reused=True,previous_qualification=bind(prior),
        previous_adapter=bind(previous.__file__),source=bind(Path(__file__)),completed_utc=now()))


def run():
    q=read(QUAL);assert q['status']=='passed' and q['source']==bind(Path(__file__))
    assert q['previous_adapter']==bind(previous.__file__) and q['previous_qualification']==bind(previous.QUAL)
    p=read(previous.QUAL)
    for key in ['controller_core','phase_qualification','phase_core','enforcing_scheduler']:
        assert bind(p[key]['path'])==p[key]
    for binding in read(p['phase_qualification']['path'])['policies'].values():assert bind(binding['path'])==binding
    adapted()()


if __name__=='__main__':
    {'qualify':qualify,'run':run}[sys.argv[1]]()
