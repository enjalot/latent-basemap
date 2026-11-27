"""Drain bounded projection pieces before admitting the next ready GPU fit.

This prevents a long sequence of <=600-second pieces from repeatedly replacing
one another while an otherwise-ready GPU fit waits for its initial reservation.
Existing running children are never signalled or preempted.
"""
from .common import *
from . import queue_phase_v10 as previous
import types
import sys


QUAL=ROOT/'reports/queue-phase-v11-qualification-v1.json'
PREFIX='projection-piece-'


def injected(function,**dependencies):
    return types.FunctionType(function.__code__,dict(function.__globals__,**dependencies),
                              function.__name__,function.__defaults__,function.__closure__)


def future_reservation(ready_gpu,running):
    routine=previous.adapted().__globals__['future_reservation']
    value=routine(ready_gpu,running)
    if value is None:return None
    return dict(value,projection_pieces_running=sum(r['id'].startswith(PREFIX) for r in running))


def fits_with_future(job,used_memory,used_threads,launched_memory,launched_threads,
                     hold_gpu_memory,hold_gpu_threads,pending_cpu,cpu_launched,limits,future):
    if (future and not future['gpu_fit_running'] and not job['gpu'] and
        (job['id'].startswith(PREFIX) or future.get('projection_pieces_running',0)>0)):
        return False
    return previous.fits_with_future(job,used_memory,used_threads,launched_memory,launched_threads,
        hold_gpu_memory,hold_gpu_threads,pending_cpu,cpu_launched,limits,future)


def adapted():
    return injected(previous.adapted(),future_reservation=future_reservation,fits_with_future=fits_with_future)


def qualify():
    limits=dict(host_memory_job_aggregate_gib=102,cpu_threads_total_cap=24)
    piece=dict(id=PREFIX+'fixture',gpu=False,is_fit=False,seconds=600,memory_gib=4,threads=4)
    ordinary=dict(piece,id='ordinary-diagnostic')
    future=dict(id='nextgpu',memory=38,threads=4,gpu_fit_running=False,projection_pieces_running=1)
    args=(80,8,0,0,38,4,None,False,limits,future)
    assert previous.fits_with_future(piece,*args)
    assert not fits_with_future(piece,*args) and not fits_with_future(ordinary,*args)
    assert not fits_with_future(piece,*args[:-1],dict(future,projection_pieces_running=0))
    # Backfill remains available during GPU training, with original actual caps.
    active=dict(future,memory=22,threads=0,gpu_fit_running=True)
    assert fits_with_future(piece,80,8,0,0,0,0,None,False,limits,active)
    assert not fits_with_future(piece,100,8,0,0,0,0,None,False,limits,active)
    assert not fits_with_future(piece,80,22,0,0,0,0,None,False,limits,active)
    fixtures=0
    for used in [0,38,64,80,98,102]:
        for threads in [0,8,20,24]:
            for is_fit in [False,True]:
                for seconds in [120,600,1200]:
                    candidate=dict(ordinary,is_fit=is_fit,seconds=seconds)
                    for state in [None,dict(future,projection_pieces_running=0),active]:
                        a=(used,threads,0,0,0,0,None,False,limits,state)
                        assert fits_with_future(candidate,*a)==previous.fits_with_future(candidate,*a)
                        fixtures+=1
    ready=[(70,'gpu-fixture',dict(id='gpu-fixture',gpu=True,is_fit=True,memory_gib=38,threads=4,seconds=12000))]
    # No running GPU fit: the prefix is counted solely for admission draining.
    running=[dict(id=PREFIX+'fixture',spec=piece)]
    value=future_reservation(ready,running)
    assert value['projection_pieces_running']==1 and not value['gpu_fit_running']
    assert future_reservation([],running) is None
    adapted();assert read(previous.QUAL)['status']=='passed'
    immutable(QUAL,dict(status='passed',source=bind(Path(__file__)),previous_adapter=bind(previous.__file__),
        previous_qualification=bind(previous.QUAL),unchanged_policy_fixtures=fixtures,
        no_new_projection_piece_without_active_gpu_fit_when_future_gpu_ready=True,
        all_cpu_refill_paused_while_existing_pieces_drain=True,
        original_actual_resource_caps_preserved=True,no_running_job_preemption=True,
        scheduling_tradeoff='Only bounded pieces should carry the registered prefix. Once a GPUfit is ready without another GPUfit active,no newpiece starts; existingpieces drain within their600-second hardbound. CPUrefill also pauses during that drain. All other v10admission is unchanged.',
        completed_utc=now()))
    print('Projection-piece drain policy qualified',fixtures)


def run():
    q=read(QUAL);assert q['status']=='passed' and q['source']==bind(Path(__file__))
    assert q['previous_adapter']==bind(previous.__file__) and q['previous_qualification']==bind(previous.QUAL)
    injected(previous.run,adapted=adapted)()


if __name__=='__main__':{'qualify':qualify,'run':run}[sys.argv[1]]()
