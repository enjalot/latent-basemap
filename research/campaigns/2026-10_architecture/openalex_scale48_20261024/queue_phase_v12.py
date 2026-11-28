"""Limit piece backfill during GPU training so other diagnostics can progress."""
from .common import *
from . import queue_phase_v11 as previous
import math
import sys


QUAL=ROOT/'reports/queue-phase-v12-qualification-v1.json'
MAX_PIECES=3


def fits_with_future(job,used_memory,used_threads,launched_memory,launched_threads,
                     hold_gpu_memory,hold_gpu_threads,pending_cpu,cpu_launched,limits,future):
    if future and future['gpu_fit_running'] and job['id'].startswith(previous.PREFIX):
        # The original loop does not expose newly launched piece counts.
        # Conservatively charge every newly launched four-thread CPU block
        # against this cap; other CPU launches may reduce piece slots further.
        used_slots=future.get('projection_pieces_running',0)+math.ceil(launched_threads/4)
        if used_slots>=MAX_PIECES:return False
    return previous.fits_with_future(job,used_memory,used_threads,launched_memory,launched_threads,
        hold_gpu_memory,hold_gpu_threads,pending_cpu,cpu_launched,limits,future)


def adapted():
    return previous.injected(previous.adapted(),fits_with_future=fits_with_future)


def qualify():
    q=read(previous.QUAL);assert q['source']==bind(previous.__file__) and q['status']=='passed'
    limits=dict(host_memory_job_aggregate_gib=102,cpu_threads_total_cap=24)
    piece=dict(id=previous.PREFIX+'fixture',gpu=False,is_fit=False,seconds=600,memory_gib=4,threads=4)
    ordinary=dict(piece,id='density-fixture',memory_gib=6)
    future=dict(id='nextgpu',memory=22,threads=0,gpu_fit_running=True,projection_pieces_running=3)
    args=(92,20,0,0,0,0,None,False,limits,future)
    assert previous.fits_with_future(piece,*args) and not fits_with_future(piece,*args)
    assert fits_with_future(ordinary,*args)==previous.fits_with_future(ordinary,*args)==True
    assert fits_with_future(piece,88,16,0,0,0,0,None,False,limits,dict(future,projection_pieces_running=2))
    assert not fits_with_future(piece,88,16,4,4,0,0,None,False,limits,dict(future,projection_pieces_running=2))
    assert not fits_with_future(piece,88,16,2,1,0,0,None,False,limits,dict(future,projection_pieces_running=2))
    fixtures=0
    for used in [0,38,64,80,98,102]:
        for threads in [0,8,20,24]:
            for state in [None,dict(future,gpu_fit_running=False),future]:
                a=(used,threads,0,0,0,0,None,False,limits,state)
                assert fits_with_future(ordinary,*a)==previous.fits_with_future(ordinary,*a);fixtures+=1
    assert not fits_with_future(piece,0,0,0,0,0,0,None,False,limits,dict(future,gpu_fit_running=False))
    adapted()
    immutable(QUAL,dict(status='passed',source=bind(Path(__file__)),previous=bind(previous.__file__),previous_qualification=bind(previous.QUAL),
        unchanged_ordinary_fixtures=fixtures,hard_resource_caps_preserved=True,ready_GPU_drain_preserved=True,
        maximum_piece_backfill_during_GPU_training=MAX_PIECES,conservative_new_CPU_launch_slot_accounting=True,
        scheduling_tradeoff='While anotherGPUfit isactive andthe nextGPUfit isready,atmostthree4-thread projectionpieces backfill. This leaves threadcapacity for ready diagnostics; actualRAM andotherreservations still apply. Without afutureGPUreservation the originalpolicy isunchanged.',
        no_running_job_preemption=True,completed_utc=now()))
    print('Projection/diagnostic balance qualified',fixtures)


def run():
    q=read(QUAL);assert q['source']==bind(Path(__file__)) and q['previous']==bind(previous.__file__)
    assert q['previous_qualification']==bind(previous.QUAL)
    previous.injected(previous.run,adapted=adapted)()


if __name__=='__main__':{'qualify':qualify,'run':run}[sys.argv[1]]()
