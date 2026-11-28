"""Drain bounded CPU backfill when that alone prevents a canonical fit."""
from .common import *
from . import queue_phase_v16 as previous
from .queue_phase_v11 import injected
from .memory_phases import memory_limit
import sys

QUAL=ROOT/'reports/queue-phase-v17-qualification-v1.json'


def future_reservation(ready_gpu,running):
    value=previous.future_reservation(ready_gpu,running)
    if value is None:return None
    steady=[s for s in running if s['spec']['gpu'] or s['spec']['seconds']>600]
    short=[s for s in running if not s['spec']['gpu'] and s['spec']['seconds']<=600]
    return dict(value,steady_memory=sum(memory_limit(s) for s in steady),
        steady_threads=sum(s['spec']['threads'] for s in steady),bounded_cpu_jobs_running=len(short))


def should_drain(pending_cpu,cpu_launched,limits,future):
    if not (future and future['gpu_fit_running'] and future.get('bounded_cpu_jobs_running',0)
            and pending_cpu and not cpu_launched):return False
    _,identifier,spec=pending_cpu
    if not (identifier.startswith('bench4m-') and spec['is_fit'] and not spec['gpu'] and spec['seconds']>600):return False
    return (future['steady_memory']+spec['memory_gib']<=limits['host_memory_job_aggregate_gib']
        and future['steady_threads']+spec['threads']<=limits['cpu_threads_total_cap'])


def fits_with_future(job,used_memory,used_threads,launched_memory,launched_threads,
                     hold_gpu_memory,hold_gpu_threads,pending_cpu,cpu_launched,limits,future):
    if should_drain(pending_cpu,cpu_launched,limits,future) and not job['gpu'] and job['id']!=pending_cpu[1]:
        return False
    return previous.fits_with_future(job,used_memory,used_threads,launched_memory,launched_threads,
        hold_gpu_memory,hold_gpu_threads,pending_cpu,cpu_launched,limits,future)


def adapted():
    return injected(previous.adapted(),future_reservation=future_reservation,fits_with_future=fits_with_future)


def qualify():
    limits=dict(host_memory_job_aggregate_gib=102,cpu_threads_total_cap=24)
    canonical=dict(id='bench4m-fixture-U2',is_fit=True,gpu=False,seconds=15000,memory_gib=64,threads=4)
    pending=(56,canonical['id'],canonical)
    piece=dict(id='projection-piece-fixture',is_fit=False,gpu=False,seconds=600,memory_gib=4,threads=4)
    future=dict(id='next-gpu',memory=22,threads=0,gpu_fit_running=True,projection_pieces_running=2,
        long_cpu_memory=22,long_cpu_threads=4,steady_memory=38,steady_threads=8,bounded_cpu_jobs_running=2)
    args=(46,16,0,0,0,0,pending,False,limits,future)
    assert previous.fits_with_future(piece,*args) and not fits_with_future(piece,*args)
    assert not fits_with_future(canonical,*args)
    # Both short jobs may finish; then the unchanged admission accepts the fit.
    cleared=dict(future,bounded_cpu_jobs_running=0,projection_pieces_running=0)
    assert fits_with_future(canonical,38,8,0,0,0,0,pending,False,limits,cleared)
    assert not fits_with_future(canonical,39,8,0,0,0,0,pending,False,limits,cleared)
    fixtures=0
    for used in [0,38,46,82,100]:
        for threads in [4,8,16,24]:
            for candidate in [piece,dict(piece,is_fit=True),dict(piece,seconds=1200),canonical]:
                for p,launched,f in [(pending,False,None),(pending,False,dict(future,gpu_fit_running=False)),
                    (None,False,future),(pending,True,future),(pending,False,cleared),
                    (pending,False,dict(future,steady_memory=64)),
                    (pending,False,dict(future,steady_threads=22)),
                    ((56,'research-fit',dict(canonical,id='research-fit')),False,future)]:
                    a=(used,threads,0,0,0,0,p,launched,limits,f)
                    assert fits_with_future(candidate,*a)==previous.fits_with_future(candidate,*a)
                    fixtures+=1
    assert should_drain(pending,False,limits,future)
    # State accounting keeps active GPU reservations and all >600s CPU jobs.
    states=[dict(id='gpu-fixture-v17',spec=dict(gpu=True,is_fit=True,seconds=16000,memory_gib=16,threads=4)),
        dict(id='cpu-fixture-v17',spec=dict(gpu=False,is_fit=True,seconds=15000,memory_gib=22,threads=4)),
        dict(id='projection-piece-fixture-v17',spec=piece)]
    ready=[(70,'future-gpu',dict(id='future-gpu',is_fit=True,gpu=True,seconds=16000,memory_gib=38,threads=4))]
    actual=future_reservation(ready,states)
    assert (actual['steady_memory'],actual['steady_threads'],actual['bounded_cpu_jobs_running'])==(38,8,1)
    assert future_reservation([],states) is None
    assert read(previous.QUAL)['status']=='passed';adapted()
    immutable(QUAL,dict(status='passed',source=bind(Path(__file__)),previous=bind(previous.__file__),
        previous_qualification=bind(previous.QUAL),unchanged_policy_fixtures=fixtures,
        short_backfill_can_no_longer_sustain_canonical_CPU_starvation=True,
        only_when_active_GPU_fit_and_steady_reservations_allow_waiting_canonical_CPU_fit=True,
        original_actual_memory_threads_GPU_limits_and_fit_cutoff_unchanged=True,
        no_running_scheduler_or_numerical_child_preemption=True,
        tradeoff='When only bounded CPU work prevents the next registered canonical CPU fit, pause CPU refills until those <=600s jobs finish. If long jobs still block that fit, existing backfill remains available. GPU-drain and all scientific specifications remain unchanged.',
        observed_trigger='DINO-PCA768 optimizer22GiB + MiniLM N2 training16GiB leave exactly64GiB for OpenAlex U2-n60. Replenished4GiB projection pieces kept this ready canonical fit waiting.',completed_utc=now()))
    print('Canonical CPU drain qualified:',fixtures,'unchanged-policy fixtures.',flush=True)


def run():
    q=read(QUAL);assert q['status']=='passed' and q['source']==bind(Path(__file__))
    assert q['previous']==bind(previous.__file__) and q['previous_qualification']==bind(previous.QUAL)
    injected(previous.run,adapted=adapted)()


if __name__=='__main__':{'qualify':qualify,'run':run}[sys.argv[1]]()
