"""Register bounded dependencies after qualification; no numerical work here."""
from .common import *
from .jobs import spec
from .queue import enqueue
import math


def launch():
    datasets=('openalex-denseon','monet-dino-pca768')
    qual=ROOT/'reports/cached-insertion-qualification-v1.json'
    dose=ROOT/'reports/insertion-dose-readout-v1.json'
    costs={}
    for ds in datasets:
        qp=ROOT/'reports'/f'anchors-2m-canary-{ds}-v1.json';q=read(qp);assert q['status']=='passed'
        costs[ds]=q['estimated_9004096_search_seconds']
        for role,count,priority in [('dev_queries',4096,11),('ref_heldout',1000000,21),('proj_8m',8000000,25)]:
            seconds=max(120,math.ceil(count/q['rows_per_second']*1.8+90))
            job=spec(f'anchors-2m-{ds}-{role}-v1','experiments.tile_zoom_round2_20261022.anchors',['role',ds,role],
                gpu=True,seconds=seconds,threads=4,memory=12,disk=count*60/2**30+.001,
                outputs=[ROOT/'anchors-2m'/ds/f'{role}.json'])
            enqueue(job,dependencies=[qp],priority=priority)
    immutable(ROOT/'registrations/full-anchor-admission-v1.json',dict(status='admitted',created_utc=now(),
        measured_search_forecast_seconds=costs,actual_support=2000000,unseen_rows_per_dataset=9004096,
        anchors_shared_by_models=True,qualification='passed both datasets; code API signature fix retained as failed job receipts',
        mandatory_work_priority='2M primary pair before optional hierarchy promotion, seeds or 3D'))
    for ds in datasets:
        for n,variants in [(2000000,['parentinsertion','uniform3']),
            (262144,['uniform3','uniform4','uniform5','adaptive','boundary_local_local','boundary_local_mixed','boundary_global_local','boundary_global_mixed'])]:
            for variant in variants:
                key=f'{ds}-{n}-N2-r2_{variant}-s42';out=ROOT/'fits'/key;level=6 if variant=='adaptive' else (int(variant[-1]) if variant.startswith('uniform') else 3)
                training=[] if variant=='parentinsertion' else [out/'training.json']
                role_counts=[('dev_queries',4096),('ref_heldout',1000000 if n==2000000 else 262144)]
                if n==2000000:role_counts.append(('proj_8m',8000000))
                shards=[]
                for role,count in role_counts:
                    anchors=ROOT/'anchors-2m'/ds/f'{role}.json' if n==2000000 else OLDROOT/'teacher-neighbors262'/ds/'complete.json'
                    for first in range(0,count,1000000):
                        size=min(1000000,count-first);jp=out/'insertion'/f'{role}.{first:08d}.json';shards.append(jp)
                        job=spec(key+f'-{role}-{first:08d}-place-v1','experiments.tile_zoom_round2_20261022.place',
                            ['shard',ds,n,variant,role,first,size,42,2],gpu=True,seconds=600 if size>262144 else 180,
                            threads=4,memory=6,disk=size*8/2**30+.002,outputs=[jp])
                        enqueue(job,dependencies=[qual,dose,anchors,*training],priority=30 if n==2000000 else 41)
                fp=out/'fit_receipt.json'
                job=spec(key+'-assemble-v1','experiments.tile_zoom_round2_20261022.place',['assemble',ds,n,variant,42,2],
                    seconds=180,threads=2,memory=6,disk=.065 if n==2000000 else .001,outputs=[fp])
                enqueue(job,dependencies=shards,priority=31 if n==2000000 else 42)
                panels=['heldout-1000000','projection-8000000','mixed-10000000'] if n==2000000 else ['heldout-262144']
                for panel in panels:
                    sp=ROOT/'scores'/key/f'z{level}'/panel/'summary.json'
                    job=spec(key+f'-{panel}-score-v1','experiments.tile_zoom_round2_20261022.score',[key,ds,panel,level],
                        seconds=1800 if n==2000000 else 300,threads=2,memory=10 if n==2000000 else 3,disk=.015,outputs=[sp])
                    enqueue(job,dependencies=[fp],priority=32 if n==2000000 else 43)
    print('Queued full anchor caches, required 2M layouts and small hierarchy/boundary layouts',flush=True)

if __name__=='__main__':launch()
