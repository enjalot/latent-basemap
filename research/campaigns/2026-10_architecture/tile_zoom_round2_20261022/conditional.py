"""Choose only registered follow-ups after mandatory scale/hierarchy outcomes."""
from .common import *
from .jobs import spec
from .queue import enqueue
from .scheduler import disk_used
from datetime import datetime


def enqueue_case(c, *, registration=None, readout_module='experiments.tile_zoom_round2_20261022.followup_readout', priority_offset=0):
    registration=registration or ROOT/'registrations/conditional-followups-v1.json'
    priority=lambda value:value+priority_offset
    ds,n,v,seed,d=c['dataset'],c['n'],c['variant'],c['seed'],c['dimension']
    k=f'{ds}-{n}-N{d}-r2_{v}-s{seed}';out=ROOT/'fits'/k;z=6 if v=='adaptive' else int(v[-1]) if v.startswith('uniform') else 3
    deps=[]
    if v!='parentinsertion':
        p=out/'training.json';job=spec(k+'-fit-v1','experiments.tile_zoom_round2_20261022.fit',[ds,n,v,seed,d],gpu=True,fit=True,
            seconds=600 if n==2000000 else 180,threads=4,memory=16 if n==2000000 else 6,disk=.05 if n==2000000 else .005,outputs=[p])
        enqueue(job,dependencies=[registration],priority=priority(60));deps=[p]
        job=spec(k+'-training-review-v1','experiments.tile_zoom_round2_20261022.review_artifacts',['training',k],seconds=300,threads=2,memory=4,disk=.001,outputs=[p.with_name('training_review.json')]);enqueue(job,dependencies=[p],priority=priority(62))
    parts=[];roles=[('dev_queries',4096),('ref_heldout',1000000 if n==2000000 else 262144)]
    if n==2000000:roles.append(('proj_8m',8000000))
    for role,count in roles:
        anchor=ROOT/'anchors-2m'/ds/f'{role}.json' if n==2000000 else OLDROOT/'teacher-neighbors262'/ds/'complete.json'
        for first in range(0,count,1000000):
            size=min(1000000,count-first);p=out/'insertion'/f'{role}.{first:08d}.json';parts.append(p)
            job=spec(k+f'-{role}-{first:08d}-place-v1','experiments.tile_zoom_round2_20261022.place',['shard',ds,n,v,role,first,size,seed,d],
                gpu=True,seconds=600 if size>262144 else 180,threads=4,memory=6,disk=size*d*4/2**30+.002,outputs=[p])
            enqueue(job,dependencies=[anchor,*deps,registration],priority=priority(61))
    fp=out/'fit_receipt.json';job=spec(k+'-assemble-v1','experiments.tile_zoom_round2_20261022.place',['assemble',ds,n,v,seed,d],seconds=300,threads=2,memory=6,disk=.1 if d==3 else .065,outputs=[fp]);enqueue(job,dependencies=parts,priority=priority(62))
    panels=['heldout-1000000','projection-8000000','mixed-10000000'] if n==2000000 else ['heldout-262144'];scores=[]
    for panel in panels:
        p=ROOT/'scores'/k/f'z{z}'/panel/'summary.json';scores.append(p)
        job=spec(k+'-'+panel+'-score-v1','experiments.tile_zoom_round2_20261022.score',[k,ds,panel,z],seconds=1800 if n==2000000 else 300,threads=2,memory=10 if n==2000000 else 3,disk=.015,outputs=[p]);enqueue(job,dependencies=[fp],priority=priority(63))
    p=ROOT/'reports'/f"conditional-{c['id']}-v1.json";job=spec(c['id']+'-readout-v1',readout_module,[c['id']],seconds=600,threads=2,memory=4,disk=.003,outputs=[p]);enqueue(job,dependencies=scores,priority=priority(64))
    if n==2000000:
        panel='projection-8000000';vp=ROOT/'views'/k/f'z{z}'/panel/'summary.json'
        job=spec(k+'-viewport-v1','experiments.tile_zoom_round2_20261022.viewport',['run',k,ds,panel,z],seconds=3600,threads=2,memory=10,disk=.004,outputs=[vp]);enqueue(job,dependencies=scores,priority=priority(65))
        job=spec(k+'-viewport-review-v1','experiments.tile_zoom_round2_20261022.viewport',['review',k,ds,panel,z],seconds=600,threads=2,memory=10,disk=.001,outputs=[vp.with_name('review.json')]);enqueue(job,dependencies=[vp],priority=priority(66))
    ep=ROOT/'tile-exports'/k/'manifest.json';job=spec(k+'-tile-export-v1','experiments.tile_zoom_round2_20261022.tile_export',[k],seconds=600,threads=2,memory=8 if n==2000000 else 4,disk=.17 if d==3 else .13 if n==2000000 else .008,outputs=[ep]);enqueue(job,dependencies=scores,priority=priority(65))
    job=spec(k+'-export-review-v1','experiments.tile_zoom_round2_20261022.review_artifacts',['export',k],seconds=600,threads=2,memory=8 if n==2000000 else 4,disk=.001,outputs=[ep.with_name('review.json')]);enqueue(job,dependencies=[ep],priority=priority(66))


def choose():
    datasets=('openalex-denseon','monet-dino-pca768');large={ds:read(ROOT/'reports'/f'large-{ds}-v1.json') for ds in datasets}
    hierarchy={ds:read(ROOT/'reports'/f'hierarchy-{ds}-v1.json') for ds in datasets};cases=[];options=[]
    for ds,r in large.items():
        if r['decisions']['learning']['passed'] and r['decisions']['total']['retention_8m'] and r['decisions']['total']['retention_10m']:
            effect=next(c['budgets']['B15']['difference'] for c in r['comparisons'] if c['panel']=='projection-8000000' and c['contrast']=='learning')
            options.append((effect,ds,2000000,'uniform3'))
    small=[]
    for ds,r in hierarchy.items():
        for p in r['promotions']:
            if p['passed_registered_gate']:small.append((p['gain_over_prior_fine'],ds,262144,p['variant']))
    seed_choices=options or small
    if seed_choices:
        _,ds,n,v=max(seed_choices);cases.append(dict(id='optimization-seed43',dataset=ds,n=n,variant=v,seed=43,dimension=2,
            reason='Largest passing learning gain at2M, else largest passing small hierarchy gain; parent seed and insertion draws remain42.'))
    if small:
        _,ds,n,v=max(small);cases.append(dict(id='selected-hierarchy-2m',dataset=ds,n=2000000,variant=v,seed=42,dimension=2,
            reason='Largest passing262Khierarchy B15 gain; same selected owner recipe tested atactual2M.'))
    cases.append(dict(id='openalex-voxel-insertion',dataset='openalex-denseon',n=2000000,variant='parentinsertion',seed=42,dimension=3,
        reason='Registered insertion follow-up on accepted3Dparent; exact2Manchors shared with2D.'))
    contract=read(ROOT/'campaign.json');receipts=[read(p) for p in (ROOT/'jobs').glob('*/receipt.json')]
    remaining_gpu=contract['resources']['gpu_stage_hours_cap']*3600-sum(r['gpu_stage_seconds'] for r in receipts)
    remaining_disk=contract['resources']['new_disk_bytes_cap']-disk_used(ROOT)
    # Reserve completion/export/CPU-artifact space and time for mandatory work.
    reserve_gpu=120;reserve_disk=.2*2**30;admitted=[];deferred=[]
    for c in cases:
        gpu=1600 if c['dimension']==3 else 1250 if c['n']==2000000 else 150
        disk=(.43 if c['dimension']==3 else .36 if c['n']==2000000 else .035)*2**30
        if remaining_gpu-gpu>=reserve_gpu and remaining_disk-disk>=reserve_disk and datetime.now().astimezone()<datetime.fromisoformat(contract['new_fit_cutoff_utc']):
            c.update(reserved_gpu_seconds=gpu,reserved_output_bytes=int(disk));admitted.append(c);remaining_gpu-=gpu;remaining_disk-=disk
        else:deferred.append(dict(**c,reason_not_admitted='Remaining cumulative GPU/disk/cutoff budget after mandatory reserve'))
    reg=dict(status='registered',created_utc=now(),cases=admitted,deferred=deferred,
        sources=[bind(ROOT/'reports'/f'{mode}-{ds}-v1.json') for mode in ('large','hierarchy') for ds in datasets],
        selection_policy='One strongest passing optimization repeat; one strongest passing hierarchy scale-up; then3Dparent insertion. No extra architecture search.',
        parent_seed_remains42=True,quality_roles='exposed dev only',remaining_gpu_seconds_after_reserves=remaining_gpu,remaining_disk_bytes_after_reserves=remaining_disk)
    immutable(ROOT/'registrations/conditional-followups-v1.json',reg)
    for c in admitted:enqueue_case(c)
    print('Conditional follow-ups admitted',[(c['id'],c['dataset'],c['variant']) for c in admitted],flush=True)

if __name__=='__main__':choose()
