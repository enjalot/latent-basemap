"""Retire one completed, reproducible serving-coordinate cache with lineage."""
from .common import *
from .jobs import spec,enqueue
from .scheduler_v3 import admission_lock,charged_cpu_seconds
import sys

REG=ROOT/'registrations/operations-completed-density-cache-retirement-v1.json'
OUT=ROOT/'retentions/monet-native3d-density-cache-v1.json'
NAME='monet-A4000000-w1024-d3-s42'
FOLDER=SECONDARY/'density'/NAME
RESTORE_REG=ROOT/'registrations/operations-monet-density-cache-restore-v1.json'


def forecast(extra):
    terminal=set();cpu=gpu=0.
    for p in (ROOT/'jobs').glob('*/receipt.json'):
        j=read(p.parent/'spec.json');r=read(p);terminal.add(j['id']);cpu+=charged_cpu_seconds(r,p.parent);gpu+=r.get('gpu_stage_seconds',0)
    for p in (ROOT/'accounting').glob('*.json'):
        r=read(p)
        if 'cpu_seconds' in r:cpu+=r['cpu_seconds'];gpu+=r.get('gpu_stage_seconds',0)
    for p in (ROOT/'queue').glob('*.json'):
        j=read(checked(read(p)['spec']))
        if j['id'] not in terminal:cpu+=(j['seconds']+20)*(j['threads']+1);gpu+=j['seconds']+20 if j['gpu'] else 0
    assert (cpu+extra)/3600<232 and gpu/3600<24
    return dict(new_cpu_core_hours_bound=extra/3600,campaign_cpu_core_hours_full_bound=(cpu+extra)/3600,new_gpu_stage_hours=0)


def prerequisites():
    projection=read(FOLDER/'complete.json');assert projection['status']=='complete'
    fit=read(checked(projection['fit']));assert fit['status']=='complete'
    checked({k:projection['model'][k] for k in ('path','sha256')});checked(projection['queries'])
    scores=sorted((ROOT/'density-scores').glob(NAME+'-*.json'));assert len(scores)==8
    reports=sorted((ROOT/'reports').glob('density-contrast-'+NAME+'-*.json'));assert len(reports)==8
    bindings=[]
    for p in scores:
        r=read(p);assert r['status']=='complete' and r['projection']==bind(FOLDER/'complete.json')
        for b in r['per_query'].values():checked(b);bindings.append(b)
    for p in reports:assert read(p)['status']=='complete'
    consumers=[]
    for p in (ROOT/'queue').glob('*.json'):
        j=read(checked(read(p)['spec']));args=j['argv']
        if NAME in args and MODULE+'.density' in args:
            receipt=ROOT/'jobs'/j['id']/'receipt.json';assert read(receipt)['status']=='complete'
            consumers.append(bind(receipt))
    assert len(consumers)==10  # full projection, pilot, eight profiles
    return projection,dict(completed_consumers=consumers,score_profiles=[bind(p) for p in scores],paired_reports=[bind(p) for p in reports],per_query=bindings)


def register():
    from . import density
    p,proof=prerequisites();cache=checked(p['serving_coordinates']);assert cache==FOLDER/'serving.npy'
    job=read(ROOT/'jobs'/('15-density-project-'+NAME)/'spec.json')
    sources=list(dict.fromkeys([str(__file__),*[v['path'] for v in job['source_bindings']]]))
    bounds=forecast(330)
    with admission_lock(ROOT):
        immutable(REG,dict(status='registered',experiment_id='UC-B2-density-cache-retirement-v1',created_utc=now(),
            sources=[bind(p) for p in sources],campaign=bind(ROOT/'operational-contract-v2.json'),projection=bind(FOLDER/'complete.json'),
            original=dict(**p['serving_coordinates'],bytes=cache.stat().st_size),proof=proof,
            authorization='Owner requested cleanup of repeatable assets not directly needed in this campaign. This completed serving-coordinate cache is reproducible from retained model, source embeddings/roles and frozen CPU inference code.',
            scope='Remove only the92,722,800-row MONET native3D serving.npy after all eight density profiles and paired reports complete. Preserve every per-query score, truth, map/model, primary1Mprojection, query coordinates, source identities and original projection manifest. H6/H7/H8 consume their own coordinates and do not depend on this file.',
            distinction='This is reproducible-cache retirement, not lossless archival. Original cache bytes are unavailable until regeneration. All original training/projection spending remains charged; future regeneration incurs new cost.',
            regeneration=dict(command=f'{PYTHON} -m {MODULE}.density_cache_retirement restore_register',
                implementation='Re-run the exact frozen density.project CPU8thread/FP32 fixed4096 inference and same source-row order. Require original full coordinate SHA, source chunk SHA, query SHA,model/role/fit identities before recording success; preserve original complete.json.',
                prior_wall_seconds=p['elapsed_seconds'],wall_bound_seconds=10200,cpu_core_hours_bound=10220*9/3600,disk_gib=1.1,memory_gib=32,
                admission='Separate explicit admission required; not automatically scheduled. Current campaign global limits/deadline/floors still apply.'),
            forecast=bounds))
        j=spec('05-retire-completed-monet-density-cache-v1',MODULE+'.density_cache_retirement',['run'],threads=2,memory=2,seconds=90,disk=.002,
            outputs=[OUT],card='shared',experiment='UC-B2-density-cache-retirement-v1',registration=REG,sources=sources,category='preparation')
        enqueue(j)
    print(json.dumps(bounds,indent=2))


def run():
    r=read(REG)
    for b in r['sources']:checked(b)
    p,proof=prerequisites();assert proof==r['proof'];cache=checked(p['serving_coordinates'])
    assert cache.stat().st_size==r['original']['bytes']
    immutable(OUT,dict(status='retired_reproducible_cache',registration=bind(REG),original=r['original'],projection=r['projection'],
        proof=proof,regeneration=r['regeneration'],bytes_reclaimed=r['original']['bytes'],lossless_archive=False,created_utc=now()))
    cache.unlink()


def restore_register():
    r=read(REG);retired=read(OUT);assert retired['status']=='retired_reproducible_cache'
    assert not Path(r['original']['path']).exists();bounds=forecast(10220*9)
    sources=[v['path'] for v in r['sources']]
    with admission_lock(ROOT):
        immutable(RESTORE_REG,dict(status='registered',experiment_id='UC-B2-density-cache-restore-v1',parent=bind(REG),retirement=bind(OUT),
            sources=r['sources'],forecast=bounds,created_utc=now()))
        j=spec('15-restore-monet-density-cache-v1',MODULE+'.density_cache_retirement',['restore'],threads=8,memory=32,seconds=10200,disk=1.1,
            outputs=[FOLDER/'serving.npy',ROOT/'retentions/monet-density-cache-restored-v1.json'],card='shared',experiment='UC-B2-density-cache-restore-v1',
            registration=RESTORE_REG,sources=sources,category='preparation')
        enqueue(j)


def restore():
    from . import density
    r=read(RESTORE_REG)
    for b in r['sources']:checked(b)
    original=read(FOLDER/'complete.json');saved=density.immutable
    def retain_manifest(path,value):
        assert Path(path)==FOLDER/'complete.json'
        for key in ('registration','cell','dataset','fit','model','queries','serving_coordinates','clean_to_serving','evaluation','serving_rows','arithmetic','source_chunk_sha256'):
            assert value[key]==original[key],key
        checked(value['serving_coordinates'])
        immutable(ROOT/'retentions/monet-density-cache-restored-v1.json',dict(status='complete',registration=bind(RESTORE_REG),
            original_projection=bind(path),reproduced=value,original_full_sha_exact=True,completed_utc=now()))
    density.immutable=retain_manifest
    try:density.project(NAME)
    finally:density.immutable=saved


if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
