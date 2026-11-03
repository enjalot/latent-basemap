"""Retire completed reproducible wide3D corpus caches after every consumer closes."""
from .common import *
from . import capacity_full_corpus as scientific,capacity_full_stream_execution_v2 as execution,capacity_dimension
from .completed_state_retirement import open_consumers
from .jobs import spec,enqueue
import sys,time

REG=ROOT/'registrations/operations-completed-wide-density-cache-retirement-v1.json'
OUT=ROOT/'retentions/completed-wide-density-v1/complete.json'
INTENT=OUT.with_name('intent.json')
ENROLLED=ROOT/'audits/completed-wide-density-cache-retirement-enrollment-v1.json'
EXPERIMENT='UC-B2-completed-wide-density-cache-retirement-v1'


def registry():
    r=read(REG)
    for b in r['sources']:checked(b)
    for b in r['parents']:checked(b)
    return r


def prerequisites():
    r=registry();items=[];proof=[]
    for ds,row in r['roster'].items():
        for job in row['consumer_jobs']:
            p=ROOT/'jobs'/job/'receipt.json';assert read(p)['status']=='complete';proof.append(bind(p))
        manifest=Path(row['projection']);v=read(manifest);assert v['status']=='complete'
        assert v['cell']['dataset']==ds and v['cell']['width']==2048 and v['cell']['dimension']==3
        assert v['serving_rows']==scientific.COUNTS[ds]['serving']
        expected=SECONDARY/'density'/scientific.name(ds)/'serving.npy';cache=checked(v['serving_coordinates']);assert cache==expected
        fit=read(checked(v['fit']));assert fit['status']=='complete' and fit['successful_updates']==650874
        for b in [v['fit'],{k:v['model'][k] for k in ('path','sha256')},v['queries'],v['clean_to_serving'],v['evaluation']]:checked(b);proof.append(b)
        directory=Path(row['report_folder'])
        for name in ('verified.json','clean-factorial.json','serving-factorial.json','clean-density-response.json'):
            p=directory/name;assert read(p)['status']=='complete';proof.append(bind(p))
        verified=read(directory/'verified.json');assert verified['same_full_source_stream_hash'] and verified['clean4m_coordinates_exact']
        for policy,n in scientific.COUNTS[ds].items():
            p=scientific.profile_paths(ds,policy,n)[3];s=read(p)
            assert s['status']=='complete' and s['projection']==bind(manifest)
            for b in s['per_query'].values():checked(b);proof.append(b)
            proof.append(bind(p))
        partial=SECONDARY/'capacity-density'/ds/'complete.json';p=read(partial)
        for b in (p['clean_coordinates'],p['queries']):checked(b);proof.append(b)
        stat=cache.stat();assert stat.st_size==v['serving_rows']*3*4+128
        items.append(dict(dataset=ds,original=v['serving_coordinates'],bytes=stat.st_size,allocated_bytes=stat.st_blocks*512,
            projection=bind(manifest),model=v['model'],prior_projection_wall_seconds=v['elapsed_seconds'],
            regeneration=dict(implementation='Separately register the same bound density.project CPU-FP32/fixed4096/8thread path into a fresh namespace. Require original coordinate SHA,query SHA,source stream SHA,model/role/source bindings and clean4M parity before calling the cache restored. Preserve the original manifest.',
                wall_seconds_bound=scientific.PROJECT_SECONDS[ds],cpu_core_hours_bound=(scientific.PROJECT_SECONDS[ds]+20)*9/3600,
                disk_gib=.25 if ds=='openalex' else 1.1,memory_gib=16 if ds=='openalex' else 32,new_replay_authorized=False)))
    assert not open_consumers([v['original']['path'] for v in items])
    return items,list({(b['path'],b['sha256']):b for b in proof}.values())


def run():
    start=time.monotonic();r=registry();items,proof=prerequisites()
    immutable(INTENT,dict(status='verified_ready_for_retirement',registration=bind(REG),items=items,verified_retained_evidence=proof,
        no_open_file_consumers=True,created_utc=now()))
    for item in items:
        p=checked(item['original']);assert p.stat().st_size==item['bytes'];p.unlink()
    assert all(not Path(item['original']['path']).exists() for item in items)
    immutable(OUT,dict(status='complete',registration=bind(REG),intent=bind(INTENT),retired_artifacts=items,verified_retained_evidence=proof,
        lossless_archive=False,original_coordinate_bytes_available=False,
        bytes_reclaimed=sum(item['allocated_bytes'] for item in items),
        scope='Completed reproducible corpus coordinates only. Inference weights,allquery coordinates,allper-query/aggregate scores,truths,density summaries,fullsource identities,verified4M overlap andoriginal projection manifests remain. New local-window studies do not consume either full-corpus coordinate cache. Original spending remains charged; any regeneration is new spending.',
        elapsed_seconds=time.monotonic()-start,completed_utc=now()))


def register():
    from .scheduler_v3 import admission_lock
    roster={};dependencies=[]
    for ds,reg in [('openalex',scientific.REG),('monet',execution.REG)]:
        r=read(reg);stages=[j for j in r['stages'] if j.get('dataset',ds)==ds]
        ids=[j['id'] for j in stages]
        assert len(ids)==(8 if ds=='openalex' else 7)
        folder=scientific.folder(ds) if ds=='openalex' else execution.folder(ds)
        roster[ds]=dict(consumer_jobs=ids,projection=str(SECONDARY/'density'/scientific.name(ds)/'complete.json'),report_folder=str(folder))
        dependencies += [dict(path=str(ROOT/'jobs'/name/'receipt.json'),status='complete') for name in ids]
    paths=[__file__,REPO/'experiments/universality_capacity_20261029/common.py',REPO/'experiments/universality_capacity_20261029/completed_state_retirement.py',
        scientific.__file__,execution.__file__,capacity_dimension.__file__]
    for parent in (scientific.REG,execution.REG):paths += [b['path'] for b in read(parent)['sources']]
    paths=list(dict.fromkeys(map(str,paths)))
    job=dict(id='04-retire-completed-wide-density-v1',seconds=180,threads=2,gpu=False)
    with admission_lock(ROOT):
        bounds=capacity_dimension.forecast([job])
        immutable(REG,dict(status='registered',experiment_id=EXPERIMENT,created_utc=now(),campaign=bind(ROOT/'operational-contract-v2.json'),
            parents=[bind(scientific.REG),bind(execution.REG)],sources=[bind(p) for p in paths],roster=roster,
            authorization='Owner requested cleanup of repeatable research assets not directly needed by the campaign. Completed full-corpus wide3D coordinate caches are reconstructible from retained frozen models/source roles. The next window-population investigation needs storage,not these caches.',
            controls='All15full-population consumer stages must have complete receipts. Verify complete profiles/per-query arrays,comparisons,full-source identities and4Mparity. Verify retained model/query/partial-coordinate bytes; require no open file consumers before unlinking. Never retire an active or incomplete cache.',
            consequence='Not lossless archival. Original full coordinate bytes become unavailable until a separately registered regeneration verifies their original hash. All numerical conclusions/per-query evidence and maps remain retained. Regeneration costs are additional.',
            expected_reclaimed_apparent_bytes=sum(scientific.COUNTS[ds]['serving']*3*4+128 for ds in roster),
            forecast=dict(**bounds,new_retained_gib_bound=.004,wall_seconds_bound=180,memory_gib=2),
            stopping='One bounded transaction,with verified intent persisted first. Missing/changed evidence,nonterminal consumers or open descriptors stop deletion. If interrupted between intent andcompletion,preserve both andreview the partial transaction under a new execution identity; no automatic retry.',stage=job))
        j=spec(job['id'],MODULE+'.completed_wide_density_retirement',['run'],threads=2,memory=2,seconds=180,disk=.004,
            outputs=[OUT],card='shared',experiment=EXPERIMENT,registration=REG,sources=paths,category='preparation')
        enqueue(j,[dict(path=str(ENROLLED),status='complete'),*dependencies])
        immutable(ENROLLED,dict(status='complete',registration=bind(REG),jobs=[job['id']],forecast=bounds,created_utc=now()))
    print(json.dumps(read(REG)['forecast'],indent=2))


if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
