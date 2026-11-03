"""Retire closed H37 reference caches after preserving all query predictions."""
from .common import *
from . import chart_capacity_work_register as budgets
from .completed_state_retirement import open_consumers
from .jobs import spec,enqueue
from .scheduler_v3 import admission_lock
import numpy as np
import time
import sys

REG=ROOT/'registrations/operations-closed-resolution-cache-v1.json'
FOLDER=ROOT/'retentions/closed-resolution-cache-v1'
OUTPUT=FOLDER/'complete.json'
ENROLLED=ROOT/'audits/closed-resolution-cache-enrolled-v1.json'
JOB='04-retire-closed-resolution-cache-v1'


def consumers():
    terminal=[]
    for p in (ROOT/'queue').glob('*.json'):
        j=read(checked(read(p)['spec']))
        if j['id']==JOB:continue
        receipt=ROOT/'jobs'/j['id']/'receipt.json'
        assert receipt.exists(), 'Unreviewed unfinished consumer '+j['id']
        assert read(receipt)['status'] in ('complete','failed')
        terminal.append(bind(receipt))
    return dict(terminal_receipts=terminal,
        future_consumers='Proposed H39 uses existing H25 labels/baseline profiles/retainedqueries and H20native teacher/H24router, not H37 reference arrays. H37 results remain inprofiles/contrasts and exact retainedquerymembers. A possible broadK H37 fidelity diagnostic is deferred; it would require separately admitted reconstruction. No new consumer may assume retired paths are available.')


def register():
    assert not REG.exists();items=[];evidence=[]
    review=ROOT/'audits/hierarchy-chart-resolution-depth-v1-completed-review-v1.json'
    assert read(review)['status']=='passed'
    for ds in ('openalex','monet'):
        out=ROOT/'hierarchy'/ds/'chart-resolution-depth-v1'
        paths=[]
        for cell in ('resolution','depth'):
            projection=out/cell/'projection.json';original=read(projection)['arrays'];p=checked(original)
            assert p.stat().st_nlink==1 and not p.is_symlink();paths.append(p)
            items.append(dict(dataset=ds,cell=cell,original=original,projection=bind(projection),
                retained_path=str(FOLDER/(ds+'-'+cell+'-queries.npz'))))
        evidence.extend(bind(p) for p in out.rglob('*') if p.is_file() and p not in paths)
    targets={i['original']['path'] for i in items};assert not open_consumers(targets)
    paths=[__file__,str(RUNTIME/'common.py'),str(RUNTIME/'completed_state_retirement.py'),budgets.__file__,
        str(RUNTIME/'jobs.py'),str(RUNTIME/'scheduler_v3.py'),str(RUNTIME/'operational.py')]
    stage=dict(id=JOB,action='retire',seconds=60,threads=2,memory=3,disk=.003,gpu=False,fit=False)
    with admission_lock(ROOT):
        proof=consumers();f=budgets.forecast([stage]);assert not budgets.failures(f),budgets.failures(f)
        immutable(REG,dict(status='registered',experiment_id='UC-B2-closed-resolution-cache-v1',created_utc=now(),
            campaign=bind(ROOT/'operational-contract-v2.json'),sources=[bind(p) for p in paths],items=items,
            retained_evidence=evidence,completed_review=bind(review),consumer_proof=proof,stage=stage,forecasts=f,
            authorization='Owner authorized cleanup of repeatable assets not directly needed in this campaign. All H37/H38 and every queued numerical consumer closed; proposed H39 explicitly independent of these reference caches.',
            controls='Four completed1M reference-coordinate NPZ containers only. Preserve every nonreference member exactly with dtype/shape/content hash, originalfile identity and durable synchronized intent before unlink. Preserve all finalmodels/Adam/RNG, labels, root/router, profiles, contrasts and cost records. Reject openhandles/unknownconsumers/identitychanges.',
            consequence='Not lossless archive; full H37 reference arrays unavailable without new bounded reconstruction. All query predictions retain exactbytes in namednewNPZ; no immediate cache replay authorized.',
            stopping='One60sCPU2attempt,.003GiB additional retention/temp storage. No reclamation credit until closure; no automaticretry.'))
        j=spec(JOB,MODULE+'.closed_resolution_cache_retirement',['run'],threads=2,memory=3,seconds=60,disk=.003,
            outputs=[OUTPUT],card='shared',experiment='UC-B2-closed-resolution-cache-v1',registration=REG,sources=paths,category='preparation')
        enqueue(j,[dict(path=str(ENROLLED),status='complete')])
        immutable(ENROLLED,dict(status='complete',registration=bind(REG),created_utc=now()))
    print(json.dumps(dict(registration=bind(REG),forecast=f),indent=2))


def sync(path):
    fd=os.open(str(path),os.O_RDONLY)
    try:os.fsync(fd)
    finally:os.close(fd)


def run():
    start=time.monotonic();r=read(REG)
    for b in r['sources']:checked(b)
    targets={i['original']['path'] for i in r['items']}
    assert not open_consumers(targets);proof=consumers()
    for b in r['retained_evidence']:checked(b)
    FOLDER.mkdir(parents=True,exist_ok=True);items=[];kept=[]
    for i in r['items']:
        p=checked(i['original']);stat=p.stat();assert stat.st_nlink==1 and not p.is_symlink()
        retained={};members=[]
        with np.load(p) as a:
            assert set(a.files)=={'reference_d3','queries_d3','queries_d3_sibling'}
            for name in a.files:
                v=a[name];isref=name=='reference_d3'
                assert v.dtype==np.float32 and v.shape==((1000000,3) if isref else (5120,3))
                members.append(dict(name=name,dtype=str(v.dtype),shape=list(v.shape),full_array_sha256=hashlib.sha256(v.tobytes()).hexdigest(),policy='retire_reference_array' if isref else 'retain_entire_member'))
                if not isref:retained[name]=v
        path=Path(i['retained_path']);np.savez_compressed(path,**retained)
        with np.load(path) as a:
            assert set(a.files)==set(retained)
            for k,v in retained.items():assert a[k].dtype==v.dtype and np.array_equal(a[k],v)
        sync(path);kept.append(bind(path))
        items.append(dict(dataset=i['dataset'],cell=i['cell'],original=i['original'],projection=i['projection'],
            kind='completed_one_million_learned_reference_cache',bytes=stat.st_size,allocated_bytes=stat.st_blocks*512,
            retained_queries=bind(path),members=members,regeneration=dict(recipe='Separately admit frozen H37 jointprojection for thisdataset using retained models/source/roles. Verifyfullarray hashes andretainedquerymembers. OriginalNPZserializedbytes notpromised. Boundsharedacrossbothcells ofonedataset, notadditiveperfile.',
                wall_seconds_bound=600,gpu_stage_hours_bound=620/3600,cpu_core_hours_bound=620*5/3600,memory_gib=12,disk_gib=.023,new_replay_authorized=False)))
    assert sum(Path(b['path']).stat().st_blocks*512 for b in kept)<.003*GIB
    assert not open_consumers(targets);proof=consumers()
    for i in items:checked(i['original'])
    intent=FOLDER/'intent.json';immutable(intent,dict(status='verified_ready_for_retirement',registration=bind(REG),items=items,
        verified_retained_evidence=[*r['retained_evidence'],*kept],consumer_proof=proof,all_retained_members_byte_exact=True,created_utc=now()))
    sync(intent);sync(FOLDER)
    for i in items:
        p=Path(i['original']['path']);p.unlink();sync(p.parent)
    reclaimed=sum(i['allocated_bytes'] for i in items)
    immutable(OUTPUT,dict(status='complete',registration=bind(REG),intent=bind(intent),retired_artifacts=items,
        verified_retained_evidence=[*r['retained_evidence'],*kept],lossless_archive=False,original_full_coordinate_bytes_available=False,
        allocated_bytes_reclaimed=reclaimed,net_allocated_bytes_reclaimed=reclaimed-sum(Path(b['path']).stat().st_blocks*512 for b in kept),
        elapsed_seconds=time.monotonic()-start,completed_utc=now()));sync(OUTPUT);sync(FOLDER)


if __name__=='__main__':globals()[sys.argv[1]]()
