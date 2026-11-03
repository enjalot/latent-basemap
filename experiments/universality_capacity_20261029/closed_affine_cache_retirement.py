"""Retire closed H31 reference caches, preserving every query/diagnostic member."""
from .common import *
from . import chart_capacity_work_register as budgets
from .completed_state_retirement import open_consumers
from .jobs import spec, enqueue
from .scheduler_v3 import admission_lock
import numpy as np
import sys
import time

REG = ROOT/'registrations/operations-closed-affine-cache-v1.json'
FOLDER = ROOT/'retentions/closed-affine-cache-v1'
OUTPUT = FOLDER/'complete.json'
ENROLLED = ROOT/'audits/closed-affine-cache-enrolled-v1.json'
JOB = '04-retire-closed-affine-cache-v1'


def consumers():
    terminal, independent = [], []
    for p in (ROOT/'queue').glob('*.json'):
        j = read(checked(read(p)['spec']))
        receipt = ROOT/'jobs'/j['id']/'receipt.json'
        if receipt.exists():
            terminal.append(bind(receipt))
            continue
        if j['id']==JOB:
            continue
        assert j['id'].startswith('71-parent-group-offsets-'), 'Unreviewed unfinished consumer '+j['id']
        assert j['registration']==bind(ROOT/'registrations/hierarchy-parent-group-offsets-v1.json')
        assert j['argv'][2] in (MODULE+'.parent_group_offsets', MODULE+'.parent_group_offsets_evaluate')
        independent.append(dict(spec=read(p)['spec'], reason='Reviewed H34 inputs and code use H20/H24 native fits, H29 frames and H30 query placements. No H31 small-reference cache read.'))
    return dict(terminal_receipts=terminal, independent_unfinished=independent,
        future_consumers='Proposed locality reinsertion uses H33 native fits and H32 probes/targets; proposed full static index uses H24/H27 fits/hashes. Neither requires H31 reference arrays. Any new consumer must bind explicit retained query data or separately admit reconstruction.')


def register():
    assert not REG.exists()
    items, evidence = [], []
    for ds in ('openalex','monet'):
        out = ROOT/'hierarchy'/ds/'local-affine-v2'
        projection = out/'small-projection.json'
        b = read(projection)['arrays']
        p = checked(b)
        assert p.stat().st_nlink==1 and not p.is_symlink()
        items.append(dict(dataset=ds, original=b, projection=bind(projection),
            retained_path=str(FOLDER/(ds+'-queries-and-diagnostics.npz'))))
        for f in out.rglob('*'):
            if f.is_file() and f!=p:
                evidence.append(bind(f))
    targets={i['original']['path'] for i in items}
    assert not open_consumers(targets)
    source_paths=[__file__, str(RUNTIME/'common.py'), str(RUNTIME/'completed_state_retirement.py'),
        budgets.__file__, str(RUNTIME/'jobs.py'), str(RUNTIME/'scheduler_v3.py'), str(RUNTIME/'operational.py')]
    stage=dict(id=JOB,action='retire',seconds=300,threads=2,memory=3,disk=.006,gpu=False,fit=False)
    with admission_lock(ROOT):
        proof=consumers();f=budgets.forecast([stage]);assert not budgets.failures(f),budgets.failures(f)
        immutable(REG,dict(status='registered',experiment_id='UC-B2-closed-affine-cache-v1',created_utc=now(),
            campaign=bind(ROOT/'operational-contract-v2.json'),sources=[bind(p) for p in source_paths],items=items,
            retained_evidence=evidence,consumer_proof=proof,stage=stage,forecasts=f,
            authorization='Owner authorized cleanup of repeatable research assets no longer directly needed. All H31 reference-consuming stages are terminal; remaining H34 is explicitly independent.',
            controls='Remove only the two closed1M H31 NPZ containers after retaining every nonreference query/weight/statistic/sibling member exactly. Record every original member dtype/shape/content hash, fullfile identity and a synchronized durable intent before unlink. Preserve every other H31 result and all native fits/source/roles/graphs upstream. Reject open handles, unknown consumers or changed identities.',
            consequence='Not a lossless archive. Two1M coordinate arrays per dataset become unavailable. All query placements and weight diagnostics remain exact in a named retained artifact. Reconstruction requires new admission and original fullarray hash verification; no replay authorized by retirement.',
            stopping='One300sCPU2attempt with.006GiB new temporary/retained storage. No reclamation credited until successful completion. Unknown consumer or identity/retention mismatch stops before unlink; no automatic transaction replay.'))
        j=spec(JOB,MODULE+'.closed_affine_cache_retirement',['run'],threads=2,memory=3,seconds=300,disk=.006,
            outputs=[OUTPUT],card='shared',experiment='UC-B2-closed-affine-cache-v1',registration=REG,
            sources=source_paths,category='preparation')
        enqueue(j,[dict(path=str(ENROLLED),status='complete')])
        immutable(ENROLLED,dict(status='complete',registration=bind(REG),created_utc=now()))
    print(json.dumps(dict(registration=bind(REG),forecast=f),indent=2))


def sync(path):
    fd=os.open(str(path),os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def run():
    start=time.monotonic();r=read(REG)
    for b in r['sources']:
        checked(b)
    targets={i['original']['path'] for i in r['items']}
    assert not open_consumers(targets)
    proof=consumers()
    for b in r['retained_evidence']:
        checked(b)
    FOLDER.mkdir(parents=True,exist_ok=True)
    items,kept=[],[]
    for i in r['items']:
        p=checked(i['original']);s=p.stat()
        assert s.st_nlink==1 and not p.is_symlink()
        arrays=np.load(p);retained={};members=[]
        assert {k for k in arrays.files if k.startswith('reference_')}=={'reference_bary','reference_affine'}
        for name in arrays.files:
            v=arrays[name];isref=name.startswith('reference_')
            assert not isref or v.shape==(1000000,3)
            members.append(dict(name=name,dtype=str(v.dtype),shape=list(v.shape),
                full_array_sha256=hashlib.sha256(v.tobytes()).hexdigest(),policy='retire_reference_array' if isref else 'retain_entire_member'))
            if not isref:
                retained[name]=v
        path=Path(i['retained_path']);np.savez_compressed(path,**retained)
        with np.load(path) as a:
            assert set(a.files)==set(retained)
            for k,v in retained.items():
                assert a[k].dtype==v.dtype and np.array_equal(a[k],v)
        arrays.close();sync(path);kept.append(bind(path))
        items.append(dict(original=i['original'],kind='completed_one_million_affine_coordinate_cache',
            bytes=s.st_size,allocated_bytes=s.st_blocks*512,projection=i['projection'],retained_queries_and_diagnostics=bind(path),members=members,
            regeneration=dict(recipe='Separately admit the frozen H31v2 small projection with retained source/support/roles/nativefits; verify every fullarray hash and retained querymember. Original NPZ serialized bytes are not promised.',
                wall_seconds_bound=1200,gpu_stage_hours_bound=1220/3600,cpu_core_hours_bound=1220*5/3600,
                memory_gib=16,disk_gib=.03,new_replay_authorized=False)))
    assert sum(Path(b['path']).stat().st_blocks*512 for b in kept)<.006*GIB
    assert not open_consumers(targets);proof=consumers()
    for i in items:
        checked(i['original'])
    intent=FOLDER/'intent.json';immutable(intent,dict(status='verified_ready_for_retirement',registration=bind(REG),
        items=items,verified_retained_evidence=[*r['retained_evidence'],*kept],consumer_proof=proof,
        all_retained_members_byte_exact=True,created_utc=now()))
    sync(intent);sync(FOLDER)
    for i in items:
        path=Path(i['original']['path']);path.unlink();sync(path.parent)
    reclaimed=sum(i['allocated_bytes'] for i in items)
    immutable(OUTPUT,dict(status='complete',registration=bind(REG),intent=bind(intent),retired_artifacts=items,
        verified_retained_evidence=[*r['retained_evidence'],*kept],lossless_archive=False,
        original_full_coordinate_bytes_available=False,allocated_bytes_reclaimed=reclaimed,
        net_allocated_bytes_reclaimed=reclaimed-sum(Path(b['path']).stat().st_blocks*512 for b in kept),
        elapsed_seconds=time.monotonic()-start,completed_utc=now()))
    sync(OUTPUT);sync(FOLDER)


if __name__=='__main__':
    globals()[sys.argv[1]]()
