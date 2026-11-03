"""Retire four completed neural2D full-corpus caches with exact prefix proof."""
from .common import *
from . import capacity_dimension
from .completed_state_retirement import open_consumers
from .jobs import spec,enqueue
from .scheduler_v3 import admission_lock,campaign_disk_used
from .operational import contract
import numpy as np
import shutil,sys,time

REG=ROOT/'registrations/operations-predecessor-openalex-cache-retirement-v1.json'
OUTDIR=ROOT/'retentions/completed-predecessor-openalex-v1'
OUT=OUTDIR/'complete.json'
ENROLLED=ROOT/'audits/predecessor-openalex-retirement-enrollment-v1.json'
EXPERIMENT='UC-B2-predecessor-openalex-retirement-v1'


def register():
    assert not REG.exists();closure=PREV/'reports/resource-closure-v1.json';assert read(closure)['status']=='complete'
    items=[];proof=[bind(closure)]
    for n in (1000000,4000000):
        path=PREV/f'data/openalex/density-projections-v2-n{n}/complete.json';v=read(path);assert v['status']=='complete'
        proof.extend([bind(path),v['clean_to_serving'],v['evaluation'],v['roles']])
        for w in (1024,2048):
            name=f'n{n}-w{w}';m=v['models'][name];p=checked(m['serving_coordinates']);assert p.stat().st_size==18275644*8+128 and p.stat().st_nlink==1
            proof.extend([m['fit'],{k:m['model'][k] for k in ('path','sha256')},m['queries']])
            profiles=list((PREV/'density-scores').glob('openalex-'+name+'-*.json'));assert profiles
            for pp in profiles:
                record=read(pp);assert record['status']=='complete';proof.append(bind(pp));proof.extend(record['per_query'].values())
            items.append(dict(name=name,original=m['serving_coordinates'],projection=bind(path),clean_to_serving=v['clean_to_serving'],retained_prefix_path=str(OUTDIR/(name+'-clean1m-cpu.npy'))))
    for name in ('clean-factorial.json','serving-factorial.json','clean-density-response.json'):
        p=ROOT/'capacity-full-corpus/openalex'/name;assert read(p)['status']=='complete';proof.append(bind(p))
    assert not open_consumers([x['original']['path'] for x in items])
    proof=list({(b['path'],b['sha256']):b for b in proof}.values())
    for b in proof:checked(b)
    paths=[str(__file__),str(RUNTIME/'common.py'),str(RUNTIME/'completed_state_retirement.py'),capacity_dimension.__file__]
    job=dict(id='04-retire-predecessor-openalex-v1',seconds=600,threads=2,gpu=False)
    with admission_lock(ROOT):
        receipts=[]
        for p in (ROOT/'queue').glob('*.json'):
            j=read(checked(read(p)['spec']));q=ROOT/'jobs'/j['id']/'receipt.json';assert q.exists(),'No cache retirement with unfinished consumers';receipts.append(bind(q))
        bounds=capacity_dimension.forecast([job]);actual=campaign_disk_used(ROOT)/GIB;peak=actual+.04+.2
        assert peak<6 and shutil.disk_usage('/data').free/GIB-.04>=60 and shutil.disk_usage('/data2').free/GIB>=60 and shutil.disk_usage('/').free/GIB>=20
        assert datetime.now(timezone.utc).timestamp()+620<datetime.fromisoformat(contract()['new_work_cutoff_utc']).timestamp()
        immutable(REG,dict(status='registered',experiment_id=EXPERIMENT,created_utc=now(),campaign=bind(ROOT/'operational-contract-v2.json'),sources=[bind(p) for p in paths],predecessor_closure=bind(closure),items=items,retained_evidence=proof,terminal_current_receipts=receipts,
            authorization='Earlier owner request to clean repeatable predecessor assets not directly needed. All existing numerical queue entries terminal; next proposed H20 consumes native charts, not these neural full-population coordinates.',
            controls='Verify original hashes, one link, no open descriptors/mappings, closed predecessor, all retained models/query/profile/role evidence. Copy and byte-verify every clean1M coordinate for all four caches before any unlink. Persist complete intent first. Source data, embeddings, models, graphs and numerical outcomes remain.',
            consequence='Not a lossless full-cache archive. Four original CPU full-serving arrays unavailable after retirement; only exact CPU clean1M prefixes retained here. Any larger-coordinate replay requires separate admission and original hash verification. No replay authorized.',
            forecasts=dict(**bounds,new_retained_gib_bound=.04,prospective_storage_with_closeout_gib=peak,apparent_bytes_before=sum(Path(x['original']['path']).stat().st_size for x in items),exact_retained_prefix_bytes=4*8000128),
            stopping='One600s CPU2 attempt. Changed source/evidence, open consumer or prefix mismatch stops before deletion. Persist intent before unlink; no automatic replay of a partial transaction.',stage=job))
        j=spec(job['id'],MODULE+'.predecessor_openalex_retirement',['run'],threads=2,memory=3,seconds=600,disk=.04,outputs=[OUT],card='shared',experiment=EXPERIMENT,registration=REG,sources=paths,category='preparation')
        enqueue(j,[dict(path=str(ENROLLED),status='complete')]);immutable(ENROLLED,dict(status='complete',registration=bind(REG),job=job['id'],created_utc=now()))
    print(json.dumps(read(REG)['forecasts'],indent=2))


def run():
    start=time.monotonic();r=read(REG)
    for b in r['sources']:checked(b)
    assert read(checked(r['predecessor_closure']))['status']=='complete'
    for b in r['terminal_current_receipts']:assert read(checked(b))['status'] in ('complete','failed')
    for b in r['retained_evidence']:checked(b)
    for p in (ROOT/'queue').glob('*.json'):
        j=read(checked(read(p)['spec']))
        if not (ROOT/'jobs'/j['id']/'receipt.json').exists():assert j['id']==r['stage']['id']
    OUTDIR.mkdir(parents=True,exist_ok=True);items=[]
    assert not open_consumers([x['original']['path'] for x in r['items']])
    for v in r['items']:
        p=checked(v['original']);stat=p.stat();assert stat.st_nlink==1
        a=np.load(p,mmap_mode='r');assert a.shape==(18275644,2) and a.dtype==np.float32
        mapping=np.load(checked(v['clean_to_serving']),mmap_mode='r')[:1000000];target=Path(v['retained_prefix_path'])
        b=np.lib.format.open_memmap(target,mode='w+',dtype=np.float32,shape=(1000000,2))
        for begin in range(0,len(mapping),20000):b[begin:begin+20000]=a[mapping[begin:begin+20000]]
        b.flush();del b;b=np.load(target,mmap_mode='r')
        for begin in range(0,len(mapping),20000):assert np.array_equal(b[begin:begin+20000],a[mapping[begin:begin+20000]])
        del a,b,mapping
        items.append(dict(original=v['original'],name=v['name'],projection=v['projection'],bytes=stat.st_size,allocated_bytes=stat.st_blocks*512,retained_exact_cpu_clean1m=bind(target),regeneration=dict(wall_seconds_bound=10800,cpu_core_hours_bound=27.05,disk_gib=.15,memory_gib=16,new_replay_authorized=False,recipe='Separately admit original CPUFP32 fixed4096/8thread inference on retained model/source/PCA/roles. Require original full-coordinate/query/source-stream hashes and exact retained clean1M parity. Bound is per cache; no guaranteed restoration without verification.')))
    assert not open_consumers([x['original']['path'] for x in items])
    for v in items:assert bind(v['original']['path'])==v['original']
    intent=OUTDIR/'intent.json';immutable(intent,dict(status='verified_ready_for_retirement',registration=bind(REG),items=items,verified_retained_evidence=r['retained_evidence'],all_clean1m_prefixes_exact=True,no_open_consumers=True,created_utc=now()))
    for v in items:Path(v['original']['path']).unlink()
    preserved=[x['retained_exact_cpu_clean1m'] for x in items];reclaimed=sum(x['allocated_bytes'] for x in items)
    immutable(OUT,dict(status='complete',registration=bind(REG),intent=bind(intent),retired_artifacts=items,verified_retained_evidence=[*r['retained_evidence'],*preserved],lossless_archive=False,original_coordinate_bytes_available=False,bytes_reclaimed=reclaimed,net_allocated_bytes_reclaimed=reclaimed-sum(Path(b['path']).stat().st_blocks*512 for b in preserved),elapsed_seconds=time.monotonic()-start,completed_utc=now()))

if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
