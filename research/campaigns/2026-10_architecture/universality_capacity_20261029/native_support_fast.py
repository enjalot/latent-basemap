"""Exact top-k with explicit boundary-tie repair for the larger support study."""
from .common import *
from . import native_support as study,hierarchy_math as geometry
from .jobs import spec,enqueue
from .scheduler_v3 import admission_lock,charged_cpu_seconds,alive
import numpy as np
import sys,time

REG=ROOT/'registrations/native-support-exact-selection-v2.json'
QUAL=ROOT/'reports/native-support-exact-selection-v2.json'


def nearest(q,r,qi,ri,k=15):
    """Same exhaustive FP32 distances/order as H1; avoid sorting every distance."""
    import torch
    from experiments.benchmark_20261019.truth_gpu import _cuda_distance
    from basemap.run_controller import require_active_lease
    require_active_lease();assert k==15
    torch.set_num_threads(4);torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    q,r=np.asarray(q,np.float32),np.asarray(r,np.float32)
    qi,ri=np.asarray(qi,np.int64),np.asarray(ri,np.int64)
    assert len(np.unique(ri))==len(ri) and len(r)>k
    order=np.argsort(ri,kind='stable')
    ref=torch.as_tensor(np.ascontiguousarray(r[order]),device='cuda')
    ids=torch.as_tensor(np.ascontiguousarray(ri[order]),device='cuda')
    norm=torch.linalg.vector_norm(ref,dim=1).clamp_min(1e-30)
    padded=torch.zeros((256,q.shape[1]),device='cuda',dtype=torch.float32)
    output=np.empty((len(q),k),np.int32);distances=np.empty((len(q),k),np.float32)
    for begin in range(0,len(q),256):
        n=min(256,len(q)-begin)
        padded.zero_();padded[:n]=torch.as_tensor(q[begin:begin+n],device='cuda')
        qnorm=torch.linalg.vector_norm(padded,dim=1).clamp_min(1e-30)
        d=_cuda_distance(torch,padded,ref,'cosine',qnorm,norm)[:n]
        d.masked_fill_(torch.as_tensor(qi[begin:begin+n],device='cuda')[:,None]==ids[None,:],torch.inf)
        values,selected=torch.topk(d,k,dim=1,largest=False,sorted=True)
        cutoff=values[:,-1];assert bool(torch.isfinite(cutoff).all())
        ties=(d==cutoff[:,None]).sum(1);needed=(values==cutoff[:,None]).sum(1)
        ambiguous=torch.nonzero(ties>needed).flatten().cpu().tolist()
        for row in ambiguous:
            # Reference columns already follow stable IDs. Nonzero returns
            # every cutoff tie in that order, including ties omitted by topk.
            strict=selected[row][values[row]<cutoff[row]]
            boundary=torch.nonzero(d[row]==cutoff[row]).flatten()
            selected[row]=torch.cat((strict,boundary[:k-len(strict)]))
        # Restore lexicographic (distance, stable ID) ordering, including
        # interior distance ties, over only the selected15 entries.
        selected=torch.sort(selected,dim=1).values
        local=torch.argsort(torch.gather(d,1,selected),dim=1,stable=True)
        selected=torch.gather(selected,1,local);ds=torch.gather(d,1,selected)
        assert bool(torch.isfinite(ds).all())
        output[begin:begin+n]=order[selected.cpu().numpy()]
        distances[begin:begin+n]=ds.cpu().numpy()
    return output,distances


def registry():
    r=read(REG)
    for b in r['sources']:checked(b)
    checked(r['parent']);return r


def qualify():
    registry();start=time.monotonic();rng=np.random.default_rng(30100424);records=[]
    for kind in ('random','duplicates','all_tied'):
        x=rng.normal(size=(2048,31)).astype(np.float32);x/=np.linalg.norm(x,axis=1,keepdims=True)
        if kind=='duplicates':x[:48]=x[0]
        if kind=='all_tied':x[:]=x[0]
        ids=rng.permutation(np.arange(len(x),dtype=np.int64)*17+9)
        q=x[:257];qi=ids[:257]
        a,b=geometry.nearest(q,x,qi,ids);c,d=nearest(q,x,qi,ids)
        assert np.array_equal(a,c) and np.array_equal(b,d),kind
        e,f=nearest(np.ascontiguousarray(q[::-1]),x,np.ascontiguousarray(qi[::-1]),ids)
        assert np.array_equal(c,e[::-1]) and np.array_equal(d,f[::-1]),kind
        e,f=nearest(q[:1],x,qi[:1],ids);assert np.array_equal(c[:1],e) and np.array_equal(d[:1],f)
        assert not np.any(ids[c]==qi[:,None])
        records.append(dict(kind=kind,queries=len(q),references=len(x),stable_order_distances_self_exclusion_exact=True,reverse_singleton_exact=True))
    for ds in ('openalex','monet'):
        source,role,x=study.support(ds)
        q,pos,ev=study.atlas.query_pack(ds,study.atlas.registry());qx=q['vectors'][pos[4096:4128]];qi=q['ids'][pos[4096:4128]]
        tick=time.monotonic();a,b=geometry.nearest(qx,x,qi,role.ids);old_seconds=time.monotonic()-tick
        tick=time.monotonic();c,d=nearest(qx,x,qi,role.ids);new_seconds=time.monotonic()-tick
        assert np.array_equal(a,c) and np.array_equal(b,d),ds
        witness=geometry.check_search(qx,x,qi,role.ids,c,d)
        records.append(dict(dataset=ds,queries=32,references=len(x),role='Fixed calibration only; no quality outcome',
            exact_parity=True,fp64_witness=witness,original_seconds=old_seconds,topk_seconds=new_seconds,
            timing_scope='Ordered warm/shared-host observation; not a standalone controlled speedup claim. Each graph/projection retains its own cost gate.'))
        source.close()
    immutable(QUAL,dict(status='passed',registration=bind(REG),records=records,
        algorithm='Same padded256 GEMM and FP32 cosine. Exact top15, repair all omitted cutoff ties by stable ID, then stable sort selected15 by distance/ID. No approximation, precision change or target change.',
        elapsed_seconds=time.monotonic()-start,completed_utc=now()))


def run(action,ds):
    registry();assert action in ('prepare','graphs','project') and ds in ('openalex','monet')
    if action!='prepare':
        q=read(QUAL);assert q['status']=='passed' and q['registration']==bind(REG)
    original=geometry.nearest;original_write=study.immutable
    def record(path,value):
        path=Path(path)
        if path.name.endswith('cost-admission.json'):
            path=path.with_name(path.name.replace('cost-admission.json','cost-admission-exact-v2.json'))
        original_write(path,dict(value,execution_registration=bind(REG)))
    geometry.nearest=nearest;study.immutable=record
    try:getattr(study,action)(ds)
    finally:geometry.nearest=original;study.immutable=original_write


def register():
    rows=[];retired_ids=set();parent=study.registry()
    for ds,action in [('monet','prepare'),('openalex','graphs'),('monet','graphs'),('openalex','project'),('monet','project')]:
        name=f'26-support-{action}-{ds}';p=ROOT/'queue'/(name+'.json');item=read(p);old=read(checked(item['spec']))
        folder=ROOT/'jobs'/name;receipt=folder/'receipt.json'
        if receipt.exists():assert read(receipt)['status']=='failed'
        else:
            state=folder/'state.json'
            if state.exists():assert not alive(read(state).get('child',{}))
        assert not any(Path(p).exists() for p in old['expected_outputs'])
        rows.append(dict(ds=ds,action=action,path=p,item=item,old=old,seconds=180 if action=='prepare' else old['seconds']))
        retired_ids.add(name)
    cost=study.directory('openalex')/'graph-cost-admission.json';assert read(cost)['status']=='resource_limited'
    timeout=ROOT/'jobs/26-support-prepare-monet/receipt.json';assert read(timeout)['returncode']==124
    sources=list(dict.fromkeys([str(__file__),*[b['path'] for b in parent['sources']]]))
    terminal=set();cpu=gpu=0.
    for p in (ROOT/'jobs').glob('*/receipt.json'):
        j=read(p.parent/'spec.json');v=read(p);terminal.add(j['id']);cpu+=charged_cpu_seconds(v,p.parent);gpu+=v.get('gpu_stage_seconds',0)
    for p in (ROOT/'accounting').glob('*.json'):
        v=read(p)
        if 'cpu_seconds' in v:cpu+=v['cpu_seconds'];gpu+=v.get('gpu_stage_seconds',0)
    for p in (ROOT/'queue').glob('*.json'):
        j=read(checked(read(p)['spec']))
        if j['id'] not in terminal and j['id'] not in retired_ids:
            cpu+=(j['seconds']+20)*(j['threads']+1);gpu+=j['seconds']+20 if j['gpu'] else 0
    newcpu=620*5+sum((v['seconds']+20)*(v['old']['threads']+1) for v in rows)
    newgpu=620+sum(v['seconds']+20 for v in rows if v['old']['gpu'])
    assert (cpu+newcpu)/3600<232 and (gpu+newgpu)/3600<24
    with admission_lock(ROOT):
        immutable(REG,dict(status='registered',experiment_id='UC-B2-H6-exact-selection-v2',parent=bind(study.REG),created_utc=now(),
            campaign=bind(ROOT/'operational-contract-v2.json'),sources=[bind(p) for p in sources],prior_graph_cost=bind(cost),prior_prepare_timeout=bind(timeout),
            cause='OpenAlex full-sort graph forecast3130.7s exceeded1800s. MONET262k support preparation exceeded60s. Neither produced scientific geometry outcomes.',
            changed='Exact top-k plus explicit cutoff-tie repair replaces exhaustive sorting in source-anchor searches. Identical arithmetic, stable IDs, targets, source truth and original scientific roles/gates are required. A synthetic and both-dataset calibration qualification precedes graphs/projections. One MONET preparation continuation has180s; other stage bounds and4xgraph/2xprojection forecasts remain unchanged.',
            qualification='Random, duplicate and all-tied fixtures;257 queries cross a padded batch boundary, self-exclusion, reversed/singleton equivalence; exact original full-sort agreement and FP64 witnesses on32 calibration queries against each262k support.',
            cells=[dict(old=v['old']['id'],new=v['old']['id']+'-exact-v2',seconds=v['seconds']) for v in rows],
            forecast=dict(campaign_cpu_core_hours_full_enrolled_bound=(cpu+newcpu)/3600,campaign_gpu_stage_hours_full_enrolled_bound=(gpu+newgpu)/3600,
                qualification_seconds=600,qualification_disk_gib=.005,qualification_memory_gib=8,scope='Replaced pending bounds counted once; failed attempts remain charged. Existing H6 retained-storage bound remains0.75GiB plus0.005GiB qualification metadata.'),
            stopping='One changed execution strategy. Original failed cost/timeout receipts remain. Another failure is unresolved pending a distinct evidence-based review, not an automatic retry. No approximate neighbor fallback or campaign extension.'))
        q=spec('07-native-support-exact-selection-v2',MODULE+'.native_support_fast',['qualify'],threads=4,memory=8,seconds=600,disk=.005,gpu=True,
            outputs=[QUAL],card='U8',experiment='UC-B2-H6-exact-selection-v2',registration=REG,sources=sources,category='diagnostic')
        q['priority']=3;q['research_phase']='larger_followup';q['env']={'NVIDIA_TF32_OVERRIDE':'0','CUBLAS_WORKSPACE_CONFIG':':4096:8'}
        enqueue(q,[dict(path=str(study.directory(ds)/'prepare.json'),status='complete') for ds in ('openalex','monet')])
        for v in rows:
            old=v['old'];os.replace(v['path'],ROOT/'retired-queue'/v['path'].name)
            j=dict(old,id=old['id']+'-exact-v2',seconds=v['seconds'],registration=bind(REG),source_bindings=[bind(p) for p in sources],
                argv=[PYTHON,'-m',MODULE+'.native_support_fast','run',v['action'],v['ds']])
            deps=v['item']['dependencies']+([dict(path=str(QUAL),status='passed')] if v['action']!='prepare' else [])
            enqueue(j,deps)
    print(json.dumps(read(REG)['forecast'],indent=2))


if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
