"""Qualified source search and reusable frozen-layout UMAP insertion baseline."""
from .common import *
from .jobs import spec,enqueue
from . import sources,canonical_input,native_fits,profiles,observed_training
import numpy as np
import sys,time,gc

REG=ROOT/'registrations/U1-native-insertion-v1.json'
HIER=REPO/'experiments/hierarchy'


def input_files():
    from experiments.benchmark_20261019 import projection_search,metrics,map_rank_tree
    return [__file__,sources.__file__,canonical_input.__file__,native_fits.__file__,profiles.__file__,observed_training.__file__,
            projection_search.__file__,metrics.__file__,map_rank_tree.__file__,HIER/'umap_frozen_transform.py',HIER/'umap_query_parallel.py',
            '/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/window-umap-source-v1/umap/umap_.py',
            '/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/window-umap-source-v1/umap/layouts.py']


def register():
    immutable(REG,dict(status='registered',experiment_id='UC-U1-native-insertion-v1',created_utc=now(),campaign=bind(ROOT/'campaign.json'),parent=bind(native_fits.REG),sources=[bind(p) for p in input_files()],
        question='What unseen-query utility and total state/cost accompany the fitted nonparametric layouts on the same clean1M reference population?',
        roster='Both already frozen A1M seed42 layouts. All6656 query-pack rows and clean1M references. Fitted-A query members retain their actual fitted coordinates; unseen rows use insertion. No model-quality selection.',
        source_search=dict(method='cuVS25.2 CAGRA',graph_degree=64,intermediate_graph_degree=128,build_algo='nn_descent',nn_descent_niter=20,candidates=128,itopk_size=256,search_width=8,batch=128,rerank='Canonical FP32 normalized cosine,15 unique nonself targets',audit='256 calibration queries and256 preselected clean-reference queries against exhaustive frozen support; mean>=.95,p10>=.90, complete-boundary fractional recall.'),
        insertion=dict(method='Qualified inherited independent-query frozen UMAP-SGD',neighbors=15,epochs=100,negative_sample_rate=5,seed=42,query_parallel=True,batch=2048,
            note='Explicit15-nonself bipartite insertion recipe; fitted graph has15nonself+self (n_neighbors16). Do not claim bitwise equality with public transform at n_neighbors16. Existing standard single-query15 and partition/permutation controls remain applicable.'),
        pilot='Time256 calibration source searches after construction; forecast full query/reference search before admitting the loop. Time1024 calibration insertions before the1M-reference loop. Reject a forecast outside the bounded stage or remaining batch; do not shrink dev roster.',
        reusable_state='Roundtrip serialize the complete source index including normalized source vectors; require identical calibration neighbor indices/similarities after reload. Record full bytes and reload time. Retire that repeatable index after this check under an immutable receipt to respect storage; retain layout, frozen source identities, rebuild recipe and complete search outputs. Future service requires measured reconstruction; no persisted warm-service claim.',
        cost='Count original layout fit, new source reads/PCA, source-index construction, source search, insertion, scoring, temporary serialized bytes, resident vectors/index/layout and all inherited dependencies distinctly. Map-only coordinates are not the whole serving state.',
        stopping='Source hashes, exact search recall, serialization parity, insertion fixed-reference and permutation controls, or resources failing blocks only this baseline stage. No gate changes and no confirmation.',
        forecast=dict(search_each_wall_bound_seconds=3600,search_host_gib=48,search_peak_temporary_disk_gib=3.4,insertion_each_wall_bound_seconds=10800,insertion_cpu_threads=8)))
    for ds in ['openalex','monet']:
        out=ROOT/'data'/ds/'native-insertion-v1'
        j=spec('15c-native-search-'+ds,MODULE+'.native_insertion',['search',ds],python='/data/latent-basemap/cuml-env/bin/python',threads=4,memory=48,seconds=3600,gpu=True,disk=3.4,
            outputs=[out/'search.json'],card='U1',experiment='UC-U1-native-insertion-v1',registration=REG,sources=input_files())
        j['disk_by_volume_gib']={'/data':3.4};j['env']={'NVIDIA_TF32_OVERRIDE':'0'}
        enqueue(j,[dict(path=str(SECONDARY/'native'/f'{ds}-A1000000-s42/fit.json'),status='complete')])
        j=spec('16c-native-insert-'+ds,MODULE+'.native_insertion',['insert',ds],threads=8,memory=8,seconds=10800,disk=.03,
            outputs=[out/'projection.json'],card='U1',experiment='UC-U1-native-insertion-v1',registration=REG,sources=input_files())
        j['disk_by_volume_gib']={'/data':.03};enqueue(j,[dict(path=str(out/'search.json'),status='complete')])
        enqueue(spec('18-native-score-'+ds,MODULE+'.native_insertion',['score',ds],threads=4,memory=8,seconds=3600,disk=.03,
            outputs=[ROOT/'native-scores'/(ds+'-A1M-s42-clean1M.json')],card='U1',experiment='UC-U1-native-insertion-v1',registration=REG,sources=input_files()),
            [dict(path=str(out/'projection.json'),status='complete'),dict(path=str(ROOT/'data'/ds/'truth-clean-v1/complete.json'),status='complete')])


def search(ds):
    from basemap.run_controller import require_active_lease
    require_active_lease();import cupy as cp
    from cuvs.neighbors import cagra
    from experiments.benchmark_20261019.projection_search import _audit_exact
    t=time.monotonic();r=read(REG)
    for b in r['sources']:checked(b)
    cp.get_default_memory_pool().set_limit(size=29*GIB)
    source=sources.Source(ds);role=source.role('train_A_1000000');fitp=SECONDARY/'native'/f'{ds}-A1000000-s42/fit.json';fit=read(fitp)
    xx,region,canonical=canonical_input.prepare(ds,role.name,len(role));assert canonical['normalized_input_sha256']==fit['input_sha256']
    x=cp.asarray(xx);x/=cp.linalg.norm(x,axis=1,keepdims=True);trainids=cp.asarray(role.ids.astype(np.int64));build=time.monotonic()
    index=cagra.build(cagra.IndexParams(metric='sqeuclidean',graph_degree=64,intermediate_graph_degree=128,build_algo='nn_descent',nn_descent_niter=20),x)
    cp.cuda.Stream.null.synchronize();build_seconds=time.monotonic()-build
    params=cagra.SearchParams(itopk_size=256,search_width=8,max_queries=128)
    def find(vectors,ids,idx=None):
        idx=index if idx is None else idx;nearest=np.empty((len(vectors),15),np.int32);cosine=np.empty((len(vectors),15),np.float32)
        for a in range(0,len(vectors),128):
            q=cp.asarray(np.ascontiguousarray(vectors[a:a+128]));q/=cp.linalg.norm(q,axis=1,keepdims=True)
            _,raw=cagra.search(params,idx,q,128);cand=cp.asarray(raw,dtype=cp.int64);assert bool(cp.all((cand>=0)&(cand<len(x))))
            cand.sort(axis=1);sims=cp.einsum('bkd,bd->bk',x[cand],q);bad=cp.zeros(cand.shape,dtype=cp.bool_);bad[:,1:]=cand[:,1:]==cand[:,:-1]
            bad|=trainids[cand]==cp.asarray(ids[a:a+len(q)],dtype=cp.int64)[:,None];sims[bad]=-cp.inf
            order=cp.argsort(-sims,axis=1,kind='stable')[:,:15];selected=cp.take_along_axis(sims,order,axis=1);assert bool(cp.isfinite(selected).all())
            nearest[a:a+len(q)]=cp.asnumpy(cp.take_along_axis(cand,order,axis=1));cosine[a:a+len(q)]=cp.asnumpy(selected)
        return nearest,cosine
    out=ROOT/'data'/ds/'native-insertion-v1';out.mkdir(exist_ok=True);storage=SECONDARY/'native-insertion'/ds;storage.mkdir(parents=True,exist_ok=True)
    erp=ROOT/'data'/ds/'evaluation-v1/complete.json';er=read(erp);qpack=np.load(checked(er['queries']));a=er['query_ranges']['calibration'][0];cal=qpack['vectors'][a:a+256];calids=qpack['ids'][a:a+256]
    find(cal,calids);times=[]
    for _ in range(3):
        s=time.monotonic();kn,cs=find(cal,calids);times.append(time.monotonic()-s)
    cq=cp.asarray(cal);cq/=cp.linalg.norm(cq,axis=1,keepdims=True);audit=_audit_exact(cp,x,cq,kn,np.arange(256,dtype=np.int32),15)
    assert audit['mean_recall_at_15']>=.95 and audit['p10_recall_at_15']>=.90,audit
    forecast=2*np.median(times)*(1000000+len(qpack['ids']))/256+canonical['elapsed_seconds']+180
    immutable(out/'search-admission.json',dict(status='admitted' if forecast<3600-(time.monotonic()-t) else 'resource_limited',registration=bind(REG),calibration_search_seconds=times,forecast_remaining_seconds=float(forecast),elapsed_seconds=time.monotonic()-t,created_utc=now()))
    assert forecast<3600-(time.monotonic()-t),'Measured source-search forecast exceeds this bounded stage'
    state=storage/'source-index.roundtrip.bin';s=time.monotonic();cagra.save(str(state),index,include_dataset=True);serialized_seconds=time.monotonic()-s;state_binding=bind(state);state_bytes=state.stat().st_size
    s=time.monotonic();restored=cagra.load(str(state));reload_seconds=time.monotonic()-s;rk,rc=find(cal,calids,restored);assert np.array_equal(kn,rk) and np.array_equal(cs,rc)
    del restored;cp.get_default_memory_pool().free_all_blocks()
    immutable(out/'index-roundtrip-retirement.json',dict(status='verified_for_retirement',index=state_binding,serialized_bytes=state_bytes,serialize_seconds=serialized_seconds,reload_seconds=reload_seconds,
        query_indices_similarities_bit_exact=True,reason='Repeatable auxiliary source index; complete source identities and rebuild recipe retained. Rebuild time is required for future use; this is not a persisted warm service.',created_utc=now()))
    state.unlink()
    s=time.monotonic();qn,qc=find(qpack['vectors'],qpack['ids']);query_seconds=time.monotonic()-s;np.save(storage/'queries.nearest.npy',qn);np.save(storage/'queries.cosine.npy',qc)
    ref=source.role('reference_clean',1000000);rx,rregion,refcanonical=canonical_input.prepare(ds,ref.name,len(ref));s=time.monotonic();rn,rc=find(rx,ref.ids);reference_search_seconds=time.monotonic()-s
    probe=np.sort(np.random.default_rng(271028).choice(len(ref),256,replace=False));rq=cp.asarray(rx[probe]);rq/=cp.linalg.norm(rq,axis=1,keepdims=True)
    refaudit=_audit_exact(cp,x,rq,rn[probe],np.arange(256,dtype=np.int32),15);assert refaudit['mean_recall_at_15']>=.95 and refaudit['p10_recall_at_15']>=.90,refaudit
    np.save(storage/'reference.nearest.npy',rn);np.save(storage/'reference.cosine.npy',rc)
    immutable(out/'search.json',dict(status='complete',experiment_id=r['experiment_id'],registration=bind(REG),dataset=ds,fit=bind(fitp),roles=bind(source.role_path),evaluation=bind(erp),canonical_support=canonical,canonical_reference=refcanonical,
        arrays={key:bind(storage/(key+'.npy')) for key in ['queries.nearest','queries.cosine','reference.nearest','reference.cosine']},
        calibration_exact_audit=audit,reference_exact_audit=refaudit,source_index_build_seconds=build_seconds,query_search_seconds=query_seconds,reference_search_seconds=reference_search_seconds,
        full_serialized_serving_index_bytes=state_bytes,support_fp32_bytes=1000000*768*4,fitted_layout_bytes=1000000*2*4,index_retirement=bind(out/'index-roundtrip-retirement.json'),
        reusable_status='Roundtrip-qualified source index can be reconstructed from immutable source support and recipe; serialized scratch was retired. Include reconstruction latency for cold use.',elapsed_seconds=time.monotonic()-t,completed_utc=now()))
    source.close()


def insert(ds):
    t=time.monotonic();r=read(REG)
    for b in r['sources']:checked(b)
    sys.path.insert(0,str(HIER));from umap_frozen_transform import insert as place
    import numba
    numba.set_num_threads(8)
    out=ROOT/'data'/ds/'native-insertion-v1';sr=read(out/'search.json');fit=read(checked(sr['fit']));layout=np.load(checked(fit['coordinates']));arrays={k:np.load(checked(b),mmap_mode='r') for k,b in sr['arrays'].items()}
    er=read(checked(sr['evaluation']));qp=np.load(checked(er['queries']));a,b=er['query_ranges']['calibration'];kn=arrays['queries.nearest'][a:b];cs=arrays['queries.cosine'][a:b]
    def project(nn,co):return place(layout,np.ascontiguousarray(nn),np.ascontiguousarray(co),epochs=100,negative_sample_rate=5,seed=42,query_parallel=True)[0]
    whole=project(kn[:8],cs[:8]);rev=project(kn[:8][::-1],cs[:8][::-1])[::-1];chunk=np.r_[project(kn[:4],cs[:4]),project(kn[4:8],cs[4:8])];assert np.array_equal(whole,rev) and np.array_equal(whole,chunk)
    s=time.monotonic();project(kn,cs);pilot=time.monotonic()-s;forecast=pilot*(1000000+6656)/1024*2.0+120
    immutable(out/'insertion-admission.json',dict(status='admitted' if forecast<10800-(time.monotonic()-t) else 'resource_limited',registration=bind(REG),calibration_queries=1024,pilot_seconds=pilot,forecast_remaining_seconds=forecast,
        permutation_bit_exact=True,partition_bit_exact=True,created_utc=now()))
    assert forecast<10800-(time.monotonic()-t),'Measured insertion forecast exceeds bounded stage'
    storage=SECONDARY/'native-insertion'/ds;coordinates={};timings={}
    for name in ['queries','reference']:
        nn=arrays[name+'.nearest'];co=arrays[name+'.cosine'];z=np.empty((len(nn),2),np.float32);s=time.monotonic()
        for start in range(0,len(z),2048):
            z[start:start+2048]=project(nn[start:start+2048],co[start:start+2048])
            if start%65536==0:write(out/'insertion-live.json',dict(status='running',role=name,rows=start+min(2048,len(z)-start),total=len(z),updated_utc=now()))
        timings[name]=time.monotonic()-s
        if name=='queries':
            source=sources.Source(ds);train=source.role('train_A_1000000');order=np.argsort(train.ids);sortedids=train.ids[order];where=np.searchsorted(sortedids,qp['ids']);present=(where<len(train))&(sortedids[np.minimum(where,len(train)-1)]==qp['ids'])
            assert present.sum()==512;z[present]=layout[order[where[present]]];source.close()
        path=storage/(name+'.coordinates.npy');np.save(path,z);coordinates[name]=bind(path)
    immutable(out/'projection.json',dict(status='complete',experiment_id=r['experiment_id'],registration=bind(REG),dataset=ds,search=bind(out/'search.json'),fit=sr['fit'],evaluation=sr['evaluation'],coordinates=coordinates,
        insertion_seconds=timings,calibration_pilot_seconds=pilot,fitted_queries_preserved=512,qualification=bind(out/'insertion-admission.json'),full_reference_fixed=True,
        elapsed_seconds=time.monotonic()-t,completed_utc=now()))


def score(ds):
    from experiments.benchmark_20261019 import metrics,map_rank_tree
    from experiments.benchmark_20261019.truth import source_distances
    t=time.monotonic();prp=ROOT/'data'/ds/'native-insertion-v1/projection.json';pr=read(prp);er=read(checked(pr['evaluation']));q=np.load(checked(er['queries']))
    tp=ROOT/'data'/ds/'truth-clean-v1/complete.json';trr=read(tp);pos=np.asarray(trr['query_pack_positions'],np.int64);tr=observed_training.load_truth(trr['records']['1000000']['directory'])
    qm=np.load(checked(pr['coordinates']['queries']))[pos];rm=np.load(checked(pr['coordinates']['reference']),mmap_mode='r');source=sources.Source(ds);role=source.role('reference_clean',1000000);qi=q['ids'][pos]
    start=time.monotonic();rank=map_rank_tree.exact_map_rank_tree(qm,rm,qi,role.ids,tr);result=metrics.score_exact(qm,rm,qi,role.ids,tr,scaled_fractions=(.0001,.001,.01),rank_result=rank);seconds=time.monotonic()-start
    top=result['map_top15_reference_positions'];unique,inv=np.unique(top,return_inverse=True);x=role[unique];lookup=inv.reshape(top.shape);excess=np.empty(top.shape,np.float64)
    for i in range(len(qi)):excess[i]=np.maximum(source_distances(q['vectors'][pos[i]],x[lookup[i]],'cosine').astype(np.float64)-tr['cutoff'][i],0)
    result['top15_source_distance_excess']=excess;result['inverse_budget']=profiles.inverse_budgets(result);result['inverse_targets']=profiles.TARGETS;result['query_ids']=qi;result['query_pack_positions']=pos
    groups={}
    for name,(a,b) in er['query_ranges'].items():
        ix=np.flatnonzero((pos>=a)&(pos<b))
        if len(ix):
            sub=profiles.subset(result,ix);s=metrics._summary(sub);s['recall_uncertainty']=profiles.mean_intervals(sub['recall'],q['families'][pos[ix]]);s['zero_recovery_fraction']=(sub['recall']==0).mean(0).tolist()
            s['inverse_budget_quantiles']=np.quantile(sub['inverse_budget'],[.1,.5,.9,.95,.99],axis=0).tolist();groups[name]=s
    out=ROOT/'native-scores';out.mkdir(exist_ok=True);name=ds+'-A1M-s42-clean1M';arr=out/(name+'.npz');np.savez_compressed(arr,**{k:v for k,v in result.items() if isinstance(v,np.ndarray)})
    immutable(out/(name+'.json'),dict(status='complete',registration=bind(REG),dataset=ds,projection=bind(prp),truth=bind(tp),per_query=bind(arr),groups=groups,map_rank_seconds=seconds,
        validity='Source-search recall, fixed-layout insertion, exact rank/ties and role identity qualified.',mechanism='Fitted free coordinates plus15-neighbor frozen insertion, separate from neural shared mapping.',utility='Same clean1M query/reference profile; full source-search/insertion state and cost retained.',promotion='Not assessed.',elapsed_seconds=time.monotonic()-t,completed_utc=now()))
    source.close()


if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
