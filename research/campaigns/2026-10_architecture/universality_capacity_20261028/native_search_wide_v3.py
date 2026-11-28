"""One wider-frontier source-search continuation; exact gates stay unchanged."""
from .native_insertion import *
from . import native_search_ram_v2, native_reload_diagnostic

REG=ROOT/'registrations/U1-native-search-wide-frontier-v3.json'


def repeat_gate(out,label,pairs,expected=None):
    base=pairs[0] if expected is None else expected
    checks=[dict(indices_bit_exact=bool(np.array_equal(base[0],kn)),similarities_bit_exact=bool(np.array_equal(base[1],cs))) for kn,cs in pairs]
    ap=out/(label+'-repeat-parity.npz');np.savez_compressed(ap,**{str(i)+'_'+key:value for i,(kn,cs) in enumerate(pairs) for key,value in [('nearest',kn),('cosine',cs)]})
    passed=all(c['indices_bit_exact'] and c['similarities_bit_exact'] for c in checks)
    immutable(out/(label+'-repeat-parity.json'),dict(status='complete',passed=passed,registration=bind(REG),checks=checks,arrays=bind(ap),created_utc=now()))
    assert passed, (label,'five-call exact selected-output parity failed; no further recipe admitted')


def verify_ram_index(cagra,index,find,cal,calids,kn,cs,out,storage,cp):
    fd=os.memfd_create('universality-native-wide-index',flags=0);state=Path(f'/proc/self/fd/{fd}')
    try:
        t=time.monotonic();cagra.save(str(state),index,include_dataset=True);serialization=time.monotonic()-t
        size=os.fstat(fd).st_size;assert 0<size<=4*GIB;digest=sha(state)
        t=time.monotonic();restored=cagra.load(str(state));reload=time.monotonic()-t
        pairs=[find(cal,calids,restored) for _ in range(5)];repeat_gate(out,'restored',pairs,(kn,cs))
        os.ftruncate(fd,0);cagra.save(str(state),restored,include_dataset=True)
        assert os.fstat(fd).st_size==size and sha(state)==digest,'Full serialized-state parity failed'
        del restored;cp.get_default_memory_pool().free_all_blocks()
        immutable(out/'index-roundtrip-retirement.json',dict(status='verified_for_retirement',index=dict(path=str(storage/'source-index.ram-roundtrip.bin'),sha256=digest),serialized_bytes=size,serialize_seconds=serialization,reload_seconds=reload,
            query_indices_similarities_bit_exact=True,original_and_restored_five_call_exact_parity=True,serialized_state_bit_exact=True,storage='Anonymous RAM file, closed after validation; logical retired address never existed on disk.',timing_scope='RAM serialization/reload, not disk or cold-service latency.',created_utc=now()))
        return size
    finally:os.close(fd)


def register():
    assert not REG.exists();dp=ROOT/'reports/native-reload-diagnostic-openalex-v1.json';diagnosis=read(dp)
    assert diagnosis['status']=='complete' and diagnosis['serialization']['bit_exact_bytes'] and diagnosis['changed_output_queries']>0
    old=read(native_search_ram_v2.REG);files=[__file__,native_search_ram_v2.__file__,native_reload_diagnostic.__file__,*input_files(),'/data/latent-basemap/cuml-env/lib/python3.12/site-packages/cuvs/neighbors/cagra/cagra.pyx']
    recipe=dict(old['source_search']);recipe['itopk_size']=1024
    immutable(REG,dict(status='registered',experiment_id='UC-U1-native-search-wide-frontier-v3',created_utc=now(),campaign=bind(ROOT/'campaign.json'),parent=bind(native_search_ram_v2.REG),diagnosis=bind(dp),sources=[bind(p) for p in files],
        hypothesis='A fourfold larger retained search frontier may eliminate unstable selected-neighbor omissions while preserving affordable source lookup. This tests one changed search recipe after observed candidate instability; it does not establish deterministic search in general.',
        basis='The diagnostic found byte-identical serialized state but changing candidates and selected outputs on2/256 calibration queries. Their FP64 candidate-union boundary gaps were0.00245/0.00277, far larger than observed roughly2e-7 reranking discrepancies. Candidate omission, rather than a close numerical tie, explains those observed changes.',
        source_search=recipe,implementation_reference='Installed cuVS25.2 cagra.pyx documents itopk_size as the retained intermediate search frontier and accuracy/speed control. Current official documentation agrees: https://docs.nvidia.com/cuvs/api-reference/python-api-neighbors-cagra . No determinism guarantee is assumed.',
        changes='Only itopk_size changes256 to1024. Graph construction, search_width8,128 candidates/batch,FP32 reranking, source roles, exact-recall gates and downstream insertion are unchanged. Five consecutive original calls and five restored calls must all have exactly the same selected15 indices/similarities; complete serialized state must also match. Stronger parity checks do not relax the original gate.',
        roster='OpenAlex only; fixed256 calibration queries and256 preselected clean-reference witnesses. Full6656-query and clean1M reference search only after cost and original/restored parity qualification. No neural fit or fresh outcomes.',
        artifact_identity='Distinct v3 directory and source-array paths. Only after complete qualification publish the previously absent canonical search.json consumed by already registered downstream stages; it binds this new experiment and all new arrays. Failed v2 receipts/admission remain unchanged. MONET retains its qualified v2 recipe.',
        forecast=dict(each_gpu_stage_seconds=1200,cpu_threads=4,host_memory_gib=52,disk_gib=.2,maximum_gpu_hours=1/3,maximum_cpu_core_hours_with_controller=5/3,calibration_only_cost_gate='Twice measured median per256 search projected over1006656 queries, plus actual source construction and180s; must fit remaining1200s stage.'),
        portfolio='Previously forecast total31.17-32.67 GPU-stage hours plus at most0.25 diagnostic and0.333 continuation remains under34 at forecast upper bound33.253; actual scheduler charges and remaining-time admission remain authoritative. No resource cap increases.',
        stopping='One changed frontier recipe only. Fail closed and retain evidence on repetition, serialization, recall, forecast, identity or resource failure. No further frontier/algorithm sweep or automatic alternate recipe this batch. Failed comparison remains unresolved.'))
    j=spec('09zz-native-search-openalex-wide-frontier-v3',MODULE+'.native_search_wide_v3',['search','openalex'],python='/data/latent-basemap/cuml-env/bin/python',threads=4,memory=52,seconds=1200,gpu=True,disk=.2,
        outputs=[ROOT/'data/openalex/native-insertion-wide-frontier-v3/search.json',ROOT/'data/openalex/native-insertion-v1/search.json'],card='U1',experiment='UC-U1-native-search-wide-frontier-v3',registration=REG,sources=files)
    j['disk_by_volume_gib']={'/data':.16,'/data2':.04};j['env']={'NVIDIA_TF32_OVERRIDE':'0'};enqueue(j,[dict(path=str(dp),status='complete')])
    immutable(ROOT/'accounting/native-wide-search-preparation-v3.json',dict(id='native-wide-search-preparation-v3',category='preparation',card='U1',cpu_seconds=60,gpu_stage_seconds=0,created_utc=now()))


def search(ds):
    assert ds=='openalex'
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
    params=cagra.SearchParams(itopk_size=1024,search_width=8,max_queries=128)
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
    out=ROOT/'data'/ds/'native-insertion-wide-frontier-v3';out.mkdir(exist_ok=True);storage=SECONDARY/'native-insertion'/(ds+'-wide-frontier-v3');storage.mkdir(parents=True,exist_ok=True)
    erp=ROOT/'data'/ds/'evaluation-v1/complete.json';er=read(erp);qpack=np.load(checked(er['queries']));a=er['query_ranges']['calibration'][0];cal=qpack['vectors'][a:a+256];calids=qpack['ids'][a:a+256]
    find(cal,calids);times=[];repeats=[]
    for _ in range(5):
        s=time.monotonic();kn,cs=find(cal,calids);times.append(time.monotonic()-s);repeats.append((kn,cs))
    repeat_gate(out,'original',repeats)
    cq=cp.asarray(cal);cq/=cp.linalg.norm(cq,axis=1,keepdims=True);audit=_audit_exact(cp,x,cq,kn,np.arange(256,dtype=np.int32),15)
    assert audit['mean_recall_at_15']>=.95 and audit['p10_recall_at_15']>=.90,audit
    forecast=2*np.median(times)*(1000000+len(qpack['ids']))/256+canonical['elapsed_seconds']+180
    immutable(out/'search-admission.json',dict(status='admitted' if forecast<1200-(time.monotonic()-t) else 'resource_limited',registration=bind(REG),calibration_search_seconds=times,forecast_remaining_seconds=float(forecast),elapsed_seconds=time.monotonic()-t,created_utc=now()))
    assert forecast<1200-(time.monotonic()-t),'Measured source-search forecast exceeds this bounded stage'
    state_bytes=verify_ram_index(cagra,index,find,cal,calids,kn,cs,out,storage,cp)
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
    immutable(ROOT/'data'/ds/'native-insertion-v1/search.json',read(out/'search.json'))
    source.close()

if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
