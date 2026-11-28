"""Unchanged native search; serialize the qualified full index in charged RAM."""
from .native_insertion import *
from . import native_insertion
from .scheduler import admission_lock, alive
import copy
import resource

REG = ROOT/'registrations/U1-native-search-ram-v2.json'


def verify_ram_index(cagra,index,find,cal,calids,kn,cs,out,storage,cp):
    fd=os.memfd_create('universality-native-index-roundtrip',flags=0)
    state=Path(f'/proc/self/fd/{fd}')
    try:
        start=time.monotonic();cagra.save(str(state),index,include_dataset=True)
        serialized_seconds=time.monotonic()-start;state_bytes=os.fstat(fd).st_size
        assert 0 < state_bytes <= 4*GIB, 'Serialized RAM state exceeds its additional reservation'
        digest=sha(state)
        start=time.monotonic();restored=cagra.load(str(state));reload_seconds=time.monotonic()-start
        rk,rc=find(cal,calids,restored)
        assert np.array_equal(kn,rk) and np.array_equal(cs,rc)
        del restored;cp.get_default_memory_pool().free_all_blocks()
        # This is a logical identity for retired bytes, never a claim that the
        # temporary index existed on disk at this address. The real backing
        # file is an anonymous memfd and is closed in finally, including errors.
        binding=dict(path=str(storage/'source-index.ram-roundtrip.bin'),sha256=digest)
        immutable(out/'index-roundtrip-retirement.json',dict(status='verified_for_retirement',
            index=binding,serialized_bytes=state_bytes,serialize_seconds=serialized_seconds,
            reload_seconds=reload_seconds,query_indices_similarities_bit_exact=True,
            storage='Anonymous RAM file; all bytes charged against an additional4GiB RAM reservation.',
            index_path_semantics='Logical retired-artifact address only; these bytes were never written at this filesystem path. SHA256 and size were measured on the anonymous file before close.',
            timing_scope='RAM serialization/reload, not disk I/O or a cold end-to-end service.',
            reason='Repeatable auxiliary source index; full immutable source identities and rebuild recipe retained. Future use requires reconstruction and is not a persisted warm service.',created_utc=now()))
        return state_bytes
    finally:
        os.close(fd)


def register():
    started=resource.getrusage(resource.RUSAGE_SELF)
    assert not REG.exists()
    parent=read(native_insertion.REG)
    # A CPU-only pathname/descriptor control. Actual CAGRA compatibility and
    # full neighbor/similarity parity remain mandatory inside each GPU stage.
    fd=os.memfd_create('universality-memfd-control',flags=0)
    try:
        address=Path(f'/proc/self/fd/{fd}');payload=bytes(range(256))*4096
        address.write_bytes(payload)
        assert address.read_bytes()==payload and os.fstat(fd).st_size==len(payload)
        assert sha(address)==hashlib.sha256(payload).hexdigest()
    finally:os.close(fd)
    mappings={f'15c-native-search-{ds}':f'15d-native-search-{ds}-ram-v2' for ds in ['monet','openalex']}
    pending=[]
    with admission_lock(ROOT):
        for old,new in mappings.items():
            q=read(ROOT/'queue'/(old+'.json'));s=read(checked(q['spec']));folder=ROOT/'jobs'/old
            assert not (folder/'receipt.json').exists(),old
            if (folder/'state.json').exists():
                state=read(folder/'state.json')
                assert state['status']=='deferred' and not alive(state.get('child',{})),old
            assert not any(Path(p).exists() for p in s['expected_outputs'])
            assert not (ROOT/'specs'/(new+'.job.json')).exists()
            pending.append((old,new,q,s))
        immutable(REG,dict(status='registered',experiment_id='UC-U1-native-search-ram-v2',created_utc=now(),
            campaign=bind(ROOT/'campaign.json'),parent=bind(native_insertion.REG),
            sources=parent['sources']+[bind(__file__)],
            purpose='Run the already registered native baseline within the storage ceiling by moving only its temporary full-index serialization to anonymous RAM. No changed search, audit roster, insert recipe, thresholds, scientific targets or data roles.',
            scientific_hypothesis_changed=False,
            source_search=parent['source_search'],insertion=parent['insertion'],pilot=parent['pilot'],
            unchanged_numerics='The search function is copied from the bound v1 source, replacing only the temporary file roundtrip block with verify_ram_index. Exact calibration and reference recall thresholds and all candidate construction remain identical.',
            code_derivation=bind(ROOT/'audits/native-search-ram-code-derivation-v2.json'),
            cpu_memfd_control=dict(passed=True,bytes=len(payload),separate_path_reopen=True,sha256_exact=True),
            forecast=dict(each_gpu_stage_seconds=3600,cpu_threads=4,host_memory_gib=52,
                extra_ram_bytes_cap=4*GIB,physical_disk_gib=.2,
                serialized_size_basis='1M canonical768D FP32 vectors plus1M by64 uint32 graph entries total3.10GiB before a small header;4GiB additional RAM reserved. Full size asserted at runtime.',
                retained_array_bytes=1006656*15*(4+4),disk_margin='0.2GiB covers query/reference neighbor/similarity arrays and metadata; full index has no physical campaign disk allocation.'),
            artifact_semantics='A retirement receipt records measured full serialized bytes, SHA256 and neighbor/similarity reload parity before the RAM file closes. Its owned path is an explicitly logical retired-artifact address. Complete rebuild/source/layout/search evidence remains on disk.',
            cost_scope='RAM serialization/reload times cannot stand in for disk I/O or cold-service latency. Full index bytes, source construction/search time and additional RAM are retained costs.',
            stopping='Fail closed on full CAGRA serialization/reload mismatch, source-search qualification,4GiB extra RAM bound, or any ordinary campaign limit. Failure stops this execution identity; no gate relaxation or automatic alternate attempt.',
            superseded_zero_execution_ids=mappings,old_specs=[q['spec'] for _,_,q,_ in pending]))
        for old,new,q,s in pending:
            replacement=copy.deepcopy(s);replacement.update(id=new,experiment_id='UC-U1-native-search-ram-v2',registration=bind(REG),memory_gib=52,disk_gib=.2,disk_by_volume_gib={'/data':.16,'/data2':.04})
            replacement['argv']=[v.replace(MODULE+'.native_insertion',MODULE+'.native_search_ram_v2') for v in s['argv']]
            replacement['source_bindings'].append(bind(__file__))
            folder=ROOT/'jobs'/old;immutable(folder/'spec.json',s)
            state=read(folder/'state.json') if (folder/'state.json').exists() else dict(id=old,spec=s)
            write(folder/'state.json',dict(state,status='superseded',replacement=new,updated_utc=now()))
            immutable(folder/'receipt.json',dict(id=old,status='superseded',registration=bind(REG),replacement=new,
                cpu_seconds=0.,gpu_stage_seconds=0.,wall_seconds=0.,elapsed_seconds=0.,completed_utc=now(),
                reason='Never numerically admitted; serialize unchanged full state in charged RAM instead of disk. Previous admission overhead remains separately charged.'))
            enqueue(replacement,q['dependencies'])
    usage=resource.getrusage(resource.RUSAGE_SELF)
    write(ROOT/'accounting/native-search-ram-registration-v2.json',dict(id='native-search-ram-registration-v2',category='preparation',card='U1',
        cpu_seconds=usage.ru_utime+usage.ru_stime-started.ru_utime-started.ru_stime+.05,gpu_stage_seconds=0.,
        basis='Measured registration and CPU-only memfd-control usage plus0.05CPU-second interpreter allowance.',updated_utc=now()))
    print(json.dumps(dict(status='registered',registration=bind(REG),replacement_ids=mappings)))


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
    source.close()


if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
