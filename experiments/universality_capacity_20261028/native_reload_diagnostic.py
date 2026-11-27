"""One bounded diagnosis of the failed OpenAlex index roundtrip gate."""
from .common import *
from .jobs import spec, enqueue
from . import sources, canonical_input, native_insertion, native_search_ram_v2
import numpy as np
import sys, time

REG = ROOT/'registrations/U1-native-reload-diagnostic-v1.json'


def comparison(a, b):
    return dict(indices_bit_exact=bool(np.array_equal(a['nearest'], b['nearest'])),
                similarities_bit_exact=bool(np.array_equal(a['cosine'], b['cosine'])),
                candidate_sets_bit_exact=bool(np.array_equal(a['candidates'], b['candidates'])),
                changed_neighbor_rows=int(np.any(a['nearest'] != b['nearest'], axis=1).sum()),
                changed_similarity_rows=int(np.any(a['cosine'] != b['cosine'], axis=1).sum()),
                changed_candidate_rows=int(np.any(a['candidates'] != b['candidates'], axis=1).sum()),
                maximum_ordered_similarity_difference=float(np.max(np.abs(a['cosine'].astype(np.float64)-b['cosine']))))


def register():
    assert not REG.exists()
    failure=ROOT/'jobs/15d-native-search-openalex-ram-v2/receipt.json'
    assert read(failure)['status']=='failed'
    files=[__file__, native_search_ram_v2.__file__, *native_insertion.input_files()]
    immutable(REG,dict(status='registered',experiment_id='UC-U1-native-reload-diagnostic-v1',created_utc=now(),campaign=bind(ROOT/'campaign.json'),sources=[bind(p) for p in files],
        failure=bind(failure),hypothesis='A failed exact roundtrip may originate in unstable candidate search, reranking arithmetic, or serialized index state. Repeated calls on one original and one restored index distinguish those observations without relaxing the failed gate.',
        roster='Only OpenAlex, the identical frozen A1M support and first256 calibration queries. No development outcomes or insertion are produced. Rebuild once with the unchanged CAGRA recipe; two warm calls, five recorded original calls, full RAM serialization/reload, five restored calls, then one further original call.',
        measurements='Retain every sorted128-candidate list, selected15 indices and FP32 similarity; compare all recorded calls with the first original call and within each index. Serialize the restored index as well and compare complete file hashes and bytes. Audit all distinct selected-neighbor arrays against exhaustive FP32 support. For changed rows, recompute FP64 cosine from the same device-normalized source/query values on the union of recorded candidates, and report candidate-set misses, within-set reranking and boundary gaps. Diagnostic FP64 values never replace the official recipe.',
        identical_recipe=read(native_search_ram_v2.REG)['source_search'],
        stopping='One bounded reconstruction/diagnosis only. Any failed input, finite, index-size or resource check stops it. It does not produce the missing search.json, approve insertion, change the original parity gate or automatically retry. A subsequent changed recipe requires a new identity and forecast.',
        resources=dict(gpu_stage_seconds=900,cpu_threads=4,memory_gib=52,disk_gib=.02,max_extra_serialized_ram_gib=4,maximum_new_gpu_hours=.25,maximum_cpu_core_hours_with_controller=1.25),
        uncertainty='Exact observations on this reconstructed index and calibration panel; no guarantee of future determinism, no comparison with the now-retired failed index bytes.'))
    j=spec('09z-native-reload-diagnostic-openalex',MODULE+'.native_reload_diagnostic',['run'],python='/data/latent-basemap/cuml-env/bin/python',threads=4,memory=52,seconds=900,gpu=True,disk=.02,
        outputs=[ROOT/'reports/native-reload-diagnostic-openalex-v1.json'],card='U1',experiment='UC-U1-native-reload-diagnostic-v1',registration=REG,sources=files)
    j['env']={'NVIDIA_TF32_OVERRIDE':'0'}
    enqueue(j,[dict(path=str(failure),status='failed')])
    immutable(ROOT/'accounting/native-reload-diagnostic-preparation-v1.json',dict(id='native-reload-diagnostic-preparation-v1',category='preparation',card='U1',cpu_seconds=60,gpu_stage_seconds=0,created_utc=now()))


def run():
    from basemap.run_controller import require_active_lease
    require_active_lease()
    import cupy as cp
    from cuvs.neighbors import cagra
    from experiments.benchmark_20261019.projection_search import _audit_exact
    start=time.monotonic();reg=read(REG)
    for b in reg['sources']:checked(b)
    cp.get_default_memory_pool().set_limit(size=29*GIB)
    source=sources.Source('openalex');role=source.role('train_A_1000000')
    fp=SECONDARY/'native/openalex-A1000000-s42/fit.json';fit=read(fp)
    xx,region,canonical=canonical_input.prepare('openalex',role.name,len(role))
    assert canonical['normalized_input_sha256']==fit['input_sha256']
    x=cp.asarray(xx);x/=cp.linalg.norm(x,axis=1,keepdims=True);trainids=cp.asarray(role.ids.astype(np.int64))
    t=time.monotonic();index=cagra.build(cagra.IndexParams(metric='sqeuclidean',graph_degree=64,intermediate_graph_degree=128,build_algo='nn_descent',nn_descent_niter=20),x)
    cp.cuda.Stream.null.synchronize();build_seconds=time.monotonic()-t
    params=cagra.SearchParams(itopk_size=256,search_width=8,max_queries=128)
    ep=ROOT/'data/openalex/evaluation-v1/complete.json';er=read(ep);qp=np.load(checked(er['queries']));a=er['query_ranges']['calibration'][0]
    cal=qp['vectors'][a:a+256];calids=qp['ids'][a:a+256]

    def find(idx):
        nearest=np.empty((256,15),np.int32);cosine=np.empty((256,15),np.float32);candidates=np.empty((256,128),np.int32)
        for a in range(0,256,128):
            q=cp.asarray(np.ascontiguousarray(cal[a:a+128]));q/=cp.linalg.norm(q,axis=1,keepdims=True)
            _,raw=cagra.search(params,idx,q,128);cand=cp.asarray(raw,dtype=cp.int64);assert bool(cp.all((cand>=0)&(cand<len(x))))
            cand.sort(axis=1);sims=cp.einsum('bkd,bd->bk',x[cand],q);bad=cp.zeros(cand.shape,dtype=cp.bool_);bad[:,1:]=cand[:,1:]==cand[:,:-1]
            bad|=trainids[cand]==cp.asarray(calids[a:a+len(q)],dtype=cp.int64)[:,None];sims[bad]=-cp.inf
            order=cp.argsort(-sims,axis=1,kind='stable')[:,:15];selected=cp.take_along_axis(sims,order,axis=1);assert bool(cp.isfinite(selected).all())
            nearest[a:a+len(q)]=cp.asnumpy(cp.take_along_axis(cand,order,axis=1));cosine[a:a+len(q)]=cp.asnumpy(selected);candidates[a:a+len(q)]=cp.asnumpy(cand)
        return dict(nearest=nearest,cosine=cosine,candidates=candidates)

    find(index);find(index);runs={f'original_{i}':find(index) for i in range(5)}
    fd=os.memfd_create('universality-native-diagnostic',flags=0);path=Path(f'/proc/self/fd/{fd}')
    try:
        t=time.monotonic();cagra.save(str(path),index,include_dataset=True);serialize_seconds=time.monotonic()-t
        size=os.fstat(fd).st_size;assert 0<size<=4*GIB;original_sha=sha(path)
        t=time.monotonic();restored=cagra.load(str(path));reload_seconds=time.monotonic()-t
        for i in range(5):runs[f'restored_{i}']=find(restored)
        runs['original_after_reload']=find(index)
        # Reuse the same anonymous file after the restored index is fully loaded.
        os.ftruncate(fd,0);cagra.save(str(path),restored,include_dataset=True)
        restored_size=os.fstat(fd).st_size;assert 0<restored_size<=4*GIB;restored_sha=sha(path)
    finally:os.close(fd)
    base=runs['original_0'];comparisons={name:comparison(base,value) for name,value in runs.items()}
    restored_comparisons={name:comparison(runs['restored_0'],value) for name,value in runs.items() if name.startswith('restored_')}
    cq=cp.asarray(cal);cq/=cp.linalg.norm(cq,axis=1,keepdims=True)
    audits={};audited={}
    for name,v in runs.items():
        key=hashlib.sha256(v['nearest'].tobytes()).hexdigest()
        if key not in audited:audited[key]=_audit_exact(cp,x,cq,v['nearest'],np.arange(256,dtype=np.int32),15)
        audits[name]=dict(selected_indices_sha256=key,audit=audited[key])
    changed=np.zeros(256,bool)
    for v in runs.values():changed|=np.any(v['nearest']!=base['nearest'],axis=1)|np.any(v['cosine']!=base['cosine'],axis=1)
    witnesses=[];hostq=cp.asnumpy(cq).astype(np.float64)
    for row in np.flatnonzero(changed):
        union=np.unique(np.concatenate([v['candidates'][row] for v in runs.values()])).astype(np.int64)
        values=cp.asnumpy(x[cp.asarray(union)]).astype(np.float64)
        sims=values@hostq[row];sims/=np.linalg.norm(values,axis=1)*np.linalg.norm(hostq[row])
        sims[np.asarray(role.ids[union])==calids[row]]=-np.inf
        order=np.argsort(-sims,kind='stable');best=union[order[:15]]
        record=dict(calibration_position=int(row),stable_id=int(calids[row]),candidate_union_size=len(union),fp64_union_top15=best.tolist(),fp64_union_boundary_gap=float(sims[order[14]]-sims[order[15]]),runs={})
        for name,v in runs.items():
            selected=v['nearest'][row];selected_sims=sims[np.searchsorted(union,selected)]
            record['runs'][name]=dict(missing_union_top15_candidates=int(np.count_nonzero(~np.isin(best,v['candidates'][row]))),selected_top15_set_disagreement=int(np.count_nonzero(~np.isin(best,selected))),max_abs_reported_fp32_minus_fp64_cosine=float(np.max(np.abs(v['cosine'][row]-selected_sims))))
        witnesses.append(record)
    ap=ROOT/'reports/native-reload-diagnostic-openalex-v1.npz'
    np.savez_compressed(ap,query_ids=calids,**{name+'__'+key:arr for name,v in runs.items() for key,arr in v.items()})
    immutable(ROOT/'reports/native-reload-diagnostic-openalex-v1.json',dict(status='complete',registration=bind(REG),fit=bind(fp),evaluation=bind(ep),canonical_support=canonical,arrays=bind(ap),
        serialization=dict(original_sha256=original_sha,restored_sha256=restored_sha,original_bytes=size,restored_bytes=restored_size,bit_exact_bytes=original_sha==restored_sha and size==restored_size,serialize_seconds=serialize_seconds,reload_seconds=reload_seconds,storage='Anonymous RAM, closed after hashing; not disk or cold-service timing.'),
        comparisons_to_first_original=comparisons,comparisons_within_restored=restored_comparisons,exact_audits=audits,changed_output_queries=int(changed.sum()),fp64_changed_query_witnesses=witnesses,
        source_index_build_seconds=build_seconds,validity='Original input identities and recorded finite outputs checked; numerical gate outcomes retained rather than overridden.',mechanism='Separates repeated-search variation, stored-state equality and selected-candidate reranking for one rebuilt index.',utility='No search completion or insertion authorized by this diagnostic.',promotion='Not assessed.',elapsed_seconds=time.monotonic()-start,completed_utc=now()))
    source.close()


if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
