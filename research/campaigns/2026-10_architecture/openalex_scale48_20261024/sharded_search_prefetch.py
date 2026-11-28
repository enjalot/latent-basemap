"""Original qualified sharded search with bitwise raw-source prefetch."""
from .common import *
from .sharded_search import search_shard, exact_audit, legacy
from .source_read_cache import SourceReadCache
import numpy as np
import gc
import time
import sys


def run(spec_path):
    from basemap.run_controller import require_active_lease
    lease=require_active_lease();started=time.monotonic()
    sp=Path(spec_path);spec=read(sp)
    assert spec['query_roles']==['dev_queries','ref_heldout','projection']
    qual=ROOT/'reports/sharded-search-qualification-v1.json';qr=read(qual)
    assert qr['status']=='passed' and qr['core']==bind(Path(__file__).with_name('sharded_search.py'))
    cache_qual=ROOT/'reports/dino-source-read-cache-qualification-v1.json';cq=read(cache_qual)
    assert cq['status']=='passed' and cq['core']==bind(Path(__file__).with_name('source_read_cache.py'))
    assert cq['original_runner']==bind(REPO/'experiments/benchmark_20261019/projection_search.py')
    assert cq['source_store']==bind(REPO/'experiments/benchmark_20261019/source_store.py')
    contract=legacy.audit_manifest(spec)
    import cupy as cp
    from experiments.benchmark_20261019.source_store import open_verified_store
    cp.get_default_memory_pool().set_limit(size=28*1024**3)
    store=open_verified_store(spec['inputs']['source_vector_store_manifest'])
    train={'name':'train',**spec['roles']['train']};reference_identity=legacy._array_role_identity(train)
    ref,ref_rows=legacy._role_matrix(spec,train,store);assert ref_rows is None
    n=len(ref);assert n==4000000
    refs=np.load(train['ids'],mmap_mode='r');out=Path(spec['output_dir']);assert not out.exists();out.mkdir(parents=True)
    query_inputs={};identities={};outputs={};audit_inputs={};caches={}
    for role in spec['query_roles']:
        rs={'name':role,**spec['roles'][role]};identities[role]=legacy._array_role_identity(rs)
        qs,rows=legacy._role_matrix(spec,rs,store);nq=int(rs['rows'])
        assert np.intersect1d(refs,np.load(rs['ids'],mmap_mode='r'),assume_unique=True).size==0
        order=np.argsort(rows,kind='stable').astype(np.int64)
        cache=SourceReadCache(qs,rows,order);caches[role]=cache
        reader=lambda a,b,o,cache=cache:cache.read(a,b)
        query_inputs[role]=(nq,order,reader)
        outputs[role]=(np.full((nq,15),2**31-1,np.int32),np.full((nq,15),-np.inf,np.float32))
        sample=np.sort(np.random.default_rng(int(spec.get('audit_seed',20261019))).choice(nq,min(128,nq),replace=False)).astype(np.int32)
        audit_q=np.stack([legacy._read_block(qs,rows,int(i),int(i)+1)[0] for i in sample])
        audit_inputs[role]=(sample,audit_q)
    stages=[]
    ref_reader=lambda a,b:legacy._read_block(ref,None,a,b)
    for a in range(0,n,2000000):
        b=min(a+2000000,n);data=cp.empty((b-a,ref.shape[1]),cp.float32)
        upload=time.monotonic()
        for c in range(a,b,16384):
            d=min(c+16384,b);data[c-a:d-a]=cp.asarray(ref_reader(c,d));require_active_lease()
        cp.cuda.Stream.null.synchronize();upload=time.monotonic()-upload
        stage=search_shard(cp,data,query_inputs,outputs,offset=a,config=spec,check=require_active_lease)
        stage['reference_upload_seconds']=upload;stages.append(stage)
        del data;gc.collect();cp.get_default_memory_pool().free_all_blocks()
        write(out/f'shard-{a}.json',dict(status='complete',**stage,completed_utc=now()))
    query_results={}
    for role,(nq,order,_) in query_inputs.items():
        nearest,cosine=outputs[role];sample,q=audit_inputs[role]
        assert nearest.min()>=0 and nearest.max()<n and np.isfinite(cosine).all()
        assert not np.any(np.diff(np.sort(nearest,axis=1),axis=1)==0)
        assert not np.any(np.diff(cosine,axis=1)>2e-6)
        audit=exact_audit(cp,ref_reader,n,q,nearest[sample],check=require_active_lease)
        mean=float(spec.get('gate_mean_recall',.95));p10=float(spec.get('gate_p10_recall',.9))
        audit['gate']=dict(mean_minimum=mean,p10_minimum=p10,passed=audit['mean_recall_at_15']>=mean and audit['p10_recall_at_15']>=p10)
        artifacts={}
        for key,value in [('nearest_indices',nearest),('cosine_similarities',cosine),('audit_query_rows',sample),('read_order',order)]:
            path=out/f'{role}.{key}.npy';np.save(path,value);artifacts[key]={**bind(path),'bytes':path.stat().st_size}
        query_results[role]=dict(query_identity=identities[role],query_rows=nq,exact_sample_audit=audit,
            artifacts=artifacts,source_read_cache=caches[role].receipt())
    path=out/'reference_read_order.npy';np.save(path,np.arange(n,dtype=np.int64))
    store.close();passed=all(v['exact_sample_audit']['gate']['passed'] for v in query_results.values())
    result=dict(status='complete' if passed else 'quality_gate_failed',dataset=spec['dataset'],
        reference_identity=reference_identity,query_results=query_results,reference_rows=n,dimensions=ref.shape[1],
        query_rows={k:v['query_rows'] for k,v in query_results.items()},role_names=list(query_results),
        role_manifest_id=spec['role_manifest_id'],role_manifest_sha256=spec['role_manifest_sha256'],role_manifest=contract,
        specification=bind(sp),qualification=bind(qual),shards=stages,source=bind(Path(__file__)),
        source_read_cache_qualification=bind(cache_qual),source_read_cache_core=cq['core'],
        search_config=dict(shard_rows=2000000,candidates_per_shard=int(spec.get('candidate_count',128)),
            arithmetic='FP32 normalization and cosine candidate reranking',merge='Exact top15 merge; original reference row stable ties'),
        source_ordering=dict(method='Reference role order; queries read in physical source order and scattered to role order',
            reference_role_row_permutation=bind(path)),artifacts=dict(reference_read_order={**bind(path),'bytes':path.stat().st_size}),
        exact_sample_audit={k:v['exact_sample_audit'] for k,v in query_results.items()},test_gate=None,
        elapsed_seconds=time.monotonic()-started,gpu_lease_controller_id=lease['controller_id'],completed_utc=now())
    write(out/'search_receipt.json',result);assert passed,result['exact_sample_audit']


if __name__=='__main__':run(sys.argv[1])
