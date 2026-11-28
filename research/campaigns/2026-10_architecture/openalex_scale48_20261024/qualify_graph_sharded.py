"""Training-only qualification of self-excluded two-index graph construction."""
from .common import *
import numpy as np


def run():
    from basemap.run_controller import require_active_lease
    require_active_lease()
    import cupy as cp
    from .graph_sharded import normalized, rerank, audit, build
    from .sharded_search import merge_top15
    merge_qualification=ROOT/'reports/sharded-search-qualification-v1.json'
    mq=read(merge_qualification)
    assert mq['status']=='passed' and mq['core']==bind(Path(__file__).with_name('sharded_search.py'))
    # Exact one-hot groups produce permanent cosine ties and a nontrivial self exclusion.
    fixture=np.zeros((80,8),np.float32)
    fixture[np.arange(80),np.arange(80)//16]=1
    gpu=cp.asarray(fixture);dense=fixture@fixture.T
    np.fill_diagonal(dense,-np.inf)
    expected=np.argsort(-dense,axis=1,kind='stable')[:,:15].astype(np.int32)
    for shards in [[(0,37),(37,80)],[(37,80),(0,37)]]:
        ids=np.full((80,15),2**31-1,np.int32);scores=np.full((80,15),-np.inf,np.float32)
        for a,b in shards:
            # Every local candidate plus duplicates: self and duplicates must both disappear.
            candidates=np.tile(np.r_[np.arange(b-a),np.arange(7)],(80,1))
            new_ids,new_scores=rerank(cp,gpu[a:b],gpu,candidates,np.arange(80),a)
            ids,scores=merge_top15(ids,scores,new_ids,new_scores)
        np.testing.assert_array_equal(ids,expected)
        np.testing.assert_array_equal(scores,np.take_along_axis(dense,expected,axis=1))
    exact=audit(cp,fixture,expected,np.arange(80),check=require_active_lease,chunk=23)
    assert exact['mean_recall_at_15']==exact['minimum_recall_at_15']==1.
    del gpu;cp.get_default_memory_pool().free_all_blocks()
    # Reuse the identical training-only sample that rejected native clustered NN-Descent.
    previous=ROOT/'data/graph-host-clustered-qualification'
    source=previous/'vectors.npy';rows=previous/'training_rows.npy'
    original=read(previous/'unbatched/graph_receipt.json')
    assert original['status']=='complete' and original['source_vectors']['sha256']==sha(source)
    x=np.load(source,mmap_mode='r')
    assert x.shape==(32768,1536)
    full=normalized(cp,x,0,len(x));expected_normalization=cp.asnumpy(full);del full
    for a in range(0,len(x),127):
        block=normalized(cp,x,a,min(a+127,len(x)))
        np.testing.assert_array_equal(cp.asnumpy(block),expected_normalization[a:a+127])
        del block
    del expected_normalization;cp.get_default_memory_pool().free_all_blocks()
    dest=ROOT/'data/graph-sharded-qualification';dest.mkdir()
    sp=dest/'spec.json'
    immutable(sp,dict(dataset='dino-training-sharded-graph-canary',canary=True,
        inputs=dict(train_vectors=str(source)),output_dir=str(dest/'graph'),k=15,
        shard_rows=16384,query_batch_rows=128,candidate_count=128,
        audit_queries=64,audit_seed=20261019,gate_mean_recall=.95,gate_p10_recall=.9,
        exact_tile_rows=8192,gpu_memory_cap_bytes=8*1024**3))
    result=build(sp)
    assert result['status']=='complete'
    write(ROOT/'reports/graph-sharded-qualification-v1.json',dict(status='passed',
        self_exclusion_duplicate_candidates_stable_ties_and_reverse_shard_order_oracle=True,
        exact_full_support_tie_audit=exact,normalization_chunking_bitwise=True,
        training_only_sample=dict(vectors=bind(source),training_rows=bind(rows),
            original_unbatched_receipt=bind(previous/'unbatched/graph_receipt.json')),
        canary_receipt=bind(dest/'graph/graph_receipt.json'),canary_audit=result['exact_sample_audit'],
        merge_qualification=bind(merge_qualification),merge_core=bind(Path(__file__).with_name('sharded_search.py')),
        core=bind(Path(__file__).with_name('graph_sharded.py')),source=bind(Path(__file__)),completed_utc=now()))
    print('SELF-EXCLUDED SHARDED GRAPH QUALIFIED',result['exact_sample_audit']['mean_recall_at_15'],flush=True)


if __name__=='__main__':run()
