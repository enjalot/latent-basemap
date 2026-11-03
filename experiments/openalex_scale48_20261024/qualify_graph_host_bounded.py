from .common import *
import numpy as np
import sys


def run():
    from basemap.run_controller import require_active_lease
    require_active_lease()
    import cupy as cp
    from .graph_host_bounded import build
    from experiments.benchmark_20261019.graph import build as old_build
    rng=np.random.default_rng(42);x=rng.normal(size=(2048,1536)).astype(np.float16)
    full=cp.asarray(x,dtype=cp.float32);full/=cp.linalg.norm(full,axis=1,keepdims=True)
    expected=cp.asnumpy(full);del full
    for a in range(0,len(x),127):
        block=cp.asarray(x[a:a+127],dtype=cp.float32);block/=cp.linalg.norm(block,axis=1,keepdims=True)
        np.testing.assert_array_equal(cp.asnumpy(block),expected[a:a+127])
    del block;cp.get_default_memory_pool().free_all_blocks()
    dest=ROOT/'data/graph-host-bounded-qualification';dest.mkdir()
    np.save(dest/'vectors.npy',x)
    records=[]
    for name,fn in [('legacy',old_build),('host',build)]:
        sp=dest/(name+'.json')
        immutable(sp,dict(dataset='graph-host-bounded-qualification',inputs=dict(train_vectors=str(dest/'vectors.npy')),
            output_dir=str(dest/name),k=15,candidate_degree=64,intermediate_graph_degree=96,max_iterations=20,termination_threshold=.001,
            gpu_memory_cap_bytes=4*1024**3,audit_queries=16,audit_seed=20261019,
            gate_mean_recall=.95,gate_p10_recall=.9,exact_tile_rows=512))
        r=fn(str(sp));assert r['status']=='complete',r
        records.append(dict(name=name,receipt=bind(dest/name/'graph_receipt.json'),audit=r['exact_sample_audit']))
        cp.get_default_memory_pool().free_all_blocks()
    write(ROOT/'reports/graph-host-bounded-qualification-v1.json',dict(status='passed',normalization_chunking_bitwise=True,
        records=records,core=bind(Path(__file__).with_name('graph_host_bounded.py')),source=bind(Path(__file__)),
        interpretation='Same FP32 input normalization,64 final candidates and exact reranking; intermediate graph width96 instead of128. This is an explicitly amended ANN construction, independently quality-gated before shared4M benchmark use.',completed_utc=now()))


if __name__=='__main__':run()
