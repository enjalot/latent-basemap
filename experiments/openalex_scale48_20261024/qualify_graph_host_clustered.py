"""Native clustered NN-Descent canary on public DINO training rows."""
from .common import *
import numpy as np
import sys


def run():
    from basemap.run_controller import require_active_lease
    require_active_lease()
    import cupy as cp
    from .graph_host_clustered import build
    from .graph_host_bounded import build as unbatched
    gather = ROOT/'benchmarks/monet-dino-full/4m/materialized/gather_receipt.json'
    g = read(gather)
    assert g['status'] == 'complete' and sha(g['output']['path']) == g['output']['sha256']
    vectors = np.load(g['output']['path'], mmap_mode='r')
    rows = np.sort(np.random.default_rng(20261024).choice(len(vectors), 32768, replace=False))
    x = np.asarray(vectors[rows])
    dest = ROOT/'data/graph-host-clustered-qualification'
    dest.mkdir()
    np.save(dest/'vectors.npy', x)
    np.save(dest/'training_rows.npy', rows)
    # The dimensional and batching normalization contract is checked separately.
    full = cp.asarray(x, dtype=cp.float32)
    full /= cp.linalg.norm(full, axis=1, keepdims=True)
    expected = cp.asnumpy(full)
    del full
    for a in range(0, len(x), 127):
        block = cp.asarray(x[a:a+127], dtype=cp.float32)
        block /= cp.linalg.norm(block, axis=1, keepdims=True)
        np.testing.assert_array_equal(cp.asnumpy(block), expected[a:a+127])
    del block
    cp.get_default_memory_pool().free_all_blocks()
    records = []
    for name, fn, clusters in [('unbatched', unbatched, 1), ('clustered8', build, 8)]:
        sp = dest/(name+'.json')
        immutable(sp, dict(dataset='dino-training-graph-clustered-canary', inputs=dict(train_vectors=str(dest/'vectors.npy')),
            output_dir=str(dest/name), k=15, candidate_degree=64, intermediate_graph_degree=128,
            n_clusters=clusters, max_iterations=20, termination_threshold=.001,
            gpu_memory_cap_bytes=8*1024**3, audit_queries=64, audit_seed=20261019,
            gate_mean_recall=.95, gate_p10_recall=.9, exact_tile_rows=8192))
        r = fn(str(sp))
        assert r['status'] == 'complete', r.get('exact_sample_audit', r)
        records.append(dict(name=name, receipt=bind(dest/name/'graph_receipt.json'), audit=r['exact_sample_audit']))
        cp.get_default_memory_pool().free_all_blocks()
    native = Path('/data/latent-basemap/cuml-env/lib/python3.12/site-packages/cuvs/neighbors/nn_descent/nn_descent.pyx')
    header = Path('/data/latent-basemap/cuml-env/lib/python3.12/site-packages/libcuvs/include/cuvs/neighbors/nn_descent.hpp')
    write(ROOT/'reports/graph-host-clustered-qualification-v1.json', dict(status='passed',
        normalized_chunks_bitwise=True, training_only_canary=dict(gather=bind(gather), rows=bind(dest/'training_rows.npy')),
        records=records, core=bind(Path(__file__).with_name('graph_host_clustered.py')),
        installed_native_api=bind(native), installed_native_header=bind(header), source=bind(Path(__file__)),
        interpretation='Native overlapping-cluster approximate graph construction,8clusters,64candidates,128intermediate,20iterations. Both32Ktraining canaries and the final4Mgraph must pass the original exhaustive source-space quality gate. Graph output is not assumed bitwise identical.',
        completed_utc=now()))
    print('CLUSTERED DINO GRAPH QUALIFIED', records, flush=True)


if __name__ == '__main__':
    run()
