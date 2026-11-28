"""Reuse eight qualified3D graphs and build the remaining120 without feature caches."""
from dataclasses import asdict
import time
import numpy as np
from threadpoolctl import threadpool_limits
from hierarchy_gpu import Lease
from openalex_full3d_common import *
import openalex_4m_window_graphs as base

OUT = GRAPHS
base.OUT = OUT


def run():
    queued = time.monotonic()
    # Fixed resource schedule; pilot quality cannot cancel or select this family.
    for name in ['openalex-3d-transfer-scores-v1', 'monet-scale-score1m-audit-v1', 'monet-scale-fits1m-v1']:
        write(OUT/'progress.json', {'status': 'waiting_for_reserved_CPU_capacity', 'utc': now(), 'dependency': name})
        wait(H/name, success=False)
    start = time.monotonic(); begin(OUT, 'graphs')
    records = []
    for w in PILOT_WINDOWS:
        key = f'3d-w{w:03d}'; rec = reuse(H/'openalex-4m-window-graphs-pilot-v1'/key, OUT/key)
        assert (rec['dimension'], rec['window'], rec['rows'], rec['graph_gate_passed']) == (3, w, 94118, True)
        records.append(rec)
    roles = np.load(C/'support4m-graph-v1/anchor_store_rows.u32.npy')
    assert roles.shape == (4000000,) and roles.min() >= 260000 and len(np.unique(roles)) == len(roles)
    vectors = np.load(C/'support4m-graph-v1/graph/anchor-vectors.f32.npy', mmap_mode='r')
    native = np.load(C/'support4m-projection-v1/native-3d.f32.npy')
    centers = np.load(C/'hierarchical-preflight-v1/centers-3d.f64.npy')
    with Lease('hierarchy-openalex-full3d-graphs') as lease:
        import cupy as cp
        import rmm
        from rmm.allocators.cupy import rmm_cupy_allocator
        from cuvs.neighbors import cagra
        stats = rmm.mr.StatisticsResourceAdaptor(rmm.mr.CudaMemoryResource())
        rmm.mr.set_current_device_resource(rmm.mr.LimitingResourceAdaptor(stats, 8000000000))
        cp.cuda.set_allocator(rmm_cupy_allocator); gpu_start = time.monotonic()
        for w in range(128):
            if w in PILOT_WINDOWS: continue
            rec = base.build(3, w, vectors, native, centers, lease, cp, cagra)
            assert rec['graph_gate_passed'], 'full3D training graph qualification failed'
            records.append(rec)
            write(OUT/'progress.json', {'status': 'qualifying_full3D_training_graphs', 'utc': now(), 'completed_windows': len(records), 'total_windows': 128})
        counts = asdict(stats.allocation_counts); assert counts['peak_bytes'] <= 8000000000
        gpu_seconds = time.monotonic()-gpu_start
    write(OUT/'summary.json', {'status': 'complete', 'utc': now(), 'seconds': time.monotonic()-queued,
          'active_seconds': time.monotonic()-start, 'regions': sorted(records, key=lambda r: r['window']),
          'all_graphs_qualified': True, 'pilot_graphs_reused': 8, 'new_graphs': 120,
          'RMM_allocations': counts, 'GPU_stage_seconds_including_CPU_audits': gpu_seconds,
          'sampled_whole_device_peak_bytes': lease.peak, 'no_embedding_cache_written': True,
          'protocol_sha256': PROTOCOL_SHA, 'candidate_query_quality_computed': False, 'final_test_queries_used': False})


if __name__ == '__main__':
    with threadpool_limits(limits=2): run()
