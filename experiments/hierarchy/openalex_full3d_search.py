"""Qualified local query neighbors for all128 geometry-routed3D windows."""
from dataclasses import asdict
import mmap
import os
import time
import numpy as np
from threadpoolctl import threadpool_limits
from hierarchy_gpu import Lease
from monet_roles import header
from openalex_full3d_common import *
from openalex_local_search import norm, array_sha
import openalex_3d_transfer_search as base

OUT = SEARCH
PILOT = H/'openalex-3d-transfer-search-v1'
base.OUT = OUT
base.GRAPHS = GRAPHS


def run():
    queued = time.monotonic(); wait(GRAPHS); wait(PILOT); begin(OUT, 'search'); start = time.monotonic()
    assert read(GRAPHS/'summary.json')['all_graphs_qualified']
    pr = read(PILOT/'summary.json'); assert pr['all_searches_qualified']
    for name, digest in pr['files'].items(): checked(PILOT/name, digest)
    for name in ['evaluation-store-rows.u32.npy', 'geometry-route.i16.npy', 'route-witness-map-rows.u32.npy']: os.link(PILOT/name, OUT/name)
    ids = np.load(OUT/'evaluation-store-rows.u32.npy'); route = np.load(OUT/'geometry-route.i16.npy')
    refs = np.load(C/'density-2m-v1/reference_store_rows.u32.npy'); queries = np.load(C/'density-2m-v1/query_store_rows.u32.npy')
    np.testing.assert_array_equal(ids, np.r_[refs, queries]); assert route.shape == (2005000,) and set(np.unique(route)) == set(range(128))
    assert not np.intersect1d(ids, np.load(C/'support4m-graph-v1/anchor_store_rows.u32.npy')).size
    sourcepath = ROOT/'candidate-pool/embeddings.f16.npy'; vectorpath = C/'support4m-graph-v1/graph/anchor-vectors.f32.npy'
    before = [header(p) for p in [sourcepath, vectorpath]]
    source = np.load(sourcepath, mmap_mode='r'); vectors = np.load(vectorpath, mmap_mode='r'); records = []
    for w in PILOT_WINDOWS:
        key = f'3d-w{w:03d}'; rec = reuse(PILOT/key, OUT/key); assert rec['local_source_search_gate_passed']
        checked(GRAPHS/key/'complete.json', rec['graph_receipt_sha256'])
        rows = np.load(OUT/key/'map-rows.u32.npy'); np.testing.assert_array_equal(rows, np.flatnonzero(route == w))
        anchor = np.load(GRAPHS/key/'anchor_indices.u32.npy')
        assert array_sha(vectors[anchor]) == rec['source_vector_sha256']
        assert array_sha(norm(source[ids[rows]])) == rec['query_vector_sha256']
        vectors._mmap.madvise(mmap.MADV_DONTNEED); source._mmap.madvise(mmap.MADV_DONTNEED); records.append(rec)
    with Lease('hierarchy-openalex-full3d-search') as lease:
        import cupy as cp
        import rmm
        from rmm.allocators.cupy import rmm_cupy_allocator
        from cuvs.neighbors import cagra
        stats = rmm.mr.StatisticsResourceAdaptor(rmm.mr.CudaMemoryResource())
        rmm.mr.set_current_device_resource(rmm.mr.LimitingResourceAdaptor(stats, 28000000000))
        cp.cuda.set_allocator(rmm_cupy_allocator)
        for w in range(128):
            if w in PILOT_WINDOWS: continue
            records.append(base.search(w, source, vectors, ids, route, lease, cp, cagra))
            write(OUT/'progress.json', {'status': 'qualifying_full3D_query_neighbors', 'utc': now(), 'completed_windows': len(records), 'total_windows': 128})
        allocation = asdict(stats.allocation_counts)
    assert before == [header(p) for p in [sourcepath, vectorpath]]
    assert sum(r['queries'] for r in records) == len(ids)
    write(OUT/'summary.json', {'status': 'complete', 'utc': now(), 'seconds': time.monotonic()-queued,
          'active_seconds': time.monotonic()-start, 'windows': list(range(128)), 'map_rows': len(ids),
          'regions': sorted(records, key=lambda r: r['window']), 'all_searches_qualified': True, 'pilot_searches_reused': 8,
          'files': {p.name: sha(p) for p in OUT.glob('*.npy')}, 'RMM_allocations': allocation,
          'sampled_whole_device_peak_bytes': lease.peak, 'source_headers_unchanged': True,
          'pilot_summary_sha256': sha(PILOT/'summary.json'), 'graph_summary_sha256': sha(GRAPHS/'summary.json'),
          'protocol_sha256': PROTOCOL_SHA, 'candidate_quality_computed': False, 'new_confirmation_used': False, 'final_test_queries_used': False})


if __name__ == '__main__':
    with threadpool_limits(limits=2): run()
