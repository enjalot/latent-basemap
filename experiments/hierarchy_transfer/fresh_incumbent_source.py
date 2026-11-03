"""Qualified ANN rebuild, with a distinct recorded-input placement replay."""
import argparse
from dataclasses import asdict
import os
from pathlib import Path
import time
import numpy as np
from threadpoolctl import threadpool_limits
from common import H, C, guard, read, write, sha, now
from gpu import Lease
from incumbent_helpers import legacy
from incumbent_source import global_search, bounded_local_audit, qualify_bounded_audit
from fresh_incumbent_math import Strong

def receipt(folder, **extra):
    result = {'status': 'complete', 'utc': now(), 'files': {p.name: sha(p) for p in folder.glob('*.npy')}, **extra}
    write(folder/'complete.json', result); return result

def run(intent_name):
    tick = time.monotonic(); out = Path(os.environ['TRANSFER_OUT']); s = Strong(intent_name)
    native, nr = s.upstream('native'); queries, rows = s.queries(out)
    helper = legacy('openalex_confirmation_search'); production = out/'production'; production.mkdir()
    helper.OUT = production; helper.check = guard
    qualification = qualify_bounded_audit(helper)
    helper.local_audit = lambda f, q, n, c: bounded_local_audit(f, q, n, c, helper)
    roles = H/'incumbent-roles-v2/openalex'
    ref = s.old_array(roles, 'reference-vectors.f32.npy')
    oldq = s.old_array(roles, 'query-vectors.f32.npy')
    calibration = np.concatenate([ref[np.linspace(0, s.nref-1, 448).astype(int)], oldq[np.linspace(0, 2047, 64).astype(int)]])
    assert calibration.shape == (512, 768)
    vectors = np.load(C/'support4m-graph-v1/graph/anchor-vectors.f32.npy', mmap_mode='r')
    native_points = s.old_array(native, 'native-2d.f32.npy', True)
    centers = np.load(C/'hierarchical-preflight-v1/centers-2d.f64.npy')
    route = np.linalg.norm(native_points.astype(np.float64)[:, None]-centers, axis=2).argmin(1).astype(np.int16)
    for i, point in enumerate(native_points):
        distance = [(float(point[0])-float(x))**2+(float(point[1])-float(y))**2 for x, y in centers]
        assert route[i] == min(range(128), key=lambda j: (distance[j], j))
    if s.mode == 'development_canary':
        np.testing.assert_array_equal(route, s.old_array(H/'incumbent-source-v2', 'geometry-route.i16.npy', True)[s.nref+s.positions])
    np.save(out/'geometry-route.i16.npy', route)
    records = []
    with Lease('hierarchy-transfer-fresh-retained-search') as lease:
        import cupy as cp
        import rmm
        from rmm.allocators.cupy import rmm_cupy_allocator
        from cuvs.neighbors import cagra
        stats = rmm.mr.StatisticsResourceAdaptor(rmm.mr.CudaMemoryResource())
        limit = rmm.mr.LimitingResourceAdaptor(stats, 28000000000)
        rmm.mr.set_current_device_resource(limit); cp.cuda.set_allocator(rmm_cupy_allocator)
        gr = global_search(vectors, queries, calibration, lease, cp, cagra, helper, production)
        for window in range(128):
            records.append(helper.local_search(window, vectors, queries, route, lease, cp, cagra))
            write(out/'progress.json', {'status': 'query_only_retained_source', 'utc': now(), 'windows': window+1, 'total': 128})
        allocations = asdict(stats.allocation_counts); assert allocations['peak_bytes'] <= 28000000000
    # Rebuilt approximate indexes need source-accuracy qualification, not an
    # unsupported promise of identical candidates. Old coordinate replay uses
    # the recorded old neighbors; fresh production always uses rebuilt search.
    target = out/'global'; target.mkdir(); agreement = []
    for f in ['nearest.u32.npy', 'cosine.f32.npy']:
        production_values = np.load(production/'global'/f)
        values = s.old_array(H/'incumbent-source-v2/global', f)[s.nref+s.positions] if s.mode == 'development_canary' else production_values
        np.save(target/f, values)
        if s.mode == 'development_canary':
            agreement.append({'file': 'global/'+f, 'element_exact_fraction': float(np.mean(values == production_values))})
    receipt(target, gate_passed=True, input_kind='recorded_development_replay' if s.mode == 'development_canary' else 'qualified_rebuilt_ANN',
        production_receipt_sha256=sha(production/'global/complete.json'))
    for window, record in enumerate(records):
        key = f'2d-w{window:03d}'; target = out/key; target.mkdir(); prod = production/key
        assigned = np.flatnonzero(route == window).astype(np.uint32)
        nn, cos = np.load(prod/'nearest-local.i32.npy'), np.load(prod/'cosine.f64.npy')
        if s.mode == 'development_canary':
            old = H/'incumbent-source-v2'/key
            previous_rows = s.old_array(old, 'query-rows.u32.npy')
            chosen = np.searchsorted(previous_rows, s.nref+s.positions[assigned])
            np.testing.assert_array_equal(previous_rows[chosen], s.nref+s.positions[assigned])
            oldnn, oldcos = s.old_array(old, 'nearest-local.i32.npy')[chosen], s.old_array(old, 'cosine.f64.npy')[chosen]
            if len(assigned):
                agreement.append({'window': window, 'NN_element_exact_fraction': float(np.mean(oldnn == nn)),
                    'cosine_element_exact_fraction': float(np.mean(oldcos == cos)), 'maximum_cosine_difference': float(np.max(abs(oldcos-cos)))})
            nn, cos = oldnn, oldcos
        for f, values in [('query-rows.u32.npy', assigned), ('nearest-local.i32.npy', nn), ('cosine.f64.npy', cos)]: np.save(target/f, values)
        receipt(target, gate_passed=True, graph_receipt_sha256=record['graph_receipt_sha256'],
            production_receipt_sha256=sha(prod/'complete.json'), queries=len(assigned))
    assert sum(r['queries'] for r in records) == len(queries)
    s.finish(out, seconds=time.monotonic()-tick, queries=len(queries), source_rebuild_qualified=True,
        global_qualification=gr, regions=records, bounded_oracle_qualification=qualification, RMM_allocations=allocations,
        native_summary_sha256=sha(native/'summary.json'), recorded_vs_rebuilt_source_agreement=agreement,
        source_search_policy='qualified_rebuilt_ANN;placement_replay_uses_recorded_old_neighbors',
        scope='Canary separates numerical placement replay from approximate-search reproducibility. Fresh queries always use the qualified rebuilt search. Source accuracy is checked before map scoring.')

if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('--intent-name', required=True)
    with threadpool_limits(limits=2): run(p.parse_args().intent_name)
