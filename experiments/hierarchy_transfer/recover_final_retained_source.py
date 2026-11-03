"""Recorded source-precision amendment: exact local neighbors, unchanged gates."""
import gc
import mmap
import os
from pathlib import Path
import sys
import time

FROZEN = Path('/data/latent-basemap/sandbox/hierarchy-transfer-20261018/code-v116')
sys.path.insert(0, str(FROZEN))
import numpy as np
from threadpoolctl import threadpool_limits
from common import H, C, guard, read, write, sha, now, array_sha
from fresh_final_assessment import opening_check
from fresh_incumbent_math import Strong
from incumbent_helpers import legacy
from incumbent_source import bounded_local_audit

AMENDMENT = 'final-fresh-execution-amendment-v1.json'


def exact_neighbors(features, queries):
    x = np.asarray(features, np.float64); x /= np.linalg.norm(x, axis=1, keepdims=True)
    nearest = np.empty((len(queries), 30), np.int32)
    cosine = np.empty((len(queries), 30), np.float64)
    for begin in range(0, len(queries), 64):
        guard(); q = np.asarray(queries[begin:begin+64], np.float64)
        q /= np.linalg.norm(q, axis=1, keepdims=True)
        scores = q@x.T
        for i, row in enumerate(scores):
            cutoff = np.partition(row, len(row)-30)[len(row)-30]
            candidates = np.flatnonzero(row >= cutoff)
            chosen = candidates[np.lexsort((candidates, -row[candidates]))[:30]]
            nearest[begin+i], cosine[begin+i] = chosen, row[chosen]
    return nearest, cosine


def qualify():
    rng = np.random.default_rng(202610196500)
    features = rng.normal(size=(137, 11)).astype(np.float32)
    features[20:60] = features[0]
    queries = np.concatenate([features[:1], rng.normal(size=(72,11)).astype(np.float32)])
    nearest, cosine = exact_neighbors(features, queries)
    x = features.astype(np.float64); x /= np.linalg.norm(x, axis=1, keepdims=True)
    q = queries.astype(np.float64); q /= np.linalg.norm(q, axis=1, keepdims=True)
    scores = q@x.T; oracle = np.argsort(-scores, axis=1, kind='stable')[:, :30]
    np.testing.assert_array_equal(nearest, oracle)
    np.testing.assert_allclose(cosine, np.take_along_axis(scores, oracle, axis=1), atol=1e-14, rtol=0)
    return dict(status='passed', queries=73, anchors=137, exact_sorted_ID_cells=2190,
                cutoff_duplicate_ties_included=True, query_block_boundary_exercised=True)


def receipt(folder, **fields):
    value = dict(status='complete', utc=now(), files={p.name: sha(p) for p in folder.glob('*.npy')}, **fields)
    write(folder/'complete.json', value); return value


def run():
    tick = time.monotonic(); out = Path(os.environ['TRANSFER_OUT']); amendment = read(H/AMENDMENT)
    assert amendment['status'] == 'frozen_source_recovery_before_retained_map_outcomes'
    for field in ['original_design','original_assessment','original_registration','failure_terminal','failure_log','source_only_diagnosis']:
        descriptor = amendment[field]; assert sha(descriptor['path']) == descriptor['sha256']
    assert read(amendment['source_only_diagnosis']['path'])['exact_search_passes_original_gate']
    w, assessment, check = opening_check('final-fresh-main-intent-v1.json')
    check.update(execution_amendment=dict(path=str(H/AMENDMENT), sha256=sha(H/AMENDMENT)),
                 amended_source_engine=dict(path=str(Path(__file__)), sha256=sha(__file__)),
                 engine_intent_sha256=sha(H/'final-fresh-retained-intent-v1.json'))
    write(out/'final-assessment-design-check.json', check)
    write(out/'execution-amendment.json', amendment); write(out/'source-kernel-qualification.json', qualify())
    s = Strong('final-fresh-retained-intent-v1.json'); queries, rows = s.queries(out)
    native, native_record = s.upstream('native')
    failed = H/'final-fresh-retained-source-v1'
    route = np.load(failed/'geometry-route.i16.npy'); s.w.bind(failed/'geometry-route.i16.npy')
    points = s.old_array(native, 'native-2d.f32.npy', True)
    centers = np.load(C/'hierarchical-preflight-v1/centers-2d.f64.npy')
    expected = np.linalg.norm(points.astype(np.float64)[:,None]-centers,axis=2).argmin(1).astype(np.int16)
    np.testing.assert_array_equal(route, expected)
    np.save(out/'geometry-route.i16.npy', route)
    global_root = failed/'production/global'; s.w.bind(global_root/'complete.json')
    global_record = read(global_root/'complete.json'); assert global_record['gate_passed']
    assert global_record['rows'] == len(queries) == 2048
    target = out/'global'; target.mkdir()
    for filename, digest in global_record['files'].items():
        s.w.bind(global_root/filename, digest); os.link(global_root/filename, target/filename)
    receipt(target, gate_passed=True, input_kind='qualified_original_global_ANN_reused',
            production_receipt_sha256=sha(global_root/'complete.json'))
    helper = legacy('openalex_confirmation_search')
    vectors = np.load(C/'support4m-graph-v1/graph/anchor-vectors.f32.npy', mmap_mode='r')
    records = []
    for window in range(128):
        guard(); start = time.monotonic(); key = f'2d-w{window:03d}'
        graph = helper.GRAPHS/key; s.w.bind(graph/'complete.json'); graph_record = read(graph/'complete.json')
        assert graph_record['graph_gate_passed']
        for filename, digest in graph_record['files'].items(): s.w.bind(graph/filename, digest)
        anchors = np.load(graph/'anchor_indices.u32.npy')
        features = np.asarray(vectors[anchors], np.float32)
        assert array_sha(features) == graph_record['source_vector_sha256']
        vectors._mmap.madvise(mmap.MADV_DONTNEED)
        positions = np.flatnonzero(route == window).astype(np.uint32)
        nearest, cosine = exact_neighbors(features, queries[positions])
        if len(positions):
            recall, quality = bounded_local_audit(features, queries[positions], nearest, cosine, helper)
            assert quality['gate_passed'], 'Original all-query source gate still required after exact search'
        else:
            recall = np.empty((0,2)); quality = dict(gate_passed=True, empty_window=True)
        folder = out/key; folder.mkdir()
        for filename, values in [('query-rows.u32.npy', positions), ('nearest-local.i32.npy', nearest),
                                 ('cosine.f64.npy', cosine), ('audit-recall.f64.npy', recall)]:
            np.save(folder/filename, values)
        record = receipt(folder, queries=len(positions), window=window, gate_passed=True,
            graph_receipt_sha256=sha(graph/'complete.json'), exact_source_quality=quality,
            source_algorithm='Exhaustive FP64 cosine; score descending and ID ascending ties',
            seconds=time.monotonic()-start, source_vector_sha256=array_sha(features))
        records.append(record)
        write(out/'progress.json', dict(status='exact_local_source_recovery', utc=now(), windows=window+1, total=128))
        del features, nearest, cosine; gc.collect()
    assert sum(r['queries'] for r in records) == len(queries)
    s.w.bind(H/AMENDMENT); s.w.bind(Path(__file__))
    for p, digest in w.bindings.items(): s.w.bind(p, digest)
    s.finish(out, seconds=time.monotonic()-tick, queries=len(queries), source_rebuild_qualified=True,
        global_qualification=global_record, regions=records, exact_local_source=True,
        native_summary_sha256=sha(native/'summary.json'),
        execution_amendment=dict(path=str(H/AMENDMENT), sha256=sha(H/AMENDMENT)),
        final_assessment_check_sha256=sha(out/'final-assessment-design-check.json'),
        source_kernel_qualification_sha256=sha(out/'source-kernel-qualification.json'),
        amended_source_engine=dict(path=str(Path(__file__)), sha256=sha(__file__)),
        source_search_policy='qualified_original_global_ANN_with_exhaustive_FP64_local_search',
        original_frozen_source_search_policy=s.block['source_search_policy'],
        recorded_vs_rebuilt_source_agreement=[], fresh_map_quality_read=False,
        scope='Post-opening source-precision amendment before retained map outcomes. All original local source gates unchanged, all128regions use exact search. Global qualified candidates and every query are retained. Original failed search and extra costs remain separate provenance.')


if __name__ == '__main__':
    with threadpool_limits(limits=2): run()
