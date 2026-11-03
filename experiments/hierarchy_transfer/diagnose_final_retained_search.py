"""Exact source-only diagnosis of the failed retained local-search gate.

No map outputs are loaded. The original frozen implementation and inputs are
used to determine whether the source gate is attainable for the routed batch.
"""
import os
from pathlib import Path
import sys
import time

FROZEN = Path('/data/latent-basemap/sandbox/hierarchy-transfer-20261018/code-v116')
sys.path.insert(0, str(FROZEN))
import numpy as np
from threadpoolctl import threadpool_limits
from common import H, C, read, write, sha, now, guard, array_sha
from fresh_final_assessment import opening_check
from fresh_incumbent_math import Strong
from incumbent_helpers import legacy
from incumbent_source import bounded_local_audit


def run():
    tick = time.monotonic(); out = Path(os.environ['TRANSFER_OUT'])
    failure = H/'final-fresh-retained-source-v1'
    terminal = read(failure/'terminal.json')
    assert terminal['status'] == 'failed_or_interrupted'
    assert 'local source-search qualification failed' in (failure/'worker.log').read_text()
    w, assessment, check = opening_check('final-fresh-main-intent-v1.json')
    write(out/'final-assessment-design-check.json', check)
    s = Strong('final-fresh-retained-intent-v1.json')
    queries, _ = s.queries(out)
    w.bind(failure/'geometry-route.i16.npy'); route = np.load(failure/'geometry-route.i16.npy')
    helper = legacy('openalex_confirmation_search'); window = 79
    graph = helper.GRAPHS/f'2d-w{window:03d}'
    w.bind(graph/'complete.json'); receipt = read(graph/'complete.json')
    for filename, digest in receipt['files'].items(): w.bind(graph/filename, digest)
    ids = np.load(graph/'anchor_indices.u32.npy')
    vectors = np.load(C/'support4m-graph-v1/graph/anchor-vectors.f32.npy', mmap_mode='r')
    features = np.asarray(vectors[ids], np.float32)
    assert array_sha(features) == receipt['source_vector_sha256']
    positions = np.flatnonzero(route == window); chosen = queries[positions]
    x = features.astype(np.float64); x /= np.linalg.norm(x, axis=1, keepdims=True)
    q = chosen.astype(np.float64); q /= np.linalg.norm(q, axis=1, keepdims=True)
    scores = q@x.T
    nearest = np.argsort(-scores, axis=1, kind='stable')[:, :30]
    cosine = np.take_along_axis(scores, nearest, axis=1)
    recall, quality = bounded_local_audit(features, chosen, nearest, cosine, helper)
    records = []
    for i, row in enumerate(scores):
        for j, k in enumerate([15, 30]):
            guard(); truth, mass, cutoff = helper.boundary_truth(row, k)
            best_possible = float(np.sort(mass)[-k:].sum()/k)
            strict = int(np.sum(row > np.partition(row, -k)[-k]+helper.TOL))
            records.append(dict(query_position=int(positions[i]), k=k, support_rows=len(x),
                exact_sorted_credit=float(recall[i,j]), maximum_attainable_fractional_credit=best_possible,
                truth_ID_count=len(truth), strict_above_cutoff_count=strict,
                cutoff_tie_mass_quantiles=np.quantile(mass, [0,.5,1]).tolist()))
    write(out/'per-query-source-boundaries.json', records)
    w.bind(failure/'terminal.json'); w.bind(failure/'worker.log')
    for p, digest in s.w.bindings.items(): w.bind(p, digest)
    write(out/'bindings.json', w.bindings)
    write(out/'summary.json', dict(status='complete', utc=now(), seconds=time.monotonic()-tick,
        failed_stage=str(failure), window=window, routed_queries=len(positions), support_rows=len(x),
        exact_search_quality=quality, exact_search_passes_original_gate=quality['gate_passed'],
        maximum_attainable_credit_by_k={str(k):dict(mean=float(np.mean([r['maximum_attainable_fractional_credit'] for r in records if r['k']==k])),
            minimum=min(r['maximum_attainable_fractional_credit'] for r in records if r['k']==k)) for k in [15,30]},
        files={'per-query-source-boundaries.json':sha(out/'per-query-source-boundaries.json')},
        bindings_sha256=sha(out/'bindings.json'), verified_bindings=len(w.bindings),
        fresh_map_quality_read=False, original_thresholds_unchanged=True,
        scope='Source accuracy diagnosis only, on the first failed local region. Exact FP64 ranking uses the original fractional cutoff-tie metric. No retained map placement, scoring, resampling or threshold change.'))


if __name__ == '__main__':
    with threadpool_limits(limits=2): run()
