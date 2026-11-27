"""Paired training-window mechanism test. No query placement or held-out claim."""
import gc
import hashlib
import io
import multiprocessing as mp
import os
from pathlib import Path
import sys
import time
import numpy as np
from scipy.spatial import cKDTree
from threadpoolctl import threadpool_limits
from hierarchy_common import C, H, read, write, now, sha, checked, guard

VENDOR = C / 'window-umap-source-v1'
sys.path.insert(0, str(VENDOR))
sys.path.insert(0, str(C / 'local-window-preflight-code-v2'))
import umap
from local_math import parameters, similarity, alignment_fixture

OUT = H / 'openalex-window-negative-rate-pilot-v2'
WINDOWS = [0, 16, 32, 48, 64, 80, 96, 112]


def score(local, rows, query, local_knn, global_knn):
    tree = cKDTree(local)
    _, nearest = tree.query(local[query], k=2001, workers=4)
    output = np.empty((len(query), 5), np.float64)
    for j, (q, near) in enumerate(zip(query, nearest)):
        near = near[near != q]
        assert len(near) >= 2000
        local_truth = set(int(x) for x in local_knn[q] if x != q)
        assert len(local_truth) == 14
        truth = np.asarray(global_knn[rows[q], :16])
        truth = truth[truth != rows[q]][:15]
        assert len(truth) == 15 and len(set(truth.tolist())) == 15
        output[j, 0] = len(local_truth.intersection(near[:14].tolist())) / 14
        for col, budget in enumerate([15, 250, 2000], start=1):
            output[j, col] = len(set(truth.tolist()).intersection(rows[near[:budget]].tolist())) / 15
        output[j, 4] = np.isin(truth, rows).mean()
    return output


def fit_case(spec):
    d, k, rate = spec
    guard(float(os.environ['HIERARCHY_STUDY_DEADLINE']))
    folder = OUT / f'{d}d-w{k:03d}-nsr{rate}'
    folder.mkdir()
    tick = time.monotonic()
    graph = C / f'window-graph-v1/graphs/{d}d-c{k:03d}'
    receipt = read(graph / 'complete.json')
    for name, digest in receipt['files'].items():
        checked(graph / name, digest)
    rows = np.load(graph / 'anchor_indices.u32.npy')
    stored = np.load(C / f'hierarchical-preflight-v1/windows-{d}d.u32.npy', mmap_mode='r')
    np.testing.assert_array_equal(rows, stored[k])
    native_all = np.load(C / f'training-generalization-v1/native-{d}d-training.f32.npy', mmap_mode='r')
    native = np.asarray(native_all[rows], dtype=np.float64)
    centers = np.load(C / f'hierarchical-preflight-v1/centers-{d}d.f64.npy')
    vector_cache = np.load(C / 'support4m-graph-v1/graph/anchor-vectors.f32.npy', mmap_mode='r')
    features = np.asarray(vector_cache[rows], dtype=np.float32)
    knn = np.load(graph / 'knn-indices.i32.npy')
    dist = np.load(graph / 'knn-distances.f32.npy')
    centered = native - native.mean(axis=0)
    initial = (centered / abs(centered).max() * 10).astype(np.float32)
    kwargs = parameters(d, k, initial)
    kwargs['negative_sample_rate'] = rate
    model = umap.UMAP(**kwargs, precomputed_knn=(knn.copy(), dist.copy(), None))
    fit_start = time.monotonic()
    with threadpool_limits(limits=4):
        fitted = np.asarray(model.fit_transform(features), np.float32)
    fit_seconds = time.monotonic() - fit_start
    assert fitted.shape == (47059, d) and np.isfinite(fitted).all()
    np.testing.assert_array_equal(model._knn_indices, knn)
    np.testing.assert_array_equal(model._knn_dists, dist)
    control_exact = None
    if rate == 5:
        prior = np.load(C / f'window-refinement-v1/fits/{d}d/windows/c{k:03d}/local.f32.npy')
        np.testing.assert_array_equal(fitted, prior)
        control_exact = True
    radius = np.linalg.norm(native - centers[k], axis=1)
    bandwidth = float(np.median(radius))
    aligned, transform = similarity(fitted, native, np.exp(-(radius / bandwidth)**2))
    owner = np.load(C / f'window-refinement-v1/fits/{d}d/owner.i16.npy', mmap_mode='r')
    eligible = np.flatnonzero(owner[rows] == k)
    rng = np.random.default_rng(2026101800 + d * 1000 + k)
    query = np.sort(rng.choice(eligible, min(256, len(eligible)), replace=False))
    assert len(query) >= 64
    global_knn = np.load(C / 'large-tsne-2m-v1/graph/neighbors.u32.npy', mmap_mode='r')
    step = 50 if d == 2 else 200
    refined = np.load(C / f'support4m-refinement-v2/fits/{d}d/i{step:05d}/anchors.f64.npy', mmap_mode='r')
    scores = {name: score(points, rows, query, knn, global_knn) for name, points in
              [('native', native), ('refined4m', refined[rows]), ('candidate', fitted)]}
    np.save(folder / 'local.f32.npy', fitted)
    np.save(folder / 'aligned.f64.npy', aligned)
    np.save(folder / 'query_anchor_indices.u32.npy', rows[query])
    for name, values in scores.items():
        np.save(folder / f'{name}-scores.f64.npy', values)
    result = {'status': 'complete', 'utc': now(), 'dimension': d, 'window': k,
              'negative_sample_rate': rate, 'epochs': 200, 'fit_seconds': fit_seconds,
              'seconds': time.monotonic() - tick, 'training_queries': len(query),
              'graph_receipt_sha256': sha(graph / 'complete.json'),
              'rate5_matches_prior_coordinates_exactly': control_exact,
              'means': {name: values.mean(axis=0).tolist() for name, values in scores.items()},
              'metrics': ['within_window_local_graph_B14', 'within_window_global_source_B15',
                          'within_window_global_source_B250', 'within_window_global_source_B2000',
                          'source15_window_containment'],
              'alignment': transform, 'heldout_quality_claim': False,
              'final_test_queries_used': False,
              'files': {p.name: sha(p) for p in folder.glob('*.npy')}}
    write(folder / 'complete.json', result)
    return result


def run():
    started = time.monotonic()
    assert Path(umap.__file__).resolve().parent == VENDOR / 'umap'
    guard(float(os.environ['HIERARCHY_STUDY_DEADLINE']))
    vector_cache = np.load(C / 'support4m-graph-v1/graph/anchor-vectors.f32.npy', mmap_mode='r')
    header = io.BytesIO()
    np.lib.format.write_array_header_1_0(header, {'descr': '<f4', 'fortran_order': False, 'shape': (2000000, 768)})
    digest = hashlib.sha256(header.getvalue()); digest.update(memoryview(vector_cache[:2000000]).cast('B'))
    expected = read(C / 'large-tsne-2m-v1/graph/complete.json')['files']['anchor-vectors.f32.npy']
    assert digest.hexdigest() == expected
    write(OUT / 'qualification.json', {'status': 'passed', 'utc': now(),
          'smaller_reclaimed_cache_replaced_by_bit_exact_4M_prefix': True,
          'reconstructed_2M_npy_sha256': expected, 'alignment_oracle': alignment_fixture(),
          'vendor_sources': {str(p.relative_to(VENDOR)): sha(p) for p in sorted((VENDOR / 'umap').glob('*.py'))},
          'old_failed_window_summary_sha256': sha(C / 'window-refinement-v1/summary.json'),
          'scope': 'Training-only local layout mechanism test; not stitched or unseen-map scores.'})
    del vector_cache; gc.collect()
    # Require one actual prior-control replay before admitting the paired family.
    prior = H / 'openalex-window-negative-rate-pilot/2d-w000-nsr5'
    first = read(prior / 'complete.json')
    assert first['rate5_matches_prior_coordinates_exactly'] and first['dimension'] == 2
    assert first['window'] == 0 and first['negative_sample_rate'] == 5 and first['epochs'] == 200
    destination = OUT / '2d-w000-nsr5'; destination.mkdir()
    for name, digest in first['files'].items():
        checked(prior / name, digest); os.link(prior / name, destination / name)
    write(destination / 'complete.json', first)
    write(OUT / 'recovery.json', {'prior_attempt': str(prior.parent),
          'change': 'Unique hierarchy_common module avoids inherited spawn-path collision with old common.py.',
          'scientific_settings_changed': False, 'reused_exact_control_sha256': sha(prior / 'complete.json'),
          'original_deadline_timestamp': read(prior.parent / 'launch.json')['deadline_timestamp']})
    results = [first]
    cases = [(d, k, rate) for d in [2, 3] for k in WINDOWS for rate in [5, 60]
             if (d, k, rate) != (2, 0, 5)]
    with mp.get_context('spawn').Pool(4) as pool:
        for result in pool.imap_unordered(fit_case, cases, chunksize=1):
            results.append(result)
            write(OUT / 'progress.json', {'status': 'fitting_and_scoring_training_windows', 'utc': now(),
                  'completed': len(results), 'total': 32, 'last': [result['dimension'], result['window'], result['negative_sample_rate']]})
            print(json.dumps({k: result[k] for k in ['dimension', 'window', 'negative_sample_rate', 'fit_seconds', 'means']}), flush=True)
    results.sort(key=lambda r: (r['dimension'], r['window'], r['negative_sample_rate']))
    write(OUT / 'summary.json', {'status': 'complete', 'utc': now(), 'seconds': time.monotonic() - started,
          'results': results, 'training_only': True, 'full_density_stitched_quality_measured': False,
          'unseen_placement_measured': False, 'final_test_queries_used': False})


if __name__ == '__main__':
    import json
    run()
