"""Local hierarchy on the retained strong4M parent, with a fixed edge taper."""
from concurrent.futures import ProcessPoolExecutor, as_completed
import gc
import multiprocessing as mp
import os
from pathlib import Path
import time
import numpy as np
from threadpoolctl import threadpool_limits
from hierarchy_common import H, C, read, write, now, sha, checked, guard
from openalex_window_pilot import WINDOWS, score, parameters, similarity, umap, VENDOR

OUT = H / 'openalex-strong-parent-pilot-v1'
OLD = H / 'openalex-nsr60-full-v1'


def check():
    guard(float(os.environ['HIERARCHY_STUDY_DEADLINE']))


def one(spec):
    d, w = spec; check(); start = time.monotonic()
    folder = OUT / f'{d}d-w{w:03d}'; folder.mkdir()
    graph = C / f'window-graph-v1/graphs/{d}d-c{w:03d}'
    receipt = read(graph / 'complete.json')
    for name, digest in receipt['files'].items(): checked(graph / name, digest)
    rows = np.load(graph / 'anchor_indices.u32.npy')
    original = np.load(C / f'training-generalization-v1/native-{d}d-training.f32.npy', mmap_mode='r')[rows].astype(np.float64)
    frame = read(C / f'support4m-projection-v1/complete-{d}d.json')
    raw = np.load(C / f'support4m-refinement-v2/fits/{d}d/i{50 if d == 2 else 200:05d}/anchors.f64.npy', mmap_mode='r')[rows]
    parent = raw/frame['scale']+np.asarray(frame['mean_native_coordinates'])
    features = np.load(C / 'support4m-graph-v1/graph/anchor-vectors.f32.npy', mmap_mode='r')[rows]
    knn = np.load(graph / 'knn-indices.i32.npy'); dist = np.load(graph / 'knn-distances.f32.npy')
    centered = parent-parent.mean(0); initial = (centered/abs(centered).max()*10).astype(np.float32)
    kwargs = parameters(d, w, initial); kwargs['negative_sample_rate'] = 60
    tick = time.monotonic()
    with threadpool_limits(limits=4):
        model = umap.UMAP(**kwargs, precomputed_knn=(knn.copy(), dist.copy(), None))
        local = np.asarray(model.fit_transform(features), np.float32)
    fit_seconds = time.monotonic()-tick
    assert local.shape == parent.shape and np.isfinite(local).all()
    np.testing.assert_array_equal(model._knn_indices, knn); np.testing.assert_array_equal(model._knn_dists, dist)
    center = np.load(C / f'hierarchical-preflight-v1/centers-{d}d.f64.npy')[w]
    radius = np.linalg.norm(original-center, axis=1); bandwidth = float(np.median(radius))
    aligned, transform = similarity(local, parent, np.exp(-(radius/bandwidth)**2))
    taper = np.maximum(0, 1-(radius/radius.max())**2)**2
    tapered = parent+taper[:, None]*(aligned-parent)
    previous = OLD / f'{d}d-w{w:03d}-nsr60'
    old = read(previous / 'complete.json')
    for name in ['local.f32.npy', 'query_anchor_indices.u32.npy']:
        checked(previous / name, old['files'][name])
    query = np.load(previous / 'query_anchor_indices.u32.npy')
    inverse = {int(v): i for i, v in enumerate(rows)}
    q = np.asarray([inverse[int(v)] for v in query], np.int64)
    global_graph = np.load(C / 'large-tsne-2m-v1/graph/neighbors.u32.npy', mmap_mode='r')
    scores = {name: score(points, rows, q, knn, global_graph) for name, points in
              [('strong_parent', parent), ('old_native_init', np.load(previous / 'local.f32.npy')),
               ('hard', aligned), ('taper', tapered)]}
    np.testing.assert_array_equal(scores['old_native_init'], np.load(previous / 'candidate-scores.f64.npy'))
    for name, a in [('local.f32.npy', local), ('aligned.f64.npy', aligned), ('tapered.f64.npy', tapered),
                    ('taper.f64.npy', taper), ('query_anchor_indices.u32.npy', query)]: np.save(folder / name, a)
    for name, a in scores.items(): np.save(folder / f'{name}-scores.f64.npy', a)
    result = {'status': 'complete', 'utc': now(), 'dimension': d, 'window': w,
          'fit_seconds': fit_seconds, 'seconds': time.monotonic()-start, 'source_rows': len(rows),
          'parent': 'Retained4M-refined support first2M identities, converted to native frame; same local graph and window as native-init control.',
          'alignment': transform, 'taper': '(max(0,1-(native-center-radius/window-max-radius)^2))^2',
          'taper_quantiles': np.quantile(taper, [0, .1, .5, .9, 1]).tolist(),
          'same_original_native_alignment_weights': True, 'old_control_scores_reproduced_exactly': True,
          'score_means': {name: a.mean(0).tolist() for name, a in scores.items()},
          'graph_receipt_sha256': sha(graph / 'complete.json'), 'old_receipt_sha256': sha(previous / 'complete.json'),
          'files': {p.name: sha(p) for p in folder.glob('*.npy')},
          'heldout_quality_claim': False, 'final_test_queries_used': False}
    write(folder / 'complete.json', result); del model; gc.collect()
    return result


def run():
    start = time.monotonic(); intent = H / 'openalex-strong-parent-pilot-intent-v1.json'; plan = read(intent)
    write(OUT / 'contract.json', plan)
    for path, digest in plan['input_sha256'].items(): check(); checked(Path(path), digest)
    checked(VENDOR / 'manifest.json', plan['vendor_manifest_sha256'])
    for name, digest in read(VENDOR / 'manifest.json').items(): checked(VENDOR / name, digest)
    results = []
    with ProcessPoolExecutor(max_workers=2, mp_context=mp.get_context('spawn')) as pool:
        pending = [pool.submit(one, (d, w)) for d in [2, 3] for w in WINDOWS]
        for future in as_completed(pending):
            results.append(future.result())
            write(OUT / 'progress.json', {'status': 'training_only_strong_parent_pilot', 'utc': now(),
                  'completed': len(results), 'total': 16, 'seconds': time.monotonic()-start})
    summary = {}
    for d in [2, 3]:
        means = {name: np.mean([r['score_means'][name] for r in results if r['dimension'] == d], axis=0)
                 for name in ['strong_parent', 'old_native_init', 'hard', 'taper']}
        gates = {}
        for case in ['hard', 'taper']:
            delta = means[case]-means['strong_parent']
            gates[case] = {'difference': delta.tolist(), 'admit_full_followup': bool(delta[1] >= .005 and delta[3] >= -.01)}
        summary[str(d)] = {'means': {name: a.tolist() for name, a in means.items()}, 'training_only_gates': gates}
    write(OUT / 'summary.json', {'status': 'complete', 'utc': now(), 'seconds': time.monotonic()-start,
          'dimensions': summary, 'cases': results, 'metrics': ['local_graph_B14', 'global_source_B15_within_window',
          'global_source_B250_within_window', 'global_source_B2000_within_window', 'source15_containment'],
          'scope': 'Within-window training proxy; does not measure globally stitched or unseen-query fidelity.',
          'heldout_quality_claim': False, 'final_test_queries_used': False})


if __name__ == '__main__': run()
