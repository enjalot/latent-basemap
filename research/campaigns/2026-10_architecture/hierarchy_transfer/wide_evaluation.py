"""Fixed maps, nested1M candidates, and explicit absolute/fractional budgets."""
from concurrent.futures import ProcessPoolExecutor, as_completed
import multiprocessing as mp
import os
from pathlib import Path
import time
import numba
import numpy as np
from threadpoolctl import threadpool_limits
from common import H, guard, read, write, sha, now
from projection import project, wrapper_single
from score_math import map_recall, audit
from followup_stats import analyze

BUDGETS = [15, 250, 2000, 16000, 64000]
NREF, NQ, OLD = 1048576, 2048, 262144


def bound(folder, filename, mmap=False):
    record = read(folder/'complete.json')
    assert sha(folder/filename) == record['files'][filename]
    return np.load(folder/filename, mmap_mode='r' if mmap else None)


def one(name, dimension, output):
    numba.set_num_threads(2)
    with threadpool_limits(limits=2):
        return inner(name, dimension, Path(output))


def qualify_placement(fixed, nearest, cosine, expected_old, old_count):
    # Old examples precede new inputs in a mixed batch; per-input trajectories
    # must be invariant to batching and to the expanded candidate population.
    canary = project(fixed, nearest, cosine, batch=len(nearest), parallel=True)
    np.testing.assert_array_equal(canary, project(fixed, nearest, cosine, batch=4, parallel=False))
    np.testing.assert_array_equal(canary[:old_count], expected_old)
    np.testing.assert_array_equal(canary[-1:], wrapper_single(fixed, nearest[-1:], cosine[-1:]))
    return {'mixed_old_new_serial_parallel_batch_bitexact': True,
            'old_rows_bitexact': old_count, 'public_actual_new_input_bitexact': True}


def fine_case(name, dimension, folder, truth):
    key = f'{name}-{dimension}d'
    neighbors = H/'wide-zoom-neighbors-v2'/key
    nr = read(neighbors/'complete.json')
    assert sha(neighbors/'route.u8.npy') == nr['route_sha256']
    route = np.load(neighbors/'route.u8.npy')
    old_zoom = H/'zoom-evaluation-v1'/key
    old_views = bound(old_zoom, 'per-view-raw.f32.npy')
    views = np.empty((NREF+NQ, dimension), np.float32)
    views[:OLD], views[NREF:] = old_views[:OLD], old_views[OLD:]
    fine, coverage, seen = np.empty((NQ, 2)), np.empty(NQ), np.zeros(NQ, np.uint8)
    off, indices, mass = truth
    windows, placement_seconds = [], 0.
    for window in range(16):
        guard()
        part = neighbors/f'w{window:02d}'
        positions = bound(part, 'extra-positions.i32.npy')
        nearest, cosine = bound(part, 'nearest.i32.npy'), bound(part, 'cosine.f64.npy')
        fitroot = H/'local-maps-v2'/key
        fixed = bound(fitroot, f'w{window:02d}-raw.f32.npy')
        original = H/'zoom-neighbors-v1'/key/f'w{window:02d}'
        old_positions = bound(original, 'assigned-positions.i32.npy')
        old_nn, old_cos = bound(original, 'nearest.i32.npy', True), bound(original, 'cosine.f64.npy', True)
        qualification = qualify_placement(fixed, np.concatenate([old_nn[:4], nearest[:4]]),
                                          np.concatenate([old_cos[:4], cosine[:4]]), old_views[old_positions[:4]], 4)
        tick = time.monotonic()
        views[positions] = project(fixed, nearest, cosine, batch=256, parallel=True)
        placement_seconds += time.monotonic()-tick
        references = np.flatnonzero(route[:NREF] == window)
        queries = np.flatnonzero(route[NREF:] == window)
        assert len(references) > 250
        inverse = np.full(NREF, -1, np.int32)
        inverse[references] = np.arange(len(references))
        ptr, local, weights = [0], [], []
        for q in queries:
            lo, hi = off[q:q+2]
            mapped = inverse[indices[lo:hi]]
            keep = mapped >= 0
            local.extend(mapped[keep].tolist())
            weights.extend(mass[lo:hi][keep].tolist())
            ptr.append(len(local))
            coverage[q] = float(mass[lo:hi][keep].sum()/15)
        if len(queries):
            local_truth = (np.asarray(ptr, np.int64), np.asarray(local, np.int32), np.asarray(weights, np.float64))
            values, diag = map_recall(views[references], views[NREF+queries], *local_truth, workers=2, budgets=[15, 250])
            witness = audit(views[references], views[NREF+queries], *local_truth, values, count=min(8, len(queries)), budgets=[15, 250])
            assert np.all(values <= coverage[queries, None]+1e-13)
            fine[queries] = values
            seen[queries] += 1
        else:
            diag, witness = [], {'no_queries': True}
        windows.append({'window': window, 'extra_references': len(positions), 'total_references': len(references),
                        'queries': len(queries), 'placement_qualification': qualification,
                        'ties': diag, 'full_distance_witnesses': witness})
        write(folder/'progress.json', {'status': 'wide_fine_views', 'utc': now(), 'completed_windows': window+1})
    assert np.all(seen == 1) and np.isfinite(views).all()
    np.testing.assert_array_equal(views[:OLD], old_views[:OLD])
    np.testing.assert_array_equal(views[NREF:], old_views[OLD:])
    np.save(folder/'fine-per-view-raw.f32.npy', views)
    np.save(folder/'fine-recall.f64.npy', fine)
    np.save(folder/'source-route-coverage.f64.npy', coverage)
    return fine, coverage, {'windows': windows, 'extra_placement_seconds': placement_seconds,
                            'old_reference_and_query_coordinates_reused_bitexact': True,
                            'neighbor_receipt_sha256': sha(neighbors/'complete.json')}


def inner(name, dimension, out):
    tick = time.monotonic()
    key = f'{name}-{dimension}d'
    folder = out/key
    folder.mkdir()
    source = H/'wide-source-v2'/name
    sr = read(source/'complete.json')
    truth = [bound(source, filename) for filename in
             ['truth-indptr.i64.npy', 'truth-indices.i32.npy', 'truth-weights.f64.npy']]
    static = H/'static-evaluation-v2'/key
    large = H/'large-evaluation-v1'/key
    parent = H/'parent-maps-v2'/key
    large_fit = H/'large-maps-v1'/key
    configurations = [('small_whole250', 'small', parent, 'whole250-restart', static, 'whole250'),
                      ('small_parent100', 'small', parent, 'parent100', static, 'parent100'),
                      ('large_coarse200', 'large', large_fit, 'coarse200', large, 'coarse200'),
                      ('large_flat263long', 'large', large_fit, 'flat263-long', large, 'flat263-long')]
    scores, checks, bindings, narrow_means = {}, {}, {}, {}
    for label, support, fitroot, fitname, oldroot, oldname in configurations:
        guard()
        fixed = bound(fitroot, fitname+'.f32.npy')
        original = bound(oldroot, oldname+'-projected.f32.npy')
        nearest = bound(source, support+'-nearest.i32.npy', True)
        cosine = bound(source, support+'-cosine.f64.npy', True)
        canary_positions = np.r_[np.arange(4), NREF+np.arange(4), OLD+np.arange(4)]
        expected = np.concatenate([original[:4], original[OLD:OLD+4]])
        qualification = qualify_placement(fixed, nearest[canary_positions], cosine[canary_positions], expected, 8)
        points = np.empty((NREF+NQ, dimension), np.float32)
        points[:OLD], points[NREF:] = original[:OLD], original[OLD:]
        def progress(done, total):
            write(folder/'progress.json', {'status': 'wide_global_extra_projection', 'utc': now(), 'arm': label, 'rows': done, 'total': total})
        start = time.monotonic()
        points[OLD:NREF] = project(fixed, nearest[OLD:NREF], cosine[OLD:NREF], batch=256, parallel=True, progress=progress)
        projection_seconds = time.monotonic()-start
        np.testing.assert_array_equal(points[:OLD], original[:OLD])
        np.testing.assert_array_equal(points[NREF:], original[OLD:])
        np.save(folder/f'{label}-projected.f32.npy', points)
        start = time.monotonic()
        values, diagnostics = map_recall(points[:NREF], points[NREF:], *truth, workers=2, budgets=BUDGETS)
        witness = audit(points[:NREF], points[NREF:], *truth, values, budgets=BUDGETS)
        scores[label] = values
        checks[label] = {'placement': qualification, 'extra_projection_seconds': projection_seconds,
                         'score_seconds': time.monotonic()-start, 'ties': diagnostics, 'full_distance_witnesses': witness}
        bindings[str(oldroot/(oldname+'-projected.f32.npy'))] = sha(oldroot/(oldname+'-projected.f32.npy'))
        narrow_means[label] = bound(oldroot, oldname+'-recall.f64.npy').mean(0).tolist()
    fine, coverage, fine_check = fine_case(name, dimension, folder, truth)
    coarse, medium = scores['large_coarse200'], scores['small_parent100']
    scores.update(fine_coarse=np.column_stack([fine[:, 0], coarse[:, 1:]]),
                  three_levels=np.column_stack([fine[:, 0], medium[:, 1], coarse[:, 2:]]),
                  small_fine15=np.column_stack([fine[:, 0], medium[:, 1:]]))
    intent = read(H/'wide-reference-intent-v1.json')
    differences, columns = [], []
    for contrast in intent['primary_contrasts']:
        differences.append(scores[contrast['candidate']]-scores[contrast['control']])
        columns.extend({**contrast, 'budget': b} for b in BUDGETS)
    delta = np.concatenate(differences, axis=1)
    assert delta.shape == (NQ, 20)
    inference = analyze(name, key, delta, columns, 202610182010, folder)
    for label, values in scores.items():
        np.save(folder/f'{label}-recall.f64.npy', values)
    old_coverage = bound(H/'zoom-evaluation-v1'/key, 'source-route-coverage.f64.npy')
    record = {'status': 'complete', 'utc': now(), 'name': name, 'dimension': dimension,
              'references': NREF, 'queries': NQ, 'budgets': BUDGETS, 'means': {k: v.mean(0).tolist() for k, v in scores.items()},
              'original262K_component_means': narrow_means, **inference,
              'old_vs_new_mean_source_route_coverage': [float(old_coverage.mean()), float(coverage.mean())],
              'source15_mean_old_prefix_mass': sr['mean_source15_mass_inside_old_prefix'],
              'global_checks': checks, 'fine_checks': fine_check, 'original_coordinate_bindings': bindings,
              'source_receipt_sha256': sha(source/'complete.json'), 'seconds': time.monotonic()-tick,
              'serving_coordinate_bytes': {'flat': (NREF+NQ)*dimension*4,
                  'fine_coarse_or_small_fine15': 2*(NREF+NQ)*dimension*4, 'three_levels': 3*(NREF+NQ)*dimension*4},
              'route_ID_bytes': NREF+NQ, 'up_to_query_placements': {'flat': 1, 'two_levels': 2, 'three_levels': 3},
              'files': {p.name: sha(p) for p in folder.glob('*.npy')},
              'comparison_scope': 'Fixedmaps andqueries, largereligiblecandidatepopulation. Source15neighborreplacementandcrowdingbothchange. '
                                  'B16000old/B64000new approximatelysame6.1percentcandidatefraction; notfullcorpusquality. '
                                  'Different-supportcontrast hasdifferenttrainingcost, whilezoom/flat263comparisonretainsoriginalrowepochbudgetcontrol.'}
    write(folder/'complete.json', record)
    return {'name': name, 'dimension': dimension, 'receipt_sha256': sha(folder/'complete.json')}


def run():
    tick = time.monotonic()
    out = Path(os.environ['TRANSFER_OUT'])
    intent = read(H/'wide-reference-intent-v1.json')
    write(out/'intent.json', intent)
    records = []
    with ProcessPoolExecutor(max_workers=4, mp_context=mp.get_context('spawn')) as pool:
        futures = [pool.submit(one, name, d, str(out)) for name in intent['panels'] for d in intent['dimensions']]
        for future in as_completed(futures):
            records.append(future.result())
            write(out/'progress.json', {'status': 'wide_reference_comparisons', 'utc': now(), 'completed': len(records), 'total': 8})
    write(out/'summary.json', {'status': 'complete', 'utc': now(), 'seconds': time.monotonic()-tick, 'cases': records})


if __name__ == '__main__':
    run()
