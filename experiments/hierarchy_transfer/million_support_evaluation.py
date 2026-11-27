"""1M support against equal-duration and equal-row-epoch smaller controls."""
from concurrent.futures import ProcessPoolExecutor, as_completed
import multiprocessing as mp
import os
from pathlib import Path
import time
import numba
import numpy as np
from threadpoolctl import threadpool_limits

from common import H, guard, now, read, sha, write
from projection import project
from followup_stats import analyze
from score_math import map_recall, audit
from scaled_math import bound, placement_check, timing_gate
from wide_evaluation import qualify_placement
from million_support_pipeline_math import BUDGETS, CELLS, columns, contrasts, incremental_bytes

N, OLD, NQ = 1048576, 262144, 2048


def one(name, d, output):
    numba.set_num_threads(2)
    with threadpool_limits(limits=2):
        return inner(name, d, Path(output))


def inner(name, d, out):
    tick = time.monotonic()
    key = f'{name}-{d}d'
    folder = out/key
    folder.mkdir()
    source = H/'million-support-source-v2'/name
    sr = read(source/'complete.json')
    truth = {pop: [bound(source, prefix+'-'+f, sr) for f in
                  ['truth-indptr.i64.npy', 'truth-indices.i32.npy', 'truth-weights.f64.npy']]
             for pop, prefix in [('current1M', 'current'), ('prefix262K', 'prefix')]}
    bindings = {str(source/'complete.json'): sha(source/'complete.json')}
    scores = {pop: {} for pop in BUDGETS}
    records = {}
    for cell in CELLS:
        guard()
        qualification, projection_seconds = {}, 0.
        if cell == 'large200':
            wide = H/'wide-evaluation-v2'/key
            old = H/'large-evaluation-v1'/key
            points = bound(wide, 'large_coarse200-projected.f32.npy')
            original = bound(old, 'coarse200-projected.f32.npy')
            np.testing.assert_array_equal(points[:OLD], original[:OLD])
            np.testing.assert_array_equal(points[N:], original[OLD:])
            qualification = {'prefix_and_query_coordinates_bitexact': True, 'incremental_projection_reused': True}
            bindings[str(wide/'complete.json')] = sha(wide/'complete.json')
            bindings[str(old/'complete.json')] = sha(old/'complete.json')
        else:
            fitroot = H/('million-support-maps-v2' if cell == 'million200' else 'support-dose-factorial-maps-v1')/key
            fixed = bound(fitroot, cell+'.f32.npy')
            bindings[str(fitroot/'complete.json')] = sha(fitroot/'complete.json')
            if cell == 'million200':
                nearest = bound(source, 'nearest-support.i32.npy', sr)
                cosine = bound(source, 'support-cosine.f64.npy', sr)
                indices, expected, qualification = placement_check(fixed, nearest, cosine)
                start = time.monotonic()
                def progress(done, count):
                    write(folder/'progress.json', {'status': 'million_projection', 'utc': now(), 'cell': cell, 'rows': done, 'total': count})
                points = project(fixed, nearest, cosine, batch=256, parallel=True, progress=progress)
                projection_seconds = time.monotonic()-start
                np.testing.assert_array_equal(points[indices], expected)
            else:
                wide = H/'wide-source-v2'/name
                original_source = H/'large-source-search-v1'/name
                nearest, cosine = [bound(wide, f) for f in ['large-nearest.i32.npy', 'large-cosine.f64.npy']]
                for array, filename in [(nearest, 'nearest-support.i32.npy'), (cosine, 'support-cosine.f64.npy')]:
                    old_array = bound(original_source, filename)
                    np.testing.assert_array_equal(array[:OLD], old_array[:OLD])
                    np.testing.assert_array_equal(array[N:], old_array[OLD:])
                old = H/'support-dose-factorial-evaluation-v1'/key
                original = bound(old, 'large800-projected.f32.npy')
                selected = np.r_[np.arange(4), N+np.arange(4), OLD+np.arange(4)]
                qualification = qualify_placement(fixed, nearest[selected], cosine[selected],
                                                  np.r_[original[:4], original[OLD:OLD+4]], 8)
                points = np.empty((N+NQ, d), np.float32)
                points[:OLD], points[N:] = original[:OLD], original[OLD:]
                start = time.monotonic()
                def progress(done, count):
                    write(folder/'progress.json', {'status': 'million_control_extra_projection', 'utc': now(), 'cell': cell, 'rows': done, 'total': count})
                points[OLD:N] = project(fixed, nearest[OLD:N], cosine[OLD:N], batch=256, parallel=True, progress=progress)
                projection_seconds = time.monotonic()-start
                np.testing.assert_array_equal(points[:OLD], original[:OLD])
                np.testing.assert_array_equal(points[N:], original[OLD:])
                qualification['all_prefix_query_neighbors_and_coordinates_bitexact'] = True
                for root in [wide, original_source, old]:
                    bindings[str(root/'complete.json')] = sha(root/'complete.json')
            np.save(folder/(cell+'-projected.f32.npy'), points)
            del nearest, cosine, fixed
        assert points.shape == (N+NQ, d) and np.isfinite(points).all()
        scored = {}
        for pop, budgets in BUDGETS.items():
            count = N if pop == 'current1M' else OLD
            start = time.monotonic()
            values, ties = map_recall(points[:count], points[N:], *truth[pop], workers=2, budgets=budgets)
            witnesses = audit(points[:count], points[N:], *truth[pop], values, budgets=budgets)
            if cell == 'large200':
                replay_root, replay_file = ((H/'wide-evaluation-v2'/key, 'large_coarse200-recall.f64.npy') if pop == 'current1M'
                                            else (H/'large-evaluation-v1'/key, 'coarse200-recall.f64.npy'))
                np.testing.assert_array_equal(values, bound(replay_root, replay_file))
            elif cell == 'large800' and pop == 'prefix262K':
                np.testing.assert_array_equal(values, bound(H/'support-dose-factorial-evaluation-v1'/key, 'large800-recall.f64.npy'))
            np.save(folder/(pop+'-'+cell+'-recall.f64.npy'), values)
            scores[pop][cell] = values
            scored[pop] = {'means': values.mean(0).tolist(), 'ties': ties, 'full_distance_witnesses': witnesses,
                           'score_seconds': time.monotonic()-start}
        records[cell] = {'placement': qualification, 'incremental_projection_seconds': projection_seconds,
                         'populations': scored, 'serving_coordinate_bytes': points.nbytes}
        del points
        incremental_bytes()
    delta = contrasts(scores)
    inference = analyze(name, key, delta, columns(), 202610182610, folder)
    np.save(folder/'query-delta.f64.npy', delta)
    record = {'status': 'complete', 'utc': now(), 'name': name, 'dimension': d,
        'cells': records, 'inference': inference, 'bindings': bindings,
        'means': {pop: {cell: score.mean(0).tolist() for cell, score in cells.items()} for pop, cells in scores.items()},
        'files': {p.name: sha(p) for p in folder.glob('*.npy')}, 'seconds': time.monotonic()-tick,
        'scope': 'Fixed original development queries, separate1M and262K source15 populations. Equal-rowepochs does not equate search,graph or elapsed work. Static maps; no fresh validation or fullcorpus quality claim.'}
    write(folder/'complete.json', record)
    return {'name': name, 'dimension': d, 'seconds': record['seconds'], 'receipt_sha256': sha(folder/'complete.json')}


def run():
    tick = time.monotonic()
    out = Path(os.environ['TRANSFER_OUT'])
    intent = read(H/'million-support-intent-v1.json')
    write(out/'intent.json', intent)
    cases = [(n, d) for n in intent['panels'] for d in intent['dimensions']]
    records = [one(*cases[0], str(out))]
    gate = timing_gate(records[0]['seconds'], sum(d/2 for _, d in cases[1:]), 2, 3600)
    write(out/'first-case-timing.json', {'status': 'passed', 'utc': now(), **gate})
    with ProcessPoolExecutor(max_workers=2, mp_context=mp.get_context('spawn')) as pool:
        futures = [pool.submit(one, n, d, str(out)) for n, d in cases[1:]]
        for future in as_completed(futures):
            records.append(future.result())
            write(out/'progress.json', {'status': 'million_support_evaluation', 'utc': now(), 'complete': len(records), 'total': 8})
    write(out/'summary.json', {'status': 'complete', 'utc': now(), 'cases': records,
        'seconds': time.monotonic()-tick, 'first_case_timing_gate': gate,
        'incremental_allocated_bytes': incremental_bytes()})


if __name__ == '__main__':
    run()
