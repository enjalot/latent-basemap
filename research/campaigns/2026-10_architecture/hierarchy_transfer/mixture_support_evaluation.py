"""Fixed mixed-support projection versus bound uniform and full-FPS controls."""
from concurrent.futures import ProcessPoolExecutor, as_completed
import multiprocessing as mp
import os
from pathlib import Path
import time
import numba
import numpy as np
from threadpoolctl import threadpool_limits
from common import H, read, write, sha, now
from projection import project
from score_math import map_recall, audit
from scaled_math import bound, placement_check, timing_gate
from followup_stats import analyze
from mixture_support_math import columns, contrasts, bytes_guard


def one(name, dimension, output):
    numba.set_num_threads(2)
    with threadpool_limits(limits=2):
        return inner(name, dimension, Path(output))


def inner(name, dimension, out):
    tick = time.monotonic()
    key = f'{name}-{dimension}d'
    folder = out/key
    folder.mkdir()
    source = H/'mixture-support-source-v1'/name
    fits = H/'mixture-support-maps-v1'/key
    sr, fr = read(source/'complete.json'), read(fits/'complete.json')
    assert fr['source_receipt_sha256'] == sha(source/'complete.json')
    fixed = bound(fits, 'whole250.f32.npy', fr)
    nn, cosine = bound(source, 'nearest-support.i32.npy', sr), bound(source, 'support-cosine.f64.npy', sr)
    chosen, expected, canary = placement_check(fixed, nn, cosine)
    def progress(done, total):
        write(folder/'progress.json', {'status': 'mixed_support_projection', 'utc': now(), 'rows': done, 'total': total})
    start = time.monotonic()
    points = project(fixed, nn, cosine, batch=256, parallel=True, progress=progress)
    projection_seconds = time.monotonic()-start
    np.testing.assert_array_equal(points[chosen], expected)
    np.save(folder/'projected.f32.npy', points)
    truth_root = H/'source-search-v1'/name
    assert sr['bindings'][str(truth_root/'complete.json')] == sha(truth_root/'complete.json')
    truth = [bound(truth_root, f) for f in ['truth-indptr.i64.npy', 'truth-indices.i32.npy', 'truth-weights.f64.npy']]
    start = time.monotonic()
    values, diagnostics = map_recall(points[:262144], points[262144:], *truth, workers=2)
    witness = audit(points[:262144], points[262144:], *truth, values, count=32)
    score_seconds = time.monotonic()-start
    np.save(folder/'recall.f64.npy', values)
    uniform_root = H/'static-evaluation-v2'/key
    farthest_root = H/'representative-evaluation-v1'/key/'farthest_first'
    uniform = bound(uniform_root, 'whole250-recall.f64.npy')
    farthest = bound(farthest_root, 'recall.f64.npy')
    delta = contrasts(values, uniform, farthest)
    np.save(folder/'query-delta.f64.npy', delta)
    inference = analyze(name, key, delta, columns(), 202610182900, folder)
    record = {'status': 'complete', 'utc': now(), 'name': name, 'dimension': dimension,
        'means': {'mixed25': values.mean(0).tolist(), 'uniform_whole250': uniform.mean(0).tolist(),
                  'farthest_first': farthest.mean(0).tolist()}, 'inference': inference,
        'checks': {'placement': canary, 'production_selected_rows_bitexact': True,
                   'ties': diagnostics, 'full_distance_witnesses': witness},
        'projection_seconds': projection_seconds, 'score_seconds': score_seconds,
        'bindings': {str(p): sha(p) for p in [source/'complete.json', fits/'complete.json',
                    truth_root/'complete.json', uniform_root/'complete.json', farthest_root/'complete.json']},
        'files': {p.name: sha(p) for p in folder.glob('*.npy')}, 'seconds': time.monotonic()-tick,
        'scope': 'Same support size, fitting work and original source15 task. Selection/search work is additional. Development evidence; no fresh validation.'}
    write(folder/'complete.json', record)
    bytes_guard()
    return {'name': name, 'dimension': dimension, 'seconds': record['seconds'],
            'receipt_sha256': sha(folder/'complete.json')}


def run():
    tick = time.monotonic()
    out = Path(os.environ['TRANSFER_OUT'])
    intent = read(H/'mixture-support-intent-v1.json')
    write(out/'intent.json', intent)
    cases = [(n, d) for n in intent['panels'] for d in [2, 3]]
    results = [one(*cases[0], str(out))]
    gate = timing_gate(results[0]['seconds'], sum(d/2 for _, d in cases[1:]), 2, 3600)
    write(out/'first-case-timing.json', {'status': 'passed', 'utc': now(), **gate})
    with ProcessPoolExecutor(max_workers=2, mp_context=mp.get_context('spawn')) as pool:
        futures = [pool.submit(one, n, d, str(out)) for n, d in cases[1:]]
        for future in as_completed(futures):
            results.append(future.result())
            write(out/'progress.json', {'status': 'mixed_support_evaluation', 'utc': now(), 'complete': len(results), 'total': 16})
    write(out/'summary.json', {'status': 'complete', 'utc': now(), 'cases': results,
        'seconds': time.monotonic()-tick, 'first_case_timing_gate': gate, 'artifact_bytes': bytes_guard()})


if __name__ == '__main__':
    run()
