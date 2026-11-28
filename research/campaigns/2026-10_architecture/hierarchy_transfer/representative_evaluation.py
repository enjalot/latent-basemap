"""Alternative subset policies measured on the unchanged source-neighbor task."""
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
from score_math import map_recall, audit, BUDGETS
from followup_stats import analyze


def one(name, dimension, output):
    numba.set_num_threads(2)
    with threadpool_limits(limits=2):
        return inner(name, dimension, Path(output))


def inner(name, dimension, out):
    tick = time.monotonic()
    key = f'{name}-{dimension}d'
    folder = out/key
    folder.mkdir()
    intent = read(H/'representative-support-intent-v1.json')
    baseline = H/'static-evaluation-v2'/key
    br = read(baseline/'complete.json')
    for filename in ['whole250-projected.f32.npy', 'whole250-recall.f64.npy']:
        assert sha(baseline/filename) == br['files'][filename]
    original = np.load(baseline/'whole250-recall.f64.npy')
    truth_root = H/'source-search-v1'/name
    tr = read(truth_root/'complete.json')
    truth = []
    for filename in ['truth-indptr.i64.npy', 'truth-indices.i32.npy', 'truth-weights.f64.npy']:
        assert sha(truth_root/filename) == tr['files'][filename]
        truth.append(np.load(truth_root/filename))
    arms, deltas, columns = {}, [], []
    for arm in intent['arms']:
        guard()
        dest = folder/arm
        dest.mkdir()
        source = H/'representative-source-v1'/name/arm
        sr = read(source/'complete.json')
        assert sr['original_truth_receipt_sha256'] == sha(truth_root/'complete.json')
        fits = H/'representative-maps-v1'/key/arm
        fr = read(fits/'complete.json')
        assert fr['source_receipt_sha256'] == sha(source/'complete.json')
        assert sha(fits/'whole250.f32.npy') == fr['files']['whole250.f32.npy']
        if sr['identity_to_uniform']:
            control_fit = H/'parent-maps-v2'/key/'whole250-restart.f32.npy'
            assert sha(fits/'whole250.f32.npy') == sha(control_fit)
            for filename, target in [('whole250-projected.f32.npy', 'projected.f32.npy'), ('whole250-recall.f64.npy', 'recall.f64.npy')]:
                os.link(baseline/filename, dest/target)
            values = np.load(dest/'recall.f64.npy')
            np.testing.assert_array_equal(values, original)
            checks = {'identity_geometry_and_scores_bitexact': True,
                      'original_qualification_receipt_sha256': sha(baseline/'complete.json')}
            projection_seconds, score_seconds = 0., 0.
        else:
            for filename in ['nearest-support.i32.npy', 'support-cosine.f64.npy']:
                assert sha(source/filename) == sr['files'][filename]
            nearest = np.load(source/'nearest-support.i32.npy')
            cosine = np.load(source/'support-cosine.f64.npy')
            fixed = np.load(fits/'whole250.f32.npy')
            canary = project(fixed, nearest[-8:], cosine[-8:], batch=8, parallel=True)
            np.testing.assert_array_equal(canary, project(fixed, nearest[-8:], cosine[-8:], batch=4, parallel=False))
            np.testing.assert_array_equal(canary[:1], wrapper_single(fixed, nearest[-8:-7], cosine[-8:-7]))
            def progress(done, total):
                write(folder/'progress.json', {'status': 'representative_projection', 'utc': now(), 'arm': arm, 'rows': done, 'total': total})
            start = time.monotonic()
            points = project(fixed, nearest, cosine, batch=256, parallel=True, progress=progress)
            projection_seconds = time.monotonic()-start
            np.save(dest/'projected.f32.npy', points)
            start = time.monotonic()
            values, diagnostics = map_recall(points[:262144], points[262144:], *truth, workers=2)
            witness = audit(points[:262144], points[262144:], *truth, values)
            score_seconds = time.monotonic()-start
            np.save(dest/'recall.f64.npy', values)
            checks = {'actual_serial_parallel_batch_and_public_placement_bitexact': True,
                      'ties': diagnostics, 'full_distance_witnesses': witness}
        deltas.append(values-original)
        columns.extend({'candidate': arm, 'control': 'uniform_whole250', 'budget': b} for b in BUDGETS)
        record = {'status': 'complete', 'utc': now(), 'arm': arm, 'means': values.mean(0).tolist(),
                  'identity_to_uniform': sr['identity_to_uniform'], 'checks': checks,
                  'projection_seconds': projection_seconds, 'score_seconds': score_seconds,
                  'source_receipt_sha256': sha(source/'complete.json'), 'fit_receipt_sha256': sha(fits/'complete.json'),
                  'files': {p.name: sha(p) for p in dest.glob('*.npy')}}
        write(dest/'complete.json', record)
        arms[arm] = record
    delta = np.concatenate(deltas, axis=1)
    assert delta.shape == (2048, 8)
    inference = analyze(name, key, delta, columns, 202610182030, folder)
    record = {'status': 'complete', 'utc': now(), 'name': name, 'dimension': dimension,
              'arms': arms, 'uniform_control_means': original.mean(0).tolist(), **inference,
              'control_receipt_sha256': sha(baseline/'complete.json'),
              'selection_receipt_sha256': sha(H/'representative-selection-v1'/name/'complete.json'),
              'source_truth_receipt_sha256': sha(truth_root/'complete.json'), 'seconds': time.monotonic()-tick,
              'scope': 'Same65Ksupportsize,250Ntrainingrecipe,placement,referenceIDs andoriginalsource15truth. '
                       'Additionalreservoirselection/searchcostmeasuredseparately; currentdevelopmentqueries, nofreshconfirmationclaim.'}
    write(folder/'complete.json', record)
    return {'name': name, 'dimension': dimension, 'receipt_sha256': sha(folder/'complete.json')}


def run():
    tick = time.monotonic()
    out = Path(os.environ['TRANSFER_OUT'])
    intent = read(H/'representative-support-intent-v1.json')
    write(out/'intent.json', intent)
    records = []
    with ProcessPoolExecutor(max_workers=4, mp_context=mp.get_context('spawn')) as pool:
        futures = [pool.submit(one, name, d, str(out)) for name in intent['panels'] for d in intent['dimensions']]
        for future in as_completed(futures):
            records.append(future.result())
            write(out/'progress.json', {'status': 'representative_support_comparisons', 'utc': now(), 'completed': len(records), 'total': 16})
    write(out/'summary.json', {'status': 'complete', 'utc': now(), 'seconds': time.monotonic()-tick, 'cases': records})


if __name__ == '__main__':
    run()
