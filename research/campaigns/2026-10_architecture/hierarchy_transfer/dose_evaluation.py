"""Same-rowepoch support-size contrasts, with fixed source task and placement."""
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
    intent = read(H/'dose-control-intent-v1.json')
    source = H/'source-search-v1'/name
    sr = read(source/'complete.json')
    arrays = {}
    for filename in ['nearest-support.i32.npy', 'support-cosine.f64.npy',
                     'truth-indptr.i64.npy', 'truth-indices.i32.npy', 'truth-weights.f64.npy']:
        assert sha(source/filename) == sr['files'][filename]
        arrays[filename] = np.load(source/filename)
    nearest, cosine = arrays['nearest-support.i32.npy'], arrays['support-cosine.f64.npy']
    truth = [arrays[x] for x in ['truth-indptr.i64.npy', 'truth-indices.i32.npy', 'truth-weights.f64.npy']]
    fits = H/'dose-maps-v1'/key
    fr = read(fits/'complete.json')
    large = H/'large-evaluation-v1'/key
    lr = read(large/'complete.json')
    arms, differences, columns = {}, [], []
    for contrast in intent['primary_contrasts']:
        guard()
        arm, control = contrast['candidate'], contrast['control']
        path = fits/f'{arm}.f32.npy'
        assert sha(path) == fr['files'][path.name]
        fixed = np.load(path)
        canary = project(fixed, nearest[-8:], cosine[-8:], batch=8, parallel=True)
        np.testing.assert_array_equal(canary, project(fixed, nearest[-8:], cosine[-8:], batch=4, parallel=False))
        np.testing.assert_array_equal(canary[:1], wrapper_single(fixed, nearest[-8:-7], cosine[-8:-7]))
        start = time.monotonic()
        def progress(done, total):
            write(folder/'progress.json', {'status': 'dose_projection', 'utc': now(), 'arm': arm, 'rows': done, 'total': total})
        points = project(fixed, nearest, cosine, batch=256, parallel=True, progress=progress)
        projection_seconds = time.monotonic()-start
        np.save(folder/f'{arm}-projected.f32.npy', points)
        scores, diagnostics = map_recall(points[:262144], points[262144:], *truth, workers=2)
        witness = audit(points[:262144], points[262144:], *truth, scores)
        np.save(folder/f'{arm}-recall.f64.npy', scores)
        filename = f'{control}-recall.f64.npy'
        assert sha(large/filename) == lr['files'][filename]
        baseline = np.load(large/filename)
        differences.append(scores-baseline)
        columns.extend({**contrast, 'budget': b} for b in BUDGETS)
        arms[arm] = {'means': scores.mean(0).tolist(), 'control': control,
                     'control_means': baseline.mean(0).tolist(), 'ties': diagnostics, 'full_distance_witnesses': witness,
                     'actual_serial_parallel_batch_and_public_parity': True, 'projection_seconds': projection_seconds,
                     'control_score_sha256': sha(large/filename), 'fit_sha256': sha(path)}
    delta = np.concatenate(differences, axis=1)
    assert delta.shape == (2048, 12)
    result = {'status': 'complete', 'utc': now(), 'name': name, 'dimension': dimension, 'arms': arms,
              **analyze(name, key, delta, columns, 202610181930, folder),
              'fit_receipt_sha256': sha(fits/'complete.json'), 'larger_receipt_sha256': sha(large/'complete.json'),
              'source_truth_receipt_sha256': sha(source/'complete.json'), 'seconds': time.monotonic()-tick,
              'files': {p.name: sha(p) for p in folder.glob('*.npy')},
              'comparison_scope': 'Sameinitializationmethod/optimizer/seedrule andtotalrowepochs; differentsupport,graph,negativecontext,andperpointdose. '
                                  'Rowepochs areabudgetproxy, not equalwallorgraphwork. Currentdevelopmentqueries.'}
    write(folder/'complete.json', result)
    return {'name': name, 'dimension': dimension, 'receipt_sha256': sha(folder/'complete.json')}


def run():
    tick = time.monotonic()
    out = Path(os.environ['TRANSFER_OUT'])
    intent = read(H/'dose-control-intent-v1.json')
    write(out/'intent.json', intent)
    records = []
    with ProcessPoolExecutor(max_workers=4, mp_context=mp.get_context('spawn')) as pool:
        futures = [pool.submit(one, name, d, str(out)) for name in intent['panels'] for d in intent['dimensions']]
        for future in as_completed(futures):
            records.append(future.result())
            write(out/'progress.json', {'status': 'dose_comparisons', 'utc': now(), 'completed': len(records), 'total': 16})
    write(out/'summary.json', {'status': 'complete', 'utc': now(), 'seconds': time.monotonic()-tick, 'cases': records})


if __name__ == '__main__':
    run()
