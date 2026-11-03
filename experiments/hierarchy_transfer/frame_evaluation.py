"""Frozen unseen insertion of rigid frame-repair candidates and fixed inference."""
from concurrent.futures import ProcessPoolExecutor, as_completed
import multiprocessing as mp
import os
from pathlib import Path
import time
import numba
import numpy as np
from threadpoolctl import threadpool_limits
from common import H, guard, now, read, write, sha
from projection import project, wrapper_single
from score_math import map_recall, audit, BUDGETS
from followup_stats import analyze


def one(name, d, out):
    numba.set_num_threads(2)
    with threadpool_limits(limits=2):
        return inner(name, d, Path(out))


def inner(name, d, out):
    tick = time.monotonic()
    intent = read(H/'frame-seam-intent-v1.json')
    key = f'{name}-{d}d'
    folder = out/key
    folder.mkdir()
    source = H/'source-search-v1'/name
    sr = read(source/'complete.json')
    required = ['nearest-support.i32.npy', 'support-cosine.f64.npy', 'truth-indptr.i64.npy',
                'truth-indices.i32.npy', 'truth-weights.f64.npy']
    for filename in required:
        assert sha(source/filename) == sr['files'][filename]
    nn, cos, ip, ids, mass = [np.load(source/x) for x in required]
    original = H/'static-evaluation-v2'/key
    br = read(original/'complete.json')
    assert br['source_search_receipt_sha256'] == sha(source/'complete.json')
    arrays, bindings = {}, {}
    for label in intent['controls']:
        path = original/f'{label}-recall.f64.npy'
        assert sha(path) == br['files'][path.name]
        arrays[label] = np.load(path)
        bindings[str(path)] = sha(path)
    fitted = H/'frame-fits-v1'/key
    fr = read(fitted/'complete.json')
    maps = {}
    for label in intent['arms']:
        guard()
        path = fitted/f'{label}.f64.npy'
        assert sha(path) == fr['files'][path.name]
        coordinates = np.load(path).astype(np.float32)
        probe = project(coordinates, nn[-8:], cos[-8:], batch=8, parallel=True)
        np.testing.assert_array_equal(probe, project(coordinates, nn[-8:], cos[-8:], batch=4, parallel=False))
        np.testing.assert_array_equal(probe[:1], wrapper_single(coordinates, nn[-8:-7], cos[-8:-7]))
        start = time.monotonic()
        def progress(done, total):
            write(folder/'progress.json', {'status': 'frame_projection', 'utc': now(), 'arm': label, 'rows': done, 'total': total})
        points = project(coordinates, nn, cos, batch=256, parallel=True, progress=progress)
        seconds = time.monotonic()-start
        np.save(folder/f'{label}-projected.f32.npy', points)
        values, diag = map_recall(points[:262144], points[262144:], ip, ids, mass, workers=2)
        witness = audit(points[:262144], points[262144:], ip, ids, mass, values)
        np.save(folder/f'{label}-recall.f64.npy', values)
        arrays[label] = values
        maps[label] = {'means': values.mean(0).tolist(), 'projection_seconds': seconds,
                       'ties': diag, 'full_distance_witnesses': witness,
                       'actual8query_serial_parallel_batch_and_public_parity': True}
    differences, columns = [], []
    for label in intent['arms']:
        for control in intent['controls']:
            differences.append(arrays[label]-arrays[control])
            columns.extend({'candidate': label, 'control': control, 'budget': budget} for budget in BUDGETS)
    delta = np.concatenate(differences, axis=1)
    assert delta.shape == (2048, 24)
    inference = analyze(name, key, delta, columns, 202610181720, folder)
    result = {'status': 'complete', 'utc': now(), 'name': name, 'dimension': d,
              'maps': maps, 'means': {k: v.mean(0).tolist() for k, v in arrays.items()},
              'inference': inference, 'source_receipt_sha256': sha(source/'complete.json'),
              'fit_receipt_sha256': sha(fitted/'complete.json'), 'controls': bindings,
              'files': {p.name: sha(p) for p in folder.glob('*.npy')},
              'seconds': time.monotonic()-tick,
              'scope': 'Fixed translation-only second pass; measured static unseen fidelity, '
                       'not a claim that translating a zoom view can improve its internal ranks.'}
    write(folder/'complete.json', result)
    return result


def run():
    tick = time.monotonic()
    out = Path(os.environ['TRANSFER_OUT'])
    intent = read(H/'frame-seam-intent-v1.json')
    write(out/'intent.json', intent)
    records = []
    with ProcessPoolExecutor(max_workers=4, mp_context=mp.get_context('spawn')) as pool:
        futures = [pool.submit(one, name, d, str(out)) for name in intent['panels'] for d in [2, 3]]
        for future in as_completed(futures):
            r = future.result()
            records.append({'name': r['name'], 'dimension': r['dimension'],
                'receipt_sha256': sha(out/f"{r['name']}-{r['dimension']}d"/'complete.json')})
            write(out/'progress.json', {'status': 'frame_comparisons', 'utc': now(), 'complete': len(records), 'total': 16})
            print({'complete': r['name'], 'dimension': r['dimension']}, flush=True)
    write(out/'summary.json', {'status': 'complete', 'utc': now(), 'seconds': time.monotonic()-tick, 'cases': records})


if __name__ == '__main__':
    run()
