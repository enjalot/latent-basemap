"""Same 100+150 epoch whole-map recipe after each fixed metric intervention."""
from concurrent.futures import ProcessPoolExecutor, as_completed
import multiprocessing as mp
import os
from pathlib import Path
import time
import numba
import numpy as np
from threadpoolctl import threadpool_limits
from common import H, C, guard, now, read, write, sha
from layout import graph_from_neighbors, fit


def one(name, dimension, arm, out):
    numba.set_num_threads(2)
    with threadpool_limits(limits=2):
        tick = time.monotonic()
        source = H/'metric-source-v1'/name/arm
        receipt = read(source/'complete.json')
        for filename in ['training-vectors.f32.npy', 'neighbors.i32.npy', 'cosine.f64.npy']:
            assert sha(source/filename) == receipt['files'][filename]
        assert receipt['graph_qualification']['mean_recall'] >= .995
        folder = Path(out)/f'{name}-{dimension}d'/arm
        folder.mkdir(parents=True)
        x = np.array(np.load(source/'training-vectors.f32.npy'), np.float64)
        centered = x-x.mean(0)
        _, basis = np.linalg.eigh(centered.T @ centered)
        basis = basis[:, -dimension:][:, ::-1]
        for j in range(dimension):
            if basis[np.argmax(abs(basis[:, j])), j] < 0:
                basis[:, j] *= -1
        initial = centered @ basis
        initial = (initial/np.max(abs(initial))*10).astype(np.float32)
        seed = 202610181420+dimension
        nn = np.load(source/'neighbors.i32.npy')
        cos = np.load(source/'cosine.f64.npy')
        graph, _, _ = graph_from_neighbors(nn, cos, seed)
        guard()
        parent, first = fit(initial, graph, 100, seed)
        whole, second = fit(parent, graph, 150, seed+10000)
        for filename, array in [('initial.f32.npy', initial), ('parent100.f32.npy', parent),
                                ('whole250.f32.npy', whole)]:
            np.save(folder/filename, array)
        record = {'status': 'complete', 'utc': now(), 'name': name, 'dimension': dimension, 'arm': arm,
                  'parent': first, 'continuation': second, 'row_epochs': 250*65536,
                  'source_receipt_sha256': sha(source/'complete.json'),
                  'files': {p.name: sha(p) for p in folder.glob('*.npy')},
                  'seconds': time.monotonic()-tick, 'heldout_used': False,
                  'scope': 'Same PCA rule, optimizer, schedules and seeds as original whole250; '
                           'the transformation changes both graph and initialization. No claim that these effects are separated.'}
        write(folder/'complete.json', record)
        return record


def run():
    out = Path(os.environ['TRANSFER_OUT'])
    intent = read(H/'metric-map-intent-v1.json')
    write(out/'intent.json', intent)
    for filename, digest in read(C/'window-umap-source-v1/manifest.json').items():
        assert sha(C/'window-umap-source-v1'/filename) == digest
    tick = time.monotonic()
    records = []
    with ProcessPoolExecutor(max_workers=2, mp_context=mp.get_context('spawn')) as pool:
        futures = [pool.submit(one, name, d, arm, str(out))
                   for name in intent['panels'] for d in [2, 3] for arm in intent['arms']]
        for future in as_completed(futures):
            record = future.result()
            records.append(record)
            write(out/'progress.json', {'status': 'metric_maps', 'utc': now(), 'complete': len(records), 'total': 32})
            print({'complete': record['name'], 'dimension': record['dimension'], 'arm': record['arm']}, flush=True)
    write(out/'summary.json', {'status': 'complete', 'utc': now(), 'seconds': time.monotonic()-tick,
                              'cases': records, 'map_quality_scored': False})


if __name__ == '__main__':
    run()
