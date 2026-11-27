"""Same250N whole-map recipe on frozen alternative65K support identities."""
from concurrent.futures import ProcessPoolExecutor, as_completed
import multiprocessing as mp
import os
from pathlib import Path
import time
import numba
import numpy as np
from threadpoolctl import threadpool_limits
from common import H, C, guard, read, write, sha, now, array_sha
from layout import graph_from_neighbors, fit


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
    records = {}
    for arm in intent['arms']:
        guard()
        dest = folder/arm
        dest.mkdir()
        source = H/'representative-source-v1'/name/arm
        sr = read(source/'complete.json')
        if sr['identity_to_uniform']:
            original = H/'parent-maps-v2'/key
            prior = read(original/'complete.json')
            for label, filename in [('initial', 'initial.f32.npy'), ('parent100', 'parent100.f32.npy'), ('whole250', 'whole250-restart.f32.npy')]:
                assert sha(original/filename) == prior['files'][filename]
                os.link(original/filename, dest/(label+'.f32.npy'))
            fits = {'parent100': prior['parent'], 'restart150': prior['whole_continuation']}
            cost = {'new_fit_seconds': 0., 'new_training_row_epochs': 0, 'reused_control_row_epochs': 250*65536}
            original_binding = sha(original/'complete.json')
        else:
            selection = H/'representative-selection-v1'/name/f'{arm}-indices.i32.npy'
            assert sha(selection) == sr['selected_positions_sha256']
            indices = np.load(selection)
            x = np.load(H/'training-panels-v1'/name/'vectors.f32.npy', mmap_mode='r')[indices]
            assert array_sha(x) == sr['selected_vectors_sha256']
            x = x.astype(np.float64)
            centered = x-x.mean(0)
            _, basis = np.linalg.eigh(centered.T@centered)
            basis = basis[:, -dimension:][:, ::-1]
            for j in range(dimension):
                if basis[np.argmax(abs(basis[:, j])), j] < 0:
                    basis[:, j] *= -1
            initial = centered@basis
            initial = (initial/np.max(abs(initial))*10).astype(np.float32)
            for filename in ['neighbors.i32.npy', 'cosine.f64.npy']:
                assert sha(source/filename) == sr['files'][filename]
            nn, cosine = np.load(source/'neighbors.i32.npy'), np.load(source/'cosine.f64.npy')
            seed = 202610181420+dimension
            graph, _, _ = graph_from_neighbors(nn, cosine, seed)
            del x, centered, nn, cosine
            parent, r0 = fit(initial, graph, 100, seed)
            whole, r1 = fit(parent, graph, 150, seed+10000)
            for label, value in [('initial', initial), ('parent100', parent), ('whole250', whole)]:
                np.save(dest/(label+'.f32.npy'), value)
            fits = {'parent100': r0, 'restart150': r1}
            cost = {'new_fit_seconds': r0['seconds']+r1['seconds'], 'new_training_row_epochs': 250*65536}
            original_binding = None
        record = {'status': 'complete', 'utc': now(), 'name': name, 'dimension': dimension, 'arm': arm,
                  'identity_to_uniform': sr['identity_to_uniform'], 'source_receipt_sha256': sha(source/'complete.json'),
                  'original_control_receipt_sha256': original_binding, 'fits': fits, 'cost': cost,
                  'files': {p.name: sha(p) for p in dest.glob('*.npy')}, 'map_quality_scored': False}
        write(dest/'complete.json', record)
        records[arm] = {'receipt_sha256': sha(dest/'complete.json'), 'identity_to_uniform': sr['identity_to_uniform']}
    result = {'status': 'complete', 'utc': now(), 'name': name, 'dimension': dimension, 'arms': records, 'seconds': time.monotonic()-tick}
    write(folder/'complete.json', result)
    return {'name': name, 'dimension': dimension, 'receipt_sha256': sha(folder/'complete.json')}


def run():
    tick = time.monotonic()
    out = Path(os.environ['TRANSFER_OUT'])
    intent = read(H/'representative-support-intent-v1.json')
    write(out/'intent.json', intent)
    for filename, digest in read(C/'window-umap-source-v1/manifest.json').items():
        assert sha(C/'window-umap-source-v1'/filename) == digest
    records = []
    with ProcessPoolExecutor(max_workers=2, mp_context=mp.get_context('spawn')) as pool:
        futures = [pool.submit(one, name, d, str(out)) for name in intent['panels'] for d in intent['dimensions']]
        for future in as_completed(futures):
            records.append(future.result())
            write(out/'progress.json', {'status': 'representative_maps', 'utc': now(), 'completed': len(records), 'total': 16})
    write(out/'summary.json', {'status': 'complete', 'utc': now(), 'seconds': time.monotonic()-tick, 'cases': records})


if __name__ == '__main__':
    run()
