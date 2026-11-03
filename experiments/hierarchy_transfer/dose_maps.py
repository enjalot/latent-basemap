"""Give the smaller support the larger support's training row-epoch budget."""
from concurrent.futures import ProcessPoolExecutor, as_completed
import multiprocessing as mp
import os
from pathlib import Path
import time
import numba
import numpy as np
from scipy.sparse import load_npz
from threadpoolctl import threadpool_limits
from common import H, C, guard, read, write, sha, now
from layout import fit


def one(name, dimension, output):
    numba.set_num_threads(1)
    with threadpool_limits(limits=1):
        return inner(name, dimension, Path(output))


def inner(name, dimension, out):
    tick = time.monotonic()
    folder = out/f'{name}-{dimension}d'
    folder.mkdir()
    original = H/'parent-maps-v2'/folder.name
    receipt = read(original/'complete.json')
    for filename in ['initial.f32.npy', 'graph.npz']:
        assert sha(original/filename) == receipt['files'][filename]
    initial = np.load(original/'initial.f32.npy')
    graph = load_npz(original/'graph.npz')
    assert len(initial) == 65536 and graph.shape == (65536, 65536)
    seed = 202610181520+dimension
    records = {}
    base, records['small800'] = fit(initial, graph, 800, seed)
    np.save(folder/'small800.f32.npy', base)
    write(folder/'progress.json', {'status': 'small800_ready', 'utc': now()})
    restart, records['small1052-restart'] = fit(base, graph, 252, seed+10000)
    np.save(folder/'small1052-restart.f32.npy', restart)
    write(folder/'progress.json', {'status': 'small1052_restart_ready', 'utc': now()})
    longer, records['small1052-long'] = fit(initial, graph, 1052, seed)
    np.save(folder/'small1052-long.f32.npy', longer)
    assert 800*len(initial) == 200*262144 and 1052*len(initial) == 263*262144
    record = {'status': 'complete', 'utc': now(), 'name': name, 'dimension': dimension,
              'fits': records, 'support_rows': len(initial), 'seconds': time.monotonic()-tick,
              'original_parent_receipt_sha256': sha(original/'complete.json'),
              'row_epochs': {'small800': 800*65536, 'small1052-restart': 1052*65536, 'small1052-long': 1052*65536},
              'files': {p.name: sha(p) for p in folder.glob('*.npy')}, 'quality_scored': False}
    write(folder/'complete.json', record)
    return {'name': name, 'dimension': dimension, 'receipt_sha256': sha(folder/'complete.json')}


def run():
    tick = time.monotonic()
    out = Path(os.environ['TRANSFER_OUT'])
    intent = read(H/'dose-control-intent-v1.json')
    write(out/'intent.json', intent)
    for filename, digest in read(C/'window-umap-source-v1/manifest.json').items():
        assert sha(C/'window-umap-source-v1'/filename) == digest
    records = []
    with ProcessPoolExecutor(max_workers=4, mp_context=mp.get_context('spawn')) as pool:
        futures = [pool.submit(one, name, d, str(out)) for name in intent['panels'] for d in intent['dimensions']]
        for future in as_completed(futures):
            guard()
            records.append(future.result())
            write(out/'progress.json', {'status': 'matched_rowepoch_small_support_fits', 'utc': now(), 'completed': len(records), 'total': 16})
    write(out/'summary.json', {'status': 'complete', 'utc': now(), 'seconds': time.monotonic()-tick, 'cases': records})


if __name__ == '__main__':
    run()
