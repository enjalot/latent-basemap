"""Complete the size-by-schedule table using the retained graph/PCA lineage."""
from concurrent.futures import ProcessPoolExecutor, as_completed
import multiprocessing as mp
import os
from pathlib import Path
import time

import numba
import numpy as np
from scipy.sparse import load_npz
from threadpoolctl import threadpool_limits

from common import H, C, array_sha, guard, now, read, sha, write
from layout import fit, graph_from_neighbors
from scaled_math import timing_gate
from support_dose_factorial_math import exclusion_check


def inputs(name, dimension, size):
    key = f'{name}-{dimension}d'
    if size == 65536:
        root = H / 'parent-maps-v2' / key
        r = read(root / 'complete.json')
        for filename in ['initial.f32.npy', 'graph.npz']:
            assert sha(root / filename) == r['files'][filename]
        initial, graph = np.load(root / 'initial.f32.npy'), load_npz(root / 'graph.npz')
        old = read(H / 'dose-maps-v1' / key / 'complete.json')
        assert old['original_parent_receipt_sha256'] == sha(root / 'complete.json')
        targets = [(800, old['fits']['small800']), (1052, old['fits']['small1052-long'])]
        bindings = {str(root / 'complete.json'): sha(root / 'complete.json'),
                    str(H / 'dose-maps-v1' / key / 'complete.json'): sha(H / 'dose-maps-v1' / key / 'complete.json')}
        graph_origin = str(root / 'graph.npz')
    else:
        assert size == 262144
        root = H / 'large-maps-v1' / key
        r = read(root / 'complete.json')
        assert sha(root / 'initial.f32.npy') == r['files']['initial.f32.npy']
        initial = np.load(root / 'initial.f32.npy')
        cached = H / 'scaled-parents-v1' / key
        profile = H / 'scale-profiles-v1' / name
        pr = read(profile / 'complete.json')
        assert r['profile_receipt_sha256'] == sha(profile / 'complete.json')
        bindings = {str(root / 'complete.json'): sha(root / 'complete.json'),
                    str(profile / 'complete.json'): sha(profile / 'complete.json')}
        if (cached / 'complete.json').exists():
            cr = read(cached / 'complete.json')
            assert cr['large_fit_receipt_sha256'] == sha(root / 'complete.json')
            assert cr['initial_coordinates_sha256'] == sha(root / 'initial.f32.npy')
            assert sha(cached / 'graph.npz') == cr['files']['graph.npz']
            graph = load_npz(cached / 'graph.npz')
            bindings[str(cached / 'complete.json')] = sha(cached / 'complete.json')
            graph_origin = str(cached / 'graph.npz')
        else:
            for filename in ['neighbors.i32.npy', 'cosine.f64.npy']:
                assert sha(profile / filename) == pr['files'][filename]
            graph, _, _ = graph_from_neighbors(np.load(profile / 'neighbors.i32.npy'),
                                               np.load(profile / 'cosine.f64.npy'), 202610181520 + dimension)
            graph_origin = 'Same frozen construction from bound retained neighbor/cosine arrays'
        targets = [(200, r['fits']['coarse200']), (263, r['fits']['flat263long'])]
    assert initial.shape == (size, dimension) and graph.shape == (size, size)
    graph = graph.tocsr()
    graph.sort_indices()
    counts = {}
    for epochs, record in targets:
        count = int(np.sum(graph.data >= graph.data.max() / epochs))
        assert count == record['directed_edges_after_pruning']
        assert record['requested_seed'] == 202610181520 + dimension
        counts[str(epochs)] = count
    return initial, graph, {
        'size': size, 'initial_coordinates_sha256': sha(root / 'initial.f32.npy'),
        'graph_origin': graph_origin, 'input_receipts': bindings,
        'unpruned_graph_sha256': {k: array_sha(getattr(graph, k)) for k in ['indptr', 'indices', 'data']},
        'retained_epoch_pruning_counts_replayed': counts,
    }


def one(name, dimension, output):
    numba.set_num_threads(1)
    with threadpool_limits(limits=1):
        return inner(name, dimension, Path(output))


def inner(name, dimension, out):
    tick = time.monotonic()
    key = f'{name}-{dimension}d'
    folder = out / key
    folder.mkdir()
    guard()
    excluded = exclusion_check(name)
    records = {}
    for label, size, epochs in [('small200', 65536, 200), ('large800', 262144, 800)]:
        guard()
        write(folder / 'progress.json', {'status': 'factorial_fit', 'utc': now(), 'cell': label})
        initial, graph, ancestry = inputs(name, dimension, size)
        fitted, record = fit(initial, graph, epochs, 202610181520 + dimension)
        np.save(folder / (label + '.f32.npy'), fitted)
        records[label] = {'fit': record, 'ancestry': ancestry}
        del initial, graph, fitted
    write(folder / 'complete.json', {
        'status': 'complete', 'utc': now(), 'name': name, 'dimension': dimension,
        'fits': records, 'reserved_validation_exclusion': excluded,
        'seconds': time.monotonic() - tick,
        'files': {p.name: sha(p) for p in folder.glob('*.npy')},
        'heldout_vectors_used_for_fitting': False, 'map_quality_scored': False,
    })
    return {'name': name, 'dimension': dimension, 'seconds': time.monotonic() - tick,
            'receipt_sha256': sha(folder / 'complete.json')}


def run():
    tick = time.monotonic()
    out = Path(os.environ['TRANSFER_OUT'])
    intent = read(H / 'support-dose-factorial-intent-v1.json')
    write(out / 'intent.json', intent)
    for filename, digest in read(C / 'window-umap-source-v1/manifest.json').items():
        assert sha(C / 'window-umap-source-v1' / filename) == digest
    cases = [(n, d) for n in intent['panels'] for d in intent['dimensions']]
    records = [one(*cases[0], str(out))]
    gate = timing_gate(records[0]['seconds'], sum(d / 2 for _, d in cases[1:]), 4, 7200)
    write(out / 'first-case-timing.json', {'status': 'passed', 'utc': now(), **gate})
    with ProcessPoolExecutor(max_workers=4, mp_context=mp.get_context('spawn')) as pool:
        pending = [pool.submit(one, n, d, str(out)) for n, d in cases[1:]]
        for future in as_completed(pending):
            records.append(future.result())
            write(out / 'progress.json', {'status': 'factorial_fits', 'utc': now(), 'complete': len(records), 'total': 16})
    write(out / 'summary.json', {'status': 'complete', 'utc': now(), 'seconds': time.monotonic() - tick,
                                 'cases': records, 'first_case_timing_gate': gate, 'quality_scored': False})


if __name__ == '__main__':
    run()
