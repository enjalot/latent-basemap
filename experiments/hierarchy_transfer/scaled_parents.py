"""262K parents and matched flat250 control; parent200 is reused exactly."""
from concurrent.futures import ProcessPoolExecutor, as_completed
import multiprocessing as mp
import os
from pathlib import Path
import time
import numba
import numpy as np
from scipy.sparse import save_npz
from threadpoolctl import threadpool_limits
from common import H, guard, read, write, sha, now
from layout import graph_from_neighbors, fit, partition
from scaled_math import ALLOCATIONS, bound, timing_gate


def one(name, d, out):
    numba.set_num_threads(2)
    with threadpool_limits(limits=2):
        tick = time.monotonic()
        key = f'{name}-{d}d'
        folder = Path(out)/key
        folder.mkdir()
        old = H/'large-maps-v1'/key
        oldr = read(old/'complete.json')
        profile = H/'scale-profiles-v1'/name
        pr = read(profile/'complete.json')
        assert pr['rows'] == 262144 and oldr['profile_receipt_sha256'] == sha(profile/'complete.json')
        initial = bound(old, 'initial.f32.npy', oldr)
        nn, cos = (bound(profile, p, pr) for p in ['neighbors.i32.npy', 'cosine.f64.npy'])
        seed = 202610181520+d
        graph, _, _ = graph_from_neighbors(nn, cos, seed)
        del nn, cos
        for epochs, label in [(200, 'coarse200'), (263, 'flat263long')]:
            count = int(np.sum(graph.data >= graph.data.max()/epochs))
            assert count == oldr['fits'][label]['directed_edges_after_pruning']
        save_npz(folder/'graph.npz', graph)
        parent, first = fit(initial, graph, 100, seed)
        np.save(folder/'parent100.f32.npy', parent)
        whole, second = fit(parent, graph, 150, seed+10000)
        np.save(folder/'flat250-restart.f32.npy', whole)
        os.link(old/'coarse200.f32.npy', folder/'parent200.f32.npy')
        coarse = bound(old, 'coarse200.f32.npy', oldr)
        windows = {}
        for label, points in [(ALLOCATIONS[0], parent), (ALLOCATIONS[1], coarse)]:
            part = folder/label
            part.mkdir()
            owner, pieces = partition(points)
            np.save(part/'owner.i16.npy', owner)
            seen = np.zeros(262144, np.uint8)
            for w, piece in enumerate(pieces):
                core, ids = piece['core'], piece['ids']
                assert len(core) == 16384 and len(ids) == 24576 and len(np.unique(ids)) == 24576
                np.testing.assert_array_equal(ids[:len(core)], core)
                assert np.all(owner[core] == w)
                seen[core] += 1
                np.save(part/f'window{w:02d}-core.i32.npy', core)
                np.save(part/f'window{w:02d}-ids.i32.npy', ids)
            assert np.all(seen == 1)
            receipt = {'status': 'complete', 'utc': now(), 'allocation': label, 'rows': 262144,
                       'windows': 16, 'core_rows': 16384, 'halo_rows': 8192,
                       'parent_coordinates_sha256': sha(folder/('parent100.f32.npy' if label == ALLOCATIONS[0] else 'parent200.f32.npy')),
                       'files': {p.name: sha(p) for p in part.glob('*.npy')}}
            write(part/'complete.json', receipt)
            windows[label] = sha(part/'complete.json')
        result = {'status': 'complete', 'utc': now(), 'name': name, 'dimension': d,
                  'parent100_fit': first, 'flat_continuation150_fit': second,
                  'parent200_reused_fit': oldr['fits']['coarse200'], 'training_rows': 262144,
                  'flat250_row_epochs': first['row_epochs']+second['row_epochs'],
                  'initial_coordinates_sha256': sha(old/'initial.f32.npy'),
                  'source_profile_receipt_sha256': sha(profile/'complete.json'),
                  'large_fit_receipt_sha256': sha(old/'complete.json'), 'window_receipts': windows,
                  'files': {p.name: sha(p) for p in folder.iterdir() if p.suffix in ['.npy', '.npz']},
                  'seconds': time.monotonic()-tick, 'heldout_used': False}
        assert result['flat250_row_epochs'] == 250*262144
        write(folder/'complete.json', result)
        return {'name': name, 'dimension': d, 'seconds': result['seconds'], 'receipt_sha256': sha(folder/'complete.json')}


def run():
    tick = time.monotonic()
    out = Path(os.environ['TRANSFER_OUT'])
    intent = read(H/'scaled-hierarchy-allocation-intent-v1.json')
    write(out/'intent.json', intent)
    cases = [(n, d) for n in intent['panels'] for d in intent['dimensions']]
    first = one(*cases[0], str(out))
    gate = timing_gate(first['seconds'], sum(d/2 for _, d in cases[1:]), 2, 10800)
    write(out/'first-case-timing.json', {'status': 'passed', 'utc': now(), **gate})
    records = [first]
    with ProcessPoolExecutor(max_workers=2, mp_context=mp.get_context('spawn')) as pool:
        futures = [pool.submit(one, n, d, str(out)) for n, d in cases[1:]]
        for future in as_completed(futures):
            records.append(future.result())
            write(out/'progress.json', {'status': 'scaled_parents_and_flat_control', 'utc': now(), 'complete': len(records), 'total': 8})
    write(out/'summary.json', {'status': 'complete', 'utc': now(), 'seconds': time.monotonic()-tick,
                              'cases': records, 'first_case_timing_gate': gate, 'map_quality_scored': False})


if __name__ == '__main__':
    run()
