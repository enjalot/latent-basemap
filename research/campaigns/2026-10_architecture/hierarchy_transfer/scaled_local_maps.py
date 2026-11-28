"""Matched 262K fine-hierarchy allocations with training-only frame alignment."""
from concurrent.futures import ProcessPoolExecutor, as_completed
import multiprocessing as mp
import os
from pathlib import Path
import time
import numba
import numpy as np
from threadpoolctl import threadpool_limits
from common import H, guard, read, write, sha, now
from layout import graph_from_neighbors, fit, similarity
from scaled_math import ALLOCATIONS, bound, timing_gate


def one(name, d, out):
    numba.set_num_threads(2)
    with threadpool_limits(limits=2):
        return inner(name, d, Path(out))


def fit_window(coordinate, ids, nn, cos, d, w, epochs):
    seed = 202610182130+100*d+w
    graph, _, _ = graph_from_neighbors(nn, cos, seed)
    initial = coordinate[ids].astype(np.float64)
    initial -= initial.mean(0)
    initial = (initial/np.max(np.abs(initial))*10).astype(np.float32)
    raw, fr = fit(initial, graph, epochs, seed)
    aligned, transform = similarity(raw, coordinate[ids])
    return raw, fr, aligned, transform


def inner(name, d, out, parent_stage='scaled-parents-v1',
          source_stage='scaled-local-source-v1', allocations=ALLOCATIONS,
          allocation_specs=None, window_allocations=None):
    tick = time.monotonic()
    key = f'{name}-{d}d'
    folder = out/key
    folder.mkdir()
    parent = H/parent_stage/key
    pr = read(parent/'complete.json')
    source = H/source_stage/key
    sr = read(source/'complete.json')
    assert sr['parent_receipt_sha256'] == sha(parent/'complete.json')
    allocation_receipts = {}
    for allocation in allocations:
        specs = allocation_specs or {'parent100_local100': (100, 100), 'parent200_local33': (33, 200)}
        epochs, parent_epochs = specs[allocation]
        window_allocation = (window_allocations or {}).get(allocation, allocation)
        part = folder/allocation
        part.mkdir()
        windows = parent/window_allocation
        wr = read(windows/'complete.json')
        assert sha(windows/'complete.json') == pr['window_receipts'][window_allocation]
        coordinate = bound(parent, f'parent{parent_epochs}.f32.npy', pr)
        assert wr['parent_coordinates_sha256'] == sha(parent/f'parent{parent_epochs}.f32.npy')
        owner = bound(windows, 'owner.i16.npy', wr)
        stitched = coordinate.astype(np.float64)
        seen = np.zeros(len(stitched), np.uint8)
        records = []
        source_part = source/window_allocation
        spr = read(source_part/'complete.json')
        assert sha(source_part/'complete.json') == sr['allocation_receipts'][window_allocation]
        for w in range(16):
            guard()
            ids = bound(windows, f'window{w:02d}-ids.i32.npy', wr)
            core = bound(windows, f'window{w:02d}-core.i32.npy', wr)
            graphdir = source_part/f'w{w:02d}'
            gr = read(graphdir/'complete.json')
            assert gr == spr['windows'][w]
            assert gr['window_ids_sha256'] == sha(windows/f'window{w:02d}-ids.i32.npy')
            nn, cos = bound(graphdir, 'neighbors.i32.npy', gr), bound(graphdir, 'cosine.f64.npy', gr)
            raw, fr, aligned, transform = fit_window(coordinate, ids, nn, cos, d, w, epochs)
            np.testing.assert_array_equal(ids[:len(core)], core)
            assert np.all(owner[core] == w)
            stitched[core] = aligned[:len(core)]
            seen[core] += 1
            np.save(part/f'w{w:02d}-raw.f32.npy', raw)
            np.save(part/f'w{w:02d}-aligned.f64.npy', aligned)
            records.append({'window': w, 'fit': fr, 'alignment': transform, 'core_rows': len(core),
                            'graph_receipt_sha256': sha(graphdir/'complete.json')})
            write(folder/'progress.json', {'status': 'scaled_local_fit', 'utc': now(), 'allocation': allocation,
                                          'windows_complete': w+1, 'total': 16})
        assert np.all(seen == 1) and np.isfinite(stitched).all()
        np.save(part/'stitched.f64.npy', stitched)
        row_epochs = parent_epochs*262144+sum(r['fit']['row_epochs'] for r in records)
        assert row_epochs == (parent_epochs+1.5*epochs)*262144
        r = {'status': 'complete', 'utc': now(), 'allocation': allocation, 'fits': records,
             'parent_epochs': parent_epochs, 'local_epochs': epochs, 'total_row_epochs': row_epochs,
             'source_receipt_sha256': sha(source_part/'complete.json'), 'window_receipt_sha256': sha(windows/'complete.json'),
             'files': {p.name: sha(p) for p in part.glob('*.npy')}, 'heldout_used': False}
        write(part/'complete.json', r)
        allocation_receipts[allocation] = sha(part/'complete.json')
    r = {'status': 'complete', 'utc': now(), 'name': name, 'dimension': d, 'allocation_receipts': allocation_receipts,
         'parent_receipt_sha256': sha(parent/'complete.json'), 'source_receipt_sha256': sha(source/'complete.json'),
         'seconds': time.monotonic()-tick, 'map_quality_scored': False}
    write(folder/'complete.json', r)
    return r


def run():
    tick = time.monotonic()
    out = Path(os.environ['TRANSFER_OUT'])
    intent = read(H/'scaled-hierarchy-allocation-intent-v1.json')
    write(out/'intent.json', intent)
    cases = [(n, d) for n in intent['panels'] for d in intent['dimensions']]
    first = one(*cases[0], str(out))
    gate = timing_gate(first['seconds'], sum(d/2 for _, d in cases[1:]), 2, 5400)
    write(out/'first-case-timing.json', {'status': 'passed', 'utc': now(), **gate})
    records = [first]
    with ProcessPoolExecutor(max_workers=2, mp_context=mp.get_context('spawn')) as pool:
        futures = [pool.submit(one, n, d, str(out)) for n, d in cases[1:]]
        for future in as_completed(futures):
            records.append(future.result())
            write(out/'progress.json', {'status': 'scaled_local_maps', 'utc': now(), 'complete': len(records), 'total': 8})
    write(out/'summary.json', {'status': 'complete', 'utc': now(), 'cases': records,
                              'seconds': time.monotonic()-tick, 'first_case_timing_gate': gate})


if __name__ == '__main__':
    run()
