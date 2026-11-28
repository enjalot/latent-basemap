"""Reuse each parent partition while crossing local33/100 training schedules."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import multiprocessing as mp
import os
from pathlib import Path
import time
import numba
import numpy as np
from threadpoolctl import threadpool_limits
from common import H, C, array_sha, guard, now, read, sha, write
from layout import graph_from_neighbors, fit
from scaled_math import bound, timing_gate
from support_dose_factorial_math import exclusion_check
from hierarchy_duration_math import NEW, BASE, fixture, bytes_guard


def inputs(name, d, cell, w):
    key = f'{name}-{d}d'
    base = BASE[cell]
    parent_epochs = 100 if base.startswith('parent100_') else 200
    parent = H/'scaled-parents-v1'/key
    pr = read(parent/'complete.json')
    windows = parent/base
    wr = read(windows/'complete.json')
    assert sha(windows/'complete.json') == pr['window_receipts'][base]
    coordinate = bound(parent, f'parent{parent_epochs}.f32.npy', pr)
    assert wr['parent_coordinates_sha256'] == sha(parent/f'parent{parent_epochs}.f32.npy')
    ids = bound(windows, f'window{w:02d}-ids.i32.npy', wr)
    core = bound(windows, f'window{w:02d}-core.i32.npy', wr)
    assert len(ids) == 24576 and len(core) == 16384
    np.testing.assert_array_equal(ids[:len(core)], core)
    source = H/'scaled-local-source-v1'/key/base/f'w{w:02d}'
    sr = read(source/'complete.json')
    old = H/'scaled-local-maps-v1'/key/base
    oldr = read(old/'complete.json')
    assert oldr['window_receipt_sha256'] == sha(windows/'complete.json')
    assert oldr['fits'][w]['graph_receipt_sha256'] == sha(source/'complete.json')
    assert sr['window_ids_sha256'] == sha(windows/f'window{w:02d}-ids.i32.npy')
    seed = 202610182130+100*d+w
    graph, _, _ = graph_from_neighbors(bound(source, 'neighbors.i32.npy', sr),
                                      bound(source, 'cosine.f64.npy', sr), seed)
    initial = coordinate[ids].astype(np.float64)
    initial -= initial.mean(0)
    initial = (initial/np.max(np.abs(initial))*10).astype(np.float32)
    previous = oldr['fits'][w]['fit']
    assert previous['requested_seed'] == seed
    assert np.sum(graph.data >= graph.data.max()/previous['epochs']) == previous['directed_edges_after_pruning']
    ancestry = {'initial_sha256': array_sha(initial),
                'graph_hashes': {k: array_sha(getattr(graph, k)) for k in ['indptr', 'indices', 'data']},
                'bindings': {str(p): sha(p) for p in [parent/'complete.json', windows/'complete.json', source/'complete.json', old/'complete.json']},
                'original_local_epochs': previous['epochs'], 'requested_seed': seed}
    return initial, graph, ancestry


def preflight(out):
    tick = time.monotonic()
    numba.set_num_threads(1)
    cases = []
    for name in read(H/'hierarchy-duration-intent-v1.json')['panels']:
        excluded = exclusion_check(name)
        for d in [2, 3]:
            key = f'{name}-{d}d'
            folder = out/key
            folder.mkdir()
            windows, replays = {}, []
            for cell in NEW:
                windows[cell] = []
                for w in range(16):
                    guard()
                    initial, graph, ancestry = inputs(name, d, cell, w)
                    windows[cell].append(ancestry)
                    if w == 0:
                        old = H/'scaled-local-maps-v1'/key/BASE[cell]
                        repeated, _ = fit(initial, graph, ancestry['original_local_epochs'], ancestry['requested_seed'])
                        np.testing.assert_array_equal(repeated, bound(old, 'w00-raw.f32.npy'))
                        replays.append({'base': BASE[cell], 'window': 0, 'all_coordinates_bitexact': True})
                    del initial, graph
            write(folder/'complete.json', {'status': 'complete', 'utc': now(), 'name': name, 'dimension': d,
                'windows': windows, 'retained_fit_replays': replays, 'fresh_exclusion': excluded})
            cases.append({'name': name, 'dimension': d, 'receipt_sha256': sha(folder/'complete.json')})
            write(out/'progress.json', {'status': 'hierarchy_duration_preflight', 'utc': now(), 'complete': len(cases), 'total': 8})
    for filename, digest in read(C/'window-umap-source-v1/manifest.json').items():
        assert sha(C/'window-umap-source-v1'/filename) == digest
    write(out/'summary.json', {'status': 'complete', 'utc': now(), 'cases': cases, 'fixture': fixture(),
        'actual_graph_initial_checks': 256, 'retained_fit_replays': 16, 'new_map_quality_opened': False,
        'seconds': time.monotonic()-tick})


def one(name, d, output):
    numba.set_num_threads(1)
    with threadpool_limits(limits=1):
        tick = time.monotonic()
        assert time.time() < read(H/'contract.json')['fit_cutoff_timestamp']
        key = f'{name}-{d}d'
        folder = Path(output)/key
        folder.mkdir()
        pre = H/'hierarchy-duration-preflight-v1'/key
        checks = read(pre/'complete.json')
        excluded = exclusion_check(name)
        cells = {}
        for cell in NEW:
            part = folder/cell
            part.mkdir()
            epochs = 33 if cell.endswith('local33') else 100
            records = []
            for w in range(16):
                guard()
                initial, graph, ancestry = inputs(name, d, cell, w)
                assert ancestry == checks['windows'][cell][w]
                raw, fit_record = fit(initial, graph, epochs, ancestry['requested_seed'])
                np.save(part/f'w{w:02d}-raw.f32.npy', raw)
                records.append({'window': w, 'fit': fit_record, 'ancestry': ancestry})
                write(folder/'progress.json', {'status': 'hierarchy_duration_fit', 'utc': now(), 'cell': cell, 'windows_complete': w+1})
            write(part/'complete.json', {'status': 'complete', 'utc': now(), 'cell': cell, 'base': BASE[cell],
                'fits': records, 'files': {p.name: sha(p) for p in part.glob('*.npy')}, 'heldout_used': False})
            cells[cell] = sha(part/'complete.json')
        write(folder/'complete.json', {'status': 'complete', 'utc': now(), 'name': name, 'dimension': d,
            'cells': cells, 'preflight_receipt_sha256': sha(pre/'complete.json'), 'fresh_exclusion': excluded,
            'seconds': time.monotonic()-tick, 'quality_scored': False})
        bytes_guard()
        return {'name': name, 'dimension': d, 'seconds': time.monotonic()-tick, 'receipt_sha256': sha(folder/'complete.json')}


def run(only_preflight):
    tick = time.monotonic()
    out = Path(os.environ['TRANSFER_OUT'])
    intent = read(H/'hierarchy-duration-intent-v1.json')
    write(out/'intent.json', intent)
    if only_preflight:
        preflight(out)
        return
    pre = H/'hierarchy-duration-preflight-v1'
    assert read(pre/'terminal.json')['summary_sha256'] == sha(pre/'summary.json')
    cases = [(n, d) for n in intent['panels'] for d in [2, 3]]
    results = [one(*cases[0], str(out))]
    gate = timing_gate(results[0]['seconds'], sum(d/2 for _, d in cases[1:]), 2, 7200)
    write(out/'first-case-timing.json', {'status': 'passed', 'utc': now(), **gate})
    with ProcessPoolExecutor(max_workers=2, mp_context=mp.get_context('spawn')) as pool:
        pending = [pool.submit(one, n, d, str(out)) for n, d in cases[1:]]
        for future in as_completed(pending):
            results.append(future.result())
            write(out/'progress.json', {'status': 'hierarchy_duration_maps', 'utc': now(), 'complete': len(results), 'total': 8})
    write(out/'summary.json', {'status': 'complete', 'utc': now(), 'cases': results,
        'seconds': time.monotonic()-tick, 'first_case_timing_gate': gate, 'artifact_bytes': bytes_guard()})


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--preflight', action='store_true')
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        run(args.preflight)
