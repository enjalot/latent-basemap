"""Fixed85% local3D transfer, with only independently qualified acceleration."""
from concurrent.futures import ProcessPoolExecutor, as_completed
import multiprocessing as mp
import sys
import time
import numba
import numpy as np
from threadpoolctl import threadpool_limits
from openalex_full3d_common import *
from umap_frozen_transform import insert, wrapper_single, VENDOR
sys.path.insert(0, str(C/'affine-totalcap-3d200-code-v1'))
from totalcap import totalcap, scalar_cap

OUT = INSERT
PILOT = H/'openalex-3d-transfer-insert-v1'
CANARY = H/'openalex-parallel-insert-canary-v1'


def one(spec):
    w, parallel = spec; numba.set_num_threads(4 if parallel else 1)
    with threadpool_limits(limits=1):
        start = time.monotonic(); check(); key = f'3d-w{w:03d}'; folder = OUT/key; folder.mkdir()
        search = SEARCH/key; fit = FITS/key; sr = verified(search); fr = verified(fit)
        assert sr['local_source_search_gate_passed'] and sr['graph_receipt_sha256'] == fr['graph_receipt_sha256']
        raw = np.load(fit/'local.f32.npy'); before = sha(fit/'local.f32.npy'); a = fr['alignment']
        np.testing.assert_array_equal(a['scale']*raw.astype(np.float64) @ np.asarray(a['rotation'])+a['offset'], np.load(fit/'aligned.f64.npy'))
        route = np.load(SEARCH/'geometry-route.i16.npy', mmap_mode='r')
        rows = np.load(search/'map-rows.u32.npy'); np.testing.assert_array_equal(rows, np.flatnonzero(route == w))
        base = np.load(C/'density-300k-v1/maps/2m-constant-3d-300000/coordinates.f32.npy', mmap_mode='r')
        nn = np.load(search/'nearest-local.i32.npy'); cos = np.load(search/'cosine.f64.npy')
        rawquery = np.empty((len(rows), 3), np.float32); points = np.empty_like(rawquery); clipped = 0
        for begin_row in range(0, len(rows), 256):
            check(); end = min(begin_row+256, len(rows))
            placed, report = insert(raw, nn[begin_row:end], cos[begin_row:end], mode='standard', query_parallel=parallel, check=check)
            assert report['fixed_reference_unchanged']; rawquery[begin_row:end] = placed
            proposed = (a['scale']*placed.astype(np.float64) @ np.asarray(a['rotation'])+a['offset']).astype(np.float32)
            points[begin_row:end], cap = totalcap(base[rows[begin_row:end]], proposed); clipped += int(cap.sum())
            if begin_row == 0:
                replay, _ = insert(raw, nn[[0, end-1]], cos[[0, end-1]], mode='standard', query_parallel=parallel, check=check)
                np.testing.assert_array_equal(replay, placed[[0, -1]])
                for j in [0, end-1]: np.testing.assert_array_equal(wrapper_single(raw, nn[j:j+1], cos[j:j+1])[0], placed[j])
                np.testing.assert_allclose(scalar_cap(base[rows[:end]], proposed), points[:end], atol=2e-6, rtol=1e-7)
        assert sha(fit/'local.f32.npy') == before
        if w in PILOT_WINDOWS:
            verified(PILOT/key)
            for name, array in [('raw-query.f32.npy', rawquery), ('coordinates.f32.npy', points), ('map-rows.u32.npy', rows)]:
                np.testing.assert_array_equal(array, np.load(PILOT/key/name))
        for name, array in [('raw-query.f32.npy', rawquery), ('coordinates.f32.npy', points), ('map-rows.u32.npy', rows)]: np.save(folder/name, array)
        record = {'status': 'complete', 'utc': now(), 'dimension': 3, 'window': w, 'rows': len(rows), 'seconds': time.monotonic()-start,
                  'batch_replay_and_public_single_query_bitexact': True, 'fixed_reference_unchanged': True,
                  'query_parallel': parallel, 'pilot_full_coordinate_replay_bitexact': w in PILOT_WINDOWS,
                  'native_cap5_active': clipped, 'alignment': a, 'search_receipt_sha256': sha(search/'complete.json'),
                  'fit_receipt_sha256': sha(fit/'complete.json'), 'files': {p.name: sha(p) for p in folder.glob('*.npy')}}
        write(folder/'complete.json', record); return record


def run():
    queued = time.monotonic(); wait(FITS); wait(SEARCH); wait(PILOT); terminal = wait(CANARY, success=False)
    begin(OUT, 'insert'); start = time.monotonic()
    for name, digest in read(VENDOR/'manifest.json').items(): checked(VENDOR/name, digest)
    parallel = False
    if terminal['status'] == 'complete':
        checked(CANARY/'summary.json', terminal['summary_sha256']); rec = read(CANARY/'summary.json')
        assert rec['qualification_passed'] and rec['full_replay']['all_local_and85mixture_coordinate_bytes_identical']
        for name, digest in rec['files'].items(): checked(CANARY/name, digest)
        checked(CANARY/'local-geometry.f32.npy', rec['full_replay']['original_local_map_sha256'])
        checked(CANARY/'selected085.f32.npy', rec['full_replay']['original_mixture_map_sha256']); parallel = True
    write(OUT/'backend.json', {'utc': now(), 'query_parallel': parallel, 'threads_per_worker': 4 if parallel else 1,
          'workers': 1 if parallel else 3, 'canary_terminal_sha256': sha(CANARY/'terminal.json'),
          'scientific_recipe_unchanged': True, 'all_eight_pilot_maps_must_reproduce_bitexact': True})
    records = []
    if parallel:
        for w in range(128):
            records.append(one((w, True)))
            write(OUT/'progress.json', {'status': 'placing_full3D', 'utc': now(), 'completed_windows': len(records), 'total_windows': 128})
    else:
        with ProcessPoolExecutor(max_workers=3, mp_context=mp.get_context('spawn')) as pool:
            futures = [pool.submit(one, (w, False)) for w in range(128)]
            for future in as_completed(futures):
                records.append(future.result())
                write(OUT/'progress.json', {'status': 'placing_full3D', 'utc': now(), 'completed_windows': len(records), 'total_windows': 128})
    base = np.load(C/'density-300k-v1/maps/2m-constant-3d-300000/coordinates.f32.npy')
    incumbent = np.load(C/'affine-partial-tsne-v1/maps/3d-i00010/coordinates.f32.npy')
    local = np.empty_like(base); seen = np.zeros(len(base), np.uint8)
    for w in range(128):
        folder = OUT/f'3d-w{w:03d}'; verified(folder); rows = np.load(folder/'map-rows.u32.npy')
        local[rows] = np.load(folder/'coordinates.f32.npy'); seen[rows] += 1
    assert np.all(seen == 1)
    weight = .85; proposed = ((1-weight)*incumbent.astype(np.float64)+weight*local.astype(np.float64)).astype(np.float32)
    blend, cap = totalcap(base, proposed); maps = {}
    for case, points in [('local100', local), ('selected085', blend)]:
        assert points.shape == (2005000, 3) and np.isfinite(points).all() and np.linalg.norm(points.astype(np.float64)-base, axis=1).max() <= 5
        folder = OUT/'maps'/case; folder.mkdir(parents=True); np.save(folder/'coordinates.f32.npy', points)
        rec = {'status': 'complete', 'utc': now(), 'dimension': 3, 'kind': case, 'coordinate_sha256': sha(folder/'coordinates.f32.npy'),
               'route_sha256': sha(SEARCH/'geometry-route.i16.npy'), 'all2005000_rows_covered_once': True,
               'same_rule_for_references_and_queries': True, 'candidate_quality_computed': False, 'new_confirmation_used': False, 'final_test_queries_used': False}
        write(folder/'complete.json', rec); maps[case] = rec
    write(OUT/'summary.json', {'status': 'complete', 'utc': now(), 'seconds': time.monotonic()-queued, 'active_seconds': time.monotonic()-start,
          'regions': sorted(records, key=lambda r: r['window']), 'maps': maps, 'windows': 128, 'query_parallel': parallel,
          'all_eight_pilot_maps_reproduced_bitexact': True, 'search_summary_sha256': sha(SEARCH/'summary.json'),
          'fit_summary_sha256': sha(FITS/'summary.json'), 'protocol_sha256': PROTOCOL_SHA,
          'candidate_quality_computed': False, 'new_confirmation_used': False, 'final_test_queries_used': False})


if __name__ == '__main__':
    with threadpool_limits(limits=1): run()
