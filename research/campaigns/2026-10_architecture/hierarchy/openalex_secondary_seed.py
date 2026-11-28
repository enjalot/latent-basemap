"""One prespecified second fit seed, with unchanged graph and query rules."""
import gc
import os
import sys
import time
import numba
import numpy as np
from threadpoolctl import threadpool_limits
from hierarchy_common import H, C, read, write, now, sha, checked, guard
import openalex_4m_window_pilot as fit
from umap_frozen_transform import insert, wrapper_single, VENDOR
sys.path.insert(0, str(C/'affine-totalcap-3d200-code-v1'))
from totalcap import totalcap, scalar_cap

OUT = H/'openalex-secondary-seed-v1'
SEARCH = H/'openalex-local-search-v1'
ROUTES = H/'openalex-local-routes-v1'
ORIGINAL = H/'openalex-4m-full-fit-v1'
NATIVE = C/'density-300k-v1/maps/2m-constant-2d-300000/coordinates.f32.npy'
INCUMBENT = C/'partial-dose-extension-v1/maps/2d-i00100/coordinates.f32.npy'
original_parameters = fit.parameters


def check(): guard(float(os.environ['HIERARCHY_STUDY_DEADLINE']))


def secondary_parameters(d, w, initial):
    kwargs = original_parameters(d, w, initial)
    kwargs['random_state'] = 2026101962+2*128+w
    return kwargs


def place_window(w, route, base, record):
    start = time.monotonic(); numba.set_num_threads(1); key = f'2d-w{w:03d}'
    source = SEARCH/key; sr = read(source/'complete.json'); assert sr['local_source_search_gate_passed']
    for name, digest in sr['files'].items(): checked(source/name, digest)
    assert record['graph_receipt_sha256'] == sr['graph_receipt_sha256']
    rows = np.load(source/'map-rows.u32.npy'); take = np.flatnonzero(route[rows] == w)
    nn = np.load(source/'nearest-local.i32.npy')[take]; cos = np.load(source/'cosine.f64.npy')[take]; rows = rows[take]
    rawpath = OUT/'fits'/key/'local.f32.npy'; raw = np.load(rawpath); before = sha(rawpath); a = record['alignment']
    np.testing.assert_array_equal(a['scale']*raw.astype(np.float64) @ np.asarray(a['rotation'])+a['offset'], np.load(OUT/'fits'/key/'aligned.f64.npy'))
    result = np.empty((len(rows), 2), np.float32); witness = []; clipped = 0
    for begin in range(0, len(rows), 256):
        check(); end = min(begin+256, len(rows)); placed, report = insert(raw, nn[begin:end], cos[begin:end], mode='standard', check=check)
        assert report['fixed_reference_unchanged']
        proposed = (a['scale']*placed.astype(np.float64) @ np.asarray(a['rotation'])+a['offset']).astype(np.float32)
        result[begin:end], active = totalcap(base[rows[begin:end]], proposed); clipped += int(active.sum())
        if begin == 0:
            replay, _ = insert(raw, nn[[0, end-1]], cos[[0, end-1]], mode='standard', check=check)
            np.testing.assert_array_equal(replay, placed[[0, -1]]); witness = placed[[0, -1]].copy()
            if w == 0:
                for j in [0, end-1]: np.testing.assert_array_equal(wrapper_single(raw, nn[j:j+1], cos[j:j+1])[0], placed[j])
            np.testing.assert_allclose(scalar_cap(base[rows[:end]], proposed), result[:end], atol=2e-6, rtol=1e-7)
    assert sha(rawpath) == before and len(rows) and np.isfinite(result).all()
    assert np.linalg.norm(result.astype(np.float64)-base[rows], axis=1).max() <= 5
    folder = OUT/'placements'/key; folder.mkdir(parents=True)
    for name, array in [('map-rows.u32.npy', rows), ('coordinates.f32.npy', result), ('batch-witness-local.f32.npy', witness)]: np.save(folder/name, array)
    rec = {'status': 'complete', 'utc': now(), 'window': w, 'dimension': 2, 'rows': len(rows),
           'seconds': time.monotonic()-start, 'seed': 2026101962+2*128+w,
           'search_receipt_sha256': sha(source/'complete.json'), 'fit_receipt_sha256': sha(OUT/'fits'/key/'complete.json'),
           'fixed_reference_unchanged': True, 'first_batch_replay_bitexact': True,
           'public_single_query_replay_bitexact': w == 0, 'native_cap5_active': clipped,
           'alignment': a, 'files': {p.name: sha(p) for p in folder.glob('*.npy')},
           'confirmation_quality_opened': False, 'final_test_queries_used': False}
    write(folder/'complete.json', rec); return rec


def run():
    start = time.monotonic(); plan = read(H/'openalex-secondary-seed-execution-v1.json'); write(OUT/'contract.json', plan)
    prerequisite = H/'openalex-confirmation-audit-v1'
    while not (prerequisite/'terminal.json').exists(): check(); time.sleep(5)
    assert read(prerequisite/'terminal.json')['status'] == 'complete'
    for path, digest in plan['input_sha256'].items(): check(); checked(path, digest)
    for name, digest in read(VENDOR/'manifest.json').items(): checked(VENDOR/name, digest)
    route_record = read(ROUTES/'summary.json')
    for name, digest in route_record['files'].items(): checked(ROUTES/name, digest)
    route = np.load(ROUTES/'geometry-route.i16.npy'); assert route.shape == (2005000,)
    base = np.load(NATIVE, mmap_mode='r'); incumbent = np.load(INCUMBENT, mmap_mode='r')
    fit.GRAPHS = H/'openalex-4m-window-graphs-full2d-v1'
    fit.OUT = OUT/'qualification'; fit.OUT.mkdir(); numba.set_num_threads(4)
    control = fit.one((2, 0))
    for name in ['local.f32.npy', 'aligned.f64.npy']:
        expected = read(ORIGINAL/'2d-w000/complete.json')['files'][name]; checked(ORIGINAL/'2d-w000'/name, expected)
        np.testing.assert_array_equal(np.load(fit.OUT/'2d-w000'/name), np.load(ORIGINAL/'2d-w000'/name))
    write(OUT/'qualification.json', {'status': 'passed', 'utc': now(), 'old_seed_actual94118_row_200epoch_replay_bitexact': True,
          'raw_and_aligned_maps_bitexact': True, 'original_receipt_sha256': sha(ORIGINAL/'2d-w000/complete.json'),
          'replay_receipt_sha256': sha(fit.OUT/'2d-w000/complete.json')})
    fit.OUT = OUT/'fits'; fit.OUT.mkdir(); fit.parameters = secondary_parameters
    maps = {}
    for case in ['local', 'selected085']:
        folder = OUT/'maps'/case; folder.mkdir(parents=True)
        maps[case] = np.lib.format.open_memmap(folder/'coordinates.f32.npy', mode='w+', dtype=np.float32, shape=(2005000, 2))
    seen = np.zeros(len(route), np.uint8); records = []
    for w in range(128):
        check(); numba.set_num_threads(4)
        write(OUT/'progress.json', {'status': 'fitting_secondary_seed', 'utc': now(), 'window': w, 'completed_windows': len(records), 'total_windows': 128})
        fitted = fit.one((2, w)); placed = place_window(w, route, base, fitted)
        folder = OUT/'placements'/f'2d-w{w:03d}'; rows = np.load(folder/'map-rows.u32.npy'); local = np.load(folder/'coordinates.f32.npy')
        weight = .85; proposed = ((1-weight)*incumbent[rows].astype(np.float64)+weight*local.astype(np.float64)).astype(np.float32)
        candidate, active = totalcap(base[rows], proposed)
        maps['local'][rows] = local; maps['selected085'][rows] = candidate; seen[rows] += 1
        records.append({'window': w, 'seed': 2026101962+2*128+w, 'fit_seconds': fitted['fit_seconds'], 'placement_seconds': placed['seconds'],
                        'fit_receipt_sha256': sha(OUT/'fits'/f'2d-w{w:03d}'/'complete.json'),
                        'placement_receipt_sha256': sha(folder/'complete.json'), 'blend_cap_active': int(active.sum())})
        write(OUT/'progress.json', {'status': 'secondary_seed_windows_placed', 'utc': now(), 'completed_windows': len(records), 'total_windows': 128,
              'seconds': time.monotonic()-start}); gc.collect()
    assert np.all(seen == 1); map_records = {}
    for case, points in maps.items():
        assert np.isfinite(points).all() and np.linalg.norm(points.astype(np.float64)-base, axis=1).max() <= 5
        points.flush(); folder = OUT/'maps'/case
        rec = {'status': 'complete', 'utc': now(), 'dimension': 2, 'kind': case, 'coordinate_sha256': sha(folder/'coordinates.f32.npy'),
               'route_sha256': sha(ROUTES/'geometry-route.i16.npy'), 'all2005000_rows_covered_once': True,
               'seed_recipe': '2026101962+2*128+window', 'only_fit_seed_changed': True,
               'confirmation_quality_opened': False, 'final_test_queries_used': False}
        write(folder/'complete.json', rec); map_records[case] = rec
    write(OUT/'summary.json', {'status': 'complete', 'utc': now(), 'seconds': time.monotonic()-start,
          'regions': records, 'maps': map_records, 'actual_old_seed_fit_replay_bitexact': True,
          'confirmation_quality_opened': False, 'final_test_queries_used': False, 'production_promotion': False,
          'scope': 'One prespecified secondary fit seed, same128sourcegraphs,strong4Mparent,200epochs/nsr60,similarity,geometryrouting,UMAP-SGDqueryplacement and85%mixture. Maps contain fixed2Mrefs+old5Kdevelopment only. No newconfirmation query map or quality.'})


if __name__ == '__main__':
    with threadpool_limits(limits=4): run()
