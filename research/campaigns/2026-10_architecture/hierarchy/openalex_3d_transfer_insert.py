"""Unchanged UMAP insertion in eight retained3D windows, incumbent elsewhere."""
import os
import sys
import time
import numba
import numpy as np
from threadpoolctl import threadpool_limits
from hierarchy_common import H, C, read, write, now, sha, checked, guard
from umap_frozen_transform import insert, wrapper_single, VENDOR
sys.path.insert(0, str(C/'affine-totalcap-3d200-code-v1'))
from totalcap import totalcap, scalar_cap

OUT = H/'openalex-3d-transfer-insert-v1'
SEARCH = H/'openalex-3d-transfer-search-v1'
FITS = H/'openalex-4m-window-pilot-v1'
WINDOWS = list(range(0, 128, 16))


def check(): guard(float(os.environ['HIERARCHY_STUDY_DEADLINE']))


def run():
    start = time.monotonic(); plan = read(H/'openalex-3d-transfer-insert-intent-v1.json'); write(OUT/'contract.json', plan)
    while not (SEARCH/'terminal.json').exists(): check(); time.sleep(5)
    assert read(SEARCH/'terminal.json')['status'] == 'complete'
    for path, digest in plan['input_sha256'].items(): checked(path, digest)
    for name, digest in read(VENDOR/'manifest.json').items(): checked(VENDOR/name, digest)
    sr = read(SEARCH/'summary.json'); assert sr['all_searches_qualified'] and sr['windows'] == WINDOWS
    for name, digest in sr['files'].items(): checked(SEARCH/name, digest)
    route = np.load(SEARCH/'geometry-route.i16.npy'); active = np.isin(route, WINDOWS)
    base = np.load(C/'density-300k-v1/maps/2m-constant-3d-300000/coordinates.f32.npy')
    incumbent = np.load(C/'affine-partial-tsne-v1/maps/3d-i00010/coordinates.f32.npy')
    assert incumbent.shape == base.shape == (2005000, 3)
    local = incumbent.copy(); seen = np.zeros(len(base), np.uint8); records = []
    for w in WINDOWS:
        check(); key = f'3d-w{w:03d}'; folder = OUT/key; folder.mkdir(); search = SEARCH/key; fit = FITS/key
        searchrecord = read(search/'complete.json'); fitrecord = read(fit/'complete.json')
        assert searchrecord['local_source_search_gate_passed'] and searchrecord['graph_receipt_sha256'] == fitrecord['graph_receipt_sha256']
        for root, rec in [(search, searchrecord), (fit, fitrecord)]:
            for name, digest in rec['files'].items(): checked(root/name, digest)
        raw = np.load(fit/'local.f32.npy'); before = sha(fit/'local.f32.npy'); a = fitrecord['alignment']
        np.testing.assert_array_equal(a['scale']*raw.astype(np.float64) @ np.asarray(a['rotation'])+a['offset'], np.load(fit/'aligned.f64.npy'))
        rows = np.load(search/'map-rows.u32.npy'); np.testing.assert_array_equal(rows, np.flatnonzero(route == w))
        nn = np.load(search/'nearest-local.i32.npy'); cos = np.load(search/'cosine.f64.npy')
        rawquery = np.empty((len(rows), 3), np.float32); points = np.empty_like(rawquery); clipped = 0
        for begin in range(0, len(rows), 256):
            check(); end = min(begin+256, len(rows)); placed, report = insert(raw, nn[begin:end], cos[begin:end], mode='standard', check=check)
            assert report['fixed_reference_unchanged']; rawquery[begin:end] = placed
            proposed = (a['scale']*placed.astype(np.float64) @ np.asarray(a['rotation'])+a['offset']).astype(np.float32)
            points[begin:end], cap = totalcap(base[rows[begin:end]], proposed); clipped += int(cap.sum())
            if begin == 0:
                replay, _ = insert(raw, nn[[0, end-1]], cos[[0, end-1]], mode='standard', check=check)
                np.testing.assert_array_equal(replay, placed[[0, -1]])
                for j in [0, end-1]: np.testing.assert_array_equal(wrapper_single(raw, nn[j:j+1], cos[j:j+1])[0], placed[j])
                np.testing.assert_allclose(scalar_cap(base[rows[:end]], proposed), points[:end], atol=2e-6, rtol=1e-7)
        assert sha(fit/'local.f32.npy') == before
        for name, array in [('raw-query.f32.npy', rawquery), ('coordinates.f32.npy', points), ('map-rows.u32.npy', rows)]: np.save(folder/name, array)
        local[rows] = points; seen[rows] += 1
        record = {'status': 'complete', 'utc': now(), 'dimension': 3, 'window': w, 'rows': len(rows),
                  'batch_replay_and_public_single_query_bitexact': True, 'fixed_reference_unchanged': True,
                  'native_cap5_active': clipped, 'alignment': a, 'search_receipt_sha256': sha(search/'complete.json'),
                  'fit_receipt_sha256': sha(fit/'complete.json'), 'files': {p.name: sha(p) for p in folder.glob('*.npy')}}
        write(folder/'complete.json', record); records.append(record)
        write(OUT/'progress.json', {'status': 'placing3d_transfer_pilot', 'utc': now(), 'completed_windows': len(records), 'total_windows': 8})
    np.testing.assert_array_equal(seen, active.astype(np.uint8)); np.testing.assert_array_equal(local[~active], incumbent[~active])
    weight = .85; proposed = ((1-weight)*incumbent.astype(np.float64)+weight*local.astype(np.float64)).astype(np.float32)
    blend, cap = totalcap(base, proposed); np.testing.assert_array_equal(blend[~active], incumbent[~active])
    maps = {}
    for case, points in [('local100', local), ('selected085', blend)]:
        assert np.isfinite(points).all() and np.linalg.norm(points.astype(np.float64)-base, axis=1).max() <= 5
        folder = OUT/'maps'/case; folder.mkdir(parents=True); np.save(folder/'coordinates.f32.npy', points)
        record = {'status': 'complete', 'utc': now(), 'dimension': 3, 'kind': case,
                  'coordinate_sha256': sha(folder/'coordinates.f32.npy'), 'route_sha256': sha(SEARCH/'geometry-route.i16.npy'),
                  'active_windows': WINDOWS, 'outside_selected_windows_incumbent_bitexact': True,
                  'same_rule_for_references_and_queries': True, 'candidate_quality_computed': False,
                  'new_confirmation_used': False, 'final_test_queries_used': False}
        write(folder/'complete.json', record); maps[case] = record
    write(OUT/'summary.json', {'status': 'complete', 'utc': now(), 'seconds': time.monotonic()-start,
          'regions': records, 'maps': maps, 'active_windows': WINDOWS, 'active_map_rows': int(active.sum()),
          'pilot_query_count': sr['pilot_query_count'], 'search_summary_sha256': sha(SEARCH/'summary.json'),
          'candidate_quality_computed': False, 'new_confirmation_used': False, 'final_test_queries_used': False,
          'scope': 'Partial3D mechanism pilot: fixed8coherent windows use localUMAP-SGD100/nsr60/seed42 andretainedsimilarity; oldincumbentelsewhere.85%localblend is primary, purelocal descriptive. No new fitting, no freshconfirmation, no full3Dclaim.'})


if __name__ == '__main__':
    numba.set_num_threads(1)
    with threadpool_limits(limits=4): run()
