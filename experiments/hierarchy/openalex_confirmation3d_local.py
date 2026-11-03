"""Replay each frozen local insertion rule, then place and mix new queries."""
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

OUT = H/'openalex-confirmation3d-local-v3'
SEARCH = H/'openalex-confirmation3d-search-v3'
PARENT = H/'openalex-confirmation3d-incumbent-v3'
FITS = H/'openalex-full3d-fits-v1'
NATIVE = H/'openalex-confirmation3d-native-v3'


def check(): guard(float(os.environ['HIERARCHY_STUDY_DEADLINE']))


def aligned(points, a): return a['scale']*points.astype(np.float64) @ np.asarray(a['rotation'])+a['offset']


def mix(incumbent, local, base):
    weight = .85; proposed = ((1-weight)*incumbent.astype(np.float64)+weight*local.astype(np.float64)).astype(np.float32)
    return totalcap(base, proposed)[0]


def run():
    from openalex_confirmation3d_common import gate
    if not gate(OUT, 'local'): return
    start = time.monotonic(); plan = read(H/'openalex-confirmation3d-local-intent-v3.json'); write(OUT/'contract.json', plan)
    # Four-CPU OpenAlex stages run sequentially beside the MONET reservations.
    while not (PARENT/'terminal.json').exists(): check(); time.sleep(5)
    assert read(PARENT/'terminal.json')['status'] == 'complete'
    for path, digest in plan['input_sha256'].items(): checked(path, digest)
    for name, digest in read(VENDOR/'manifest.json').items(): checked(VENDOR/name, digest)
    for folder in [PARENT, NATIVE]:
        for name, digest in read(folder/'summary.json')['files'].items(): checked(folder/name, digest)
    assert read(SEARCH/'summary.json')['all_searches_qualified']
    route = np.load(SEARCH/'geometry-route.i16.npy'); checked(SEARCH/'geometry-route.i16.npy', read(SEARCH/'summary.json')['geometry_route_sha256'])
    base = np.load(NATIVE/'native-3d.f32.npy'); assert base.shape == (5000, 3)
    oldnative = np.load(C/'density-300k-v1/maps/2m-constant-3d-300000/coordinates.f32.npy', mmap_mode='r')
    oldincumbent = np.load(C/'affine-partial-tsne-v1/maps/3d-i00010/coordinates.f32.npy', mmap_mode='r')
    oldlocal = np.load(H/'openalex-full3d-insert-v2/maps/local100/coordinates.f32.npy', mmap_mode='r')
    oldcandidate = np.load(H/'openalex-full3d-insert-v2/maps/selected085/coordinates.f32.npy', mmap_mode='r')
    np.testing.assert_array_equal(mix(oldincumbent, oldlocal, oldnative), oldcandidate)
    result = np.empty_like(base); seen = np.zeros(len(base), np.uint8); records = []; public_checked = False
    for w in range(128):
        check(); key = f'3d-w{w:03d}'; search = SEARCH/key; sr = read(search/'complete.json'); assert sr['gate_passed']
        for name, digest in sr['files'].items(): checked(search/name, digest)
        fit = FITS/key; fr = read(fit/'complete.json'); assert fr['graph_receipt_sha256'] == sr['graph_receipt_sha256']
        for name, digest in fr['files'].items(): checked(fit/name, digest)
        raw = np.load(fit/'local.f32.npy'); a = fr['alignment']; np.testing.assert_array_equal(aligned(raw, a), np.load(fit/'aligned.f64.npy'))
        oldsearch = H/'openalex-full3d-search-v2'/key; oldinsert = H/'openalex-full3d-insert-v2'/key
        for folder in [oldsearch, oldinsert]:
            for name, digest in read(folder/'complete.json')['files'].items(): checked(folder/name, digest)
        oldrows = np.load(oldsearch/'map-rows.u32.npy'); witness = np.array([0, len(oldrows)-1])
        oldnn = np.load(oldsearch/'nearest-local.i32.npy', mmap_mode='r')[witness]
        oldcos = np.load(oldsearch/'cosine.f64.npy', mmap_mode='r')[witness]
        cold, cold_report = insert(raw, oldnn, oldcos, mode='standard', check=check)
        coldcoords, _ = totalcap(oldnative[oldrows[witness]], aligned(cold, a).astype(np.float32))
        np.testing.assert_array_equal(coldcoords, np.load(oldinsert/'coordinates.f32.npy', mmap_mode='r')[witness])
        assert cold_report['fixed_reference_unchanged']
        rows = np.load(search/'query-rows.u32.npy'); assert np.all(route[rows] == w)
        nn = np.load(search/'nearest-local.i32.npy'); cos = np.load(search/'cosine.f64.npy')
        coordinates = np.empty((len(rows), 3), np.float32); rawquery = np.empty_like(coordinates); clipped = 0; public_here = False
        for begin in range(0, len(rows), 256):
            check(); end = min(begin+256, len(rows)); placed, report = insert(raw, nn[begin:end], cos[begin:end], mode='standard', check=check)
            assert report['fixed_reference_unchanged']; rawquery[begin:end] = placed
            proposed = aligned(placed, a).astype(np.float32); coordinates[begin:end], active = totalcap(base[rows[begin:end]], proposed); clipped += int(active.sum())
            np.testing.assert_allclose(scalar_cap(base[rows[begin:end]], proposed), coordinates[begin:end], atol=2e-6, rtol=1e-7)
            replay_rows = [begin, end-1]; replay, _ = insert(raw, nn[replay_rows], cos[replay_rows], mode='standard', check=check)
            np.testing.assert_array_equal(replay, placed[[0, -1]])
            if not public_checked:
                for local in [0, len(placed)-1]:
                    control = wrapper_single(raw, nn[begin+local:begin+local+1], cos[begin+local:begin+local+1])
                    np.testing.assert_array_equal(control[0], placed[local])
                public_checked = True; public_here = True
        result[rows] = coordinates; seen[rows] += 1
        folder = OUT/key; folder.mkdir(); np.save(folder/'raw-query.f32.npy', rawquery); np.save(folder/'coordinates.f32.npy', coordinates)
        assert sha(fit/'local.f32.npy') == fr['files']['local.f32.npy']
        record = {'status': 'complete', 'utc': now(), 'window': w, 'dimension': 3, 'queries': len(rows),
                  'cold_two_old_rows_bitexact': True, 'batch_replay_bitexact': True, 'public_single_query_bitexact': public_here,
                  'fixed_reference_unchanged': True, 'clipped_to_native_cap5': clipped,
                  'search_receipt_sha256': sha(search/'complete.json'), 'fit_receipt_sha256': sha(fit/'complete.json'),
                  'old_insertion_receipt_sha256': sha(oldinsert/'complete.json'), 'alignment': a,
                  'files': {p.name: sha(p) for p in folder.glob('*.npy')}, 'confirmation_quality_opened': False}
        write(folder/'complete.json', record); records.append(record)
        write(OUT/'progress.json', {'status': 'replaying_and_placing_frozen_local_queries', 'utc': now(), 'completed_windows': len(records), 'total_windows': 128})
    assert public_checked and np.all(seen == 1) and np.isfinite(result).all()
    assert np.linalg.norm(result.astype(np.float64)-base, axis=1).max() <= 5
    incumbent = np.load(PARENT/'selected-3d.f32.npy'); candidate = mix(incumbent, result, base)
    proposed = ((1-.85)*incumbent.astype(np.float64)+.85*result.astype(np.float64)).astype(np.float32)
    np.testing.assert_allclose(scalar_cap(base, proposed), candidate, atol=2e-6, rtol=1e-7)
    assert np.linalg.norm(candidate.astype(np.float64)-base, axis=1).max() <= 5
    np.save(OUT/'local-3d.f32.npy', result); np.save(OUT/'selected085-3d.f32.npy', candidate)
    write(OUT/'summary.json', {'status': 'complete', 'utc': now(), 'seconds': time.monotonic()-start, 'dimension': 3,
          'queries': 5000, 'all2005000_old_candidate_rows_replay_bitexact': True, 'all128_old_local_rules_replay_bitexact': True,
          'all_new_queries_assigned_once': True, 'public_single_query_replay_bitexact': True,
          'regions': records, 'files': {p.name: sha(p) for p in OUT.glob('*.npy')},
          'incumbent_summary_sha256': sha(PARENT/'summary.json'), 'search_summary_sha256': sha(SEARCH/'summary.json'),
          'selection_receipt_sha256': sha(H/'openalex-confirmation3d-selection-v1.json'), 'confirmation_quality_opened': False,
          'final_test_queries_used': False, 'scope': 'Frozen85%local/15%incumbent recipe placed on new queries after exact old-map and kernel replays; no confirmation map score computed.'})


if __name__ == '__main__':
    numba.set_num_threads(1)
    with threadpool_limits(limits=4): run()
