"""Matched local UMAP insertion for two frozen routes, with no query fitting."""
from concurrent.futures import ProcessPoolExecutor, as_completed
import multiprocessing as mp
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

OUT = H/'openalex-local-insert-v1'
SEARCH = H/'openalex-local-search-v1'
FITS = H/'openalex-4m-full-fit-v1'
ROUTES = H/'openalex-local-routes-v1'
NATIVE = C/'density-300k-v1/maps/2m-constant-2d-300000/coordinates.f32.npy'


def check():
    guard(float(os.environ['HIERARCHY_STUDY_DEADLINE']))


def region(w):
    numba.set_num_threads(1)
    with threadpool_limits(limits=2): return region_impl(w)


def region_impl(w):
    started = time.monotonic(); key = f'2d-w{w:03d}'; search = SEARCH/key
    while not (search/'complete.json').exists():
        check()
        if (SEARCH/'terminal.json').exists(): assert read(SEARCH/'terminal.json')['status'] == 'complete'
        time.sleep(5)
    check(); sr = read(search/'complete.json'); assert sr['local_source_search_gate_passed']
    for name, digest in sr['files'].items(): checked(search/name, digest)
    fit = FITS/key; fr = read(fit/'complete.json')
    assert fr['graph_receipt_sha256'] == sr['graph_receipt_sha256']
    for name, digest in fr['files'].items(): checked(fit/name, digest)
    folder = OUT/key; folder.mkdir(); raw = np.load(fit/'local.f32.npy'); a = fr['alignment']
    reference_hash = sha(fit/'local.f32.npy')
    aligned = a['scale']*raw.astype(np.float64) @ np.asarray(a['rotation'])+a['offset']
    np.testing.assert_array_equal(aligned, np.load(fit/'aligned.f64.npy'))
    rows = np.load(search/'map-rows.u32.npy'); nn = np.load(search/'nearest-local.i32.npy'); cos = np.load(search/'cosine.f64.npy')
    base = np.load(NATIVE, mmap_mode='r'); result = np.empty((len(rows), 2), np.float32); clipped = 0
    witness_raw = None
    for begin in range(0, len(rows), 256):
        check(); end = min(begin+256, len(rows))
        points, report = insert(raw, nn[begin:end], cos[begin:end], mode='standard', check=check)
        assert report['fixed_reference_unchanged']
        proposed = (a['scale']*points.astype(np.float64) @ np.asarray(a['rotation'])+a['offset']).astype(np.float32)
        result[begin:end], active = totalcap(base[rows[begin:end]], proposed); clipped += int(active.sum())
        if begin == 0:
            replay, _ = insert(raw, nn[[0, end-1]], cos[[0, end-1]], mode='standard', check=check)
            np.testing.assert_array_equal(replay, points[[0, -1]])
            if w == 0:
                for i in [0, end-1]:
                    control = wrapper_single(raw, nn[i:i+1], cos[i:i+1])
                    np.testing.assert_array_equal(control[0], points[i])
            np.testing.assert_allclose(scalar_cap(base[rows[:end]], proposed), result[:end], atol=2e-6, rtol=1e-7)
            witness_raw = points[[0, -1]].copy()
    assert sha(fit/'local.f32.npy') == reference_hash and np.isfinite(result).all()
    assert np.linalg.norm(result.astype(np.float64)-base[rows], axis=1).max() <= 5.
    np.save(folder/'coordinates.f32.npy', result); np.save(folder/'batch-witness-local.f32.npy', witness_raw)
    record = {'status': 'complete', 'utc': now(), 'window': w, 'dimension': 2, 'rows': len(rows),
              'seconds': time.monotonic()-started, 'clipped_to_native_cap5': clipped,
              'batch_independent_replay_bitexact': True, 'public_single_query_replay_bitexact': w == 0,
              'fixed_reference_unchanged': True, 'fixed_reference_file_sha256': reference_hash,
              'alignment': a, 'search_receipt_sha256': sha(search/'complete.json'),
              'fit_receipt_sha256': sha(fit/'complete.json'), 'files': {p.name: sha(p) for p in folder.glob('*.npy')},
              'candidate_quality_computed': False, 'final_test_queries_used': False}
    write(folder/'complete.json', record); return record


def assemble():
    rr = read(ROUTES/'summary.json')
    for name, digest in rr['files'].items(): checked(ROUTES/name, digest)
    result = {}
    for case, route_name in [('geometry', 'geometry-route.i16.npy'), ('sourcevote', 'source-vote-route.i16.npy')]:
        route = np.load(ROUTES/route_name); counts = np.zeros(len(route), np.uint8)
        folder = OUT/'maps'/case; folder.mkdir(parents=True)
        points = np.lib.format.open_memmap(folder/'coordinates.f32.npy', mode='w+', dtype=np.float32, shape=(len(route), 2))
        for w in range(128):
            check(); key = f'2d-w{w:03d}'; record = read(OUT/key/'complete.json')
            checked(OUT/key/'coordinates.f32.npy', record['files']['coordinates.f32.npy'])
            rows = np.load(SEARCH/key/'map-rows.u32.npy'); coords = np.load(OUT/key/'coordinates.f32.npy')
            take = route[rows] == w; points[rows[take]] = coords[take]; counts[rows[take]] += 1
        np.testing.assert_array_equal(counts, np.ones(len(route), np.uint8))
        points.flush(); del points
        record = {'status': 'complete', 'utc': now(), 'case': case, 'all2005000_rows_covered_once': True,
                  'coordinate_sha256': sha(folder/'coordinates.f32.npy'), 'route_sha256': sha(ROUTES/route_name),
                  'fit': 'Coherent4Msupport128locallyfittedwindows;qualifiedsourcequeryneighbors',
                  'insertion': 'QualifiedstandardUMAPSGD100epochs/nsr60/seed42,rawlocalfitframe,retainedsimilarity,finalnativecap5',
                  'query_refitting': False, 'final_test_queries_used': False}
        write(folder/'complete.json', record); result[case] = record
    return result


def run():
    started = time.monotonic(); plan = read(H/'openalex-local-insert-intent-v1.json'); write(OUT/'contract.json', plan)
    for path, digest in plan['input_sha256'].items(): checked(path, digest)
    for name, digest in read(VENDOR/'manifest.json').items(): checked(VENDOR/name, digest)
    records = []
    with ProcessPoolExecutor(max_workers=3, mp_context=mp.get_context('spawn')) as pool:
        futures = [pool.submit(region, w) for w in range(128)]
        for future in as_completed(futures):
            records.append(future.result())
            write(OUT/'progress.json', {'status': 'inserting_local_queries', 'utc': now(),
                  'completed_windows': len(records), 'total_windows': 128, 'seconds': time.monotonic()-started})
    while not (SEARCH/'terminal.json').exists(): check(); time.sleep(5)
    assert read(SEARCH/'terminal.json')['status'] == 'complete' and read(SEARCH/'summary.json')['all_searches_qualified']
    maps = assemble()
    write(OUT/'summary.json', {'status': 'complete', 'utc': now(), 'seconds': time.monotonic()-started,
          'regions': sorted(records, key=lambda r: r['window']), 'maps': maps,
          'search_summary_sha256': sha(SEARCH/'summary.json'), 'candidate_quality_computed': False,
          'final_test_queries_used': False, 'production_promotion': False,
          'scope': 'Two prespecified2Dstaticrouting maps, same2Mreferences/5Kdevelopment;newqualifiedlocalUMAPinsertion matchinglocalfitobjective. No heldout score computed here.'})


if __name__ == '__main__':
    numba.set_num_threads(1)
    with threadpool_limits(limits=2): run()
