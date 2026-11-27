"""Require exact query-parallel insertion, then replay the entire primary2D map."""
import os
import sys
import time
import numba
import numpy as np
from threadpoolctl import threadpool_limits
from hierarchy_common import H, C, read, write, now, sha, checked, guard
from umap_frozen_transform import insert, wrapper_single, VENDOR
sys.path.insert(0, str(C/'affine-totalcap-3d200-code-v1'))
from totalcap import totalcap

OUT = H/'openalex-parallel-insert-canary-v1'


def check(): guard(float(os.environ['HIERARCHY_STUDY_DEADLINE']))


def compare_context(name, reference, nearest, cosine):
    results = []; numba.set_num_threads(1)
    # Separate compilation from timed steady-state measurements for both paths.
    insert(reference, nearest[:2], cosine[:2], check=check)
    insert(reference, nearest[:2], cosine[:2], query_parallel=True, check=check)
    tick = time.monotonic(); baseline, original = insert(reference, nearest, cosine, check=check)
    elapsed = time.monotonic()-tick
    for threads in [1, 2, 4]:
        numba.set_num_threads(threads); times = []
        for repetition in range(2):
            tick = time.monotonic(); result, report = insert(reference, nearest, cosine, query_parallel=True, check=check)
            times.append(time.monotonic()-tick)
            np.testing.assert_array_equal(result.view(np.uint32), baseline.view(np.uint32))
            for key in ['initial', 'head', 'tail', 'epochs_per_sample']: np.testing.assert_array_equal(report[key], original[key])
            assert report['fixed_reference_unchanged'] and report['fixed_reference_sha256'] == original['fixed_reference_sha256']
        results.append({'threads': threads, 'seconds': times, 'all_coordinates_and_initial_schedules_bitexact': True})
    permutation = np.random.default_rng(2026101966).permutation(len(nearest))
    reordered, _ = insert(reference, nearest[permutation], cosine[permutation], query_parallel=True, check=check)
    np.testing.assert_array_equal(reordered, baseline[permutation])
    replay, _ = insert(reference, nearest[[0, -1]], cosine[[0, -1]], query_parallel=True, check=check)
    np.testing.assert_array_equal(replay, baseline[[0, -1]])
    for row in [0, len(nearest)-1]: np.testing.assert_array_equal(wrapper_single(reference, nearest[row:row+1], cosine[row:row+1])[0], baseline[row])
    folder = OUT/name; folder.mkdir(); np.save(folder/'serial.f32.npy', baseline); np.save(folder/'parallel.f32.npy', result)
    record = {'status': 'complete', 'utc': now(), 'name': name, 'rows': len(nearest), 'reference_rows': len(reference),
              'dimension': reference.shape[1], 'serial_seconds': elapsed, 'parallel': results,
              'permutation_and_batch_replays_bitexact': True, 'public_single_query_bitexact': True,
              'files': {p.name: sha(p) for p in folder.glob('*.npy')}}
    write(folder/'complete.json', record); return record


def contexts():
    result = []
    for d in [2, 3]:
        key = f'{d}d-w000'
        search = H/('openalex-local-search-v1' if d == 2 else 'openalex-3d-transfer-search-v1')/key
        fit = H/('openalex-4m-full-fit-v1' if d == 2 else 'openalex-4m-window-pilot-v1')/key
        for folder in [search, fit]:
            for name, digest in read(folder/'complete.json')['files'].items(): checked(folder/name, digest)
        nn = np.load(search/'nearest-local.i32.npy'); cos = np.load(search/'cosine.f64.npy')
        chosen = np.sort(np.random.default_rng(2026101966+d).choice(len(nn), min(1024, len(nn)), replace=False))
        result.append((f'openalex-{d}d', np.load(fit/'local.f32.npy'), nn[chosen], cos[chosen]))
    for d in [2, 3]:
        key = f'{d}d-w00'; graph = H/'monet-scale-graphs1m-v1'/key; fit = H/'monet-scale-fits1m-v1'/key
        for folder in [graph, fit]:
            for name, digest in read(folder/'complete.json')['files'].items(): checked(folder/name, digest)
        result.append((f'monet1m-{d}d', np.load(fit/'full_unit-local.f32.npy'), np.load(graph/'development-nearest.i32.npy'), np.load(graph/'development-cosine.f64.npy')))
    for d in [2, 3]:
        rng = np.random.default_rng(2026101968+d); ref = rng.normal(size=(128, d)).astype(np.float32); ref[1:4] = ref[0]
        nn = np.tile(np.arange(30, dtype=np.int32), (64, 1)); cos = np.tile(np.linspace(1., .8, 30), (64, 1)); cos[:, :4] = 1.
        result.append((f'coincident-{d}d', ref, nn, cos))
    return result


def full_replay():
    routefolder = H/'openalex-local-routes-v1'; sr = read(routefolder/'summary.json')
    for name, digest in sr['files'].items(): checked(routefolder/name, digest)
    route = np.load(routefolder/'geometry-route.i16.npy'); base = np.load(C/'density-300k-v1/maps/2m-constant-2d-300000/coordinates.f32.npy')
    incumbent = np.load(C/'partial-dose-extension-v1/maps/2d-i00100/coordinates.f32.npy')
    target = H/'openalex-local-insert-v1/maps/geometry'; checked(target/'coordinates.f32.npy', read(target/'complete.json')['coordinate_sha256'])
    expected = np.load(target/'coordinates.f32.npy', mmap_mode='r'); result = np.empty_like(base); counts = np.zeros(len(base), np.uint8)
    records = []; numba.set_num_threads(4); start = time.monotonic()
    for w in range(128):
        tick = time.monotonic(); check(); key = f'2d-w{w:03d}'; fit = H/'openalex-4m-full-fit-v1'/key; search = H/'openalex-local-search-v1'/key
        fr = read(fit/'complete.json'); sr = read(search/'complete.json')
        for folder, record in [(fit, fr), (search, sr)]:
            for name, digest in record['files'].items(): checked(folder/name, digest)
        assert fr['graph_receipt_sha256'] == sr['graph_receipt_sha256']
        rows = np.load(search/'map-rows.u32.npy'); take = np.flatnonzero(route[rows] == w)
        nearest = np.load(search/'nearest-local.i32.npy')[take]; cosine = np.load(search/'cosine.f64.npy')[take]; rows = rows[take]
        raw = np.load(fit/'local.f32.npy'); a = fr['alignment']
        for begin in range(0, len(rows), 256):
            check(); end = min(begin+256, len(rows))
            placed, report = insert(raw, nearest[begin:end], cosine[begin:end], query_parallel=True, check=check)
            assert report['fixed_reference_unchanged']
            proposed = (a['scale']*placed.astype(np.float64) @ np.asarray(a['rotation'])+a['offset']).astype(np.float32)
            points, _ = totalcap(base[rows[begin:end]], proposed)
            np.testing.assert_array_equal(points.view(np.uint32), expected[rows[begin:end]].view(np.uint32))
            result[rows[begin:end]] = points; counts[rows[begin:end]] += 1
        records.append({'window': w, 'rows': len(rows), 'seconds': time.monotonic()-tick,
                        'all_coordinates_bitexact': True, 'fit_receipt_sha256': sha(fit/'complete.json'), 'search_receipt_sha256': sha(search/'complete.json')})
        write(OUT/'progress.json', {'status': 'parallel_full2005000_geometry_replay', 'utc': now(), 'completed_windows': len(records), 'total_windows': 128})
    assert np.all(counts == 1); np.testing.assert_array_equal(result, expected)
    np.save(OUT/'local-geometry.f32.npy', result); assert sha(OUT/'local-geometry.f32.npy') == sha(target/'coordinates.f32.npy')
    weight = .85; proposed = ((1-weight)*incumbent.astype(np.float64)+weight*result.astype(np.float64)).astype(np.float32)
    mixed, _ = totalcap(base, proposed); primary = H/'openalex-placement-mix-v1/maps/selected085'
    checked(primary/'coordinates.f32.npy', read(primary/'complete.json')['coordinate_sha256'])
    np.testing.assert_array_equal(mixed, np.load(primary/'coordinates.f32.npy')); np.save(OUT/'selected085.f32.npy', mixed)
    assert sha(OUT/'selected085.f32.npy') == sha(primary/'coordinates.f32.npy')
    return {'status': 'passed', 'seconds': time.monotonic()-start, 'rows': len(result), 'regions': records,
            'threads': 4, 'all_local_and85mixture_coordinate_bytes_identical': True,
            'original_local_map_sha256': sha(target/'coordinates.f32.npy'), 'original_mixture_map_sha256': sha(primary/'coordinates.f32.npy')}


def run():
    start = time.monotonic(); plan = read(H/'openalex-parallel-insert-intent-v1.json'); write(OUT/'contract.json', plan)
    dependency = H/'openalex-3d-transfer-scores-v1'
    while not (dependency/'terminal.json').exists(): check(); time.sleep(5)
    # This reserves the released3D CPU slot; real3D neighbor inputs must exist.
    assert read(H/'openalex-3d-transfer-search-v1/terminal.json')['status'] == 'complete'
    for path, digest in plan['input_sha256'].items(): checked(path, digest)
    for name, digest in read(VENDOR/'manifest.json').items(): checked(VENDOR/name, digest)
    records = [compare_context(*item) for item in contexts()]
    write(OUT/'qualification.json', {'status': 'passed', 'utc': now(), 'contexts': records, 'all_thread_counts_bitexact': True})
    replay = full_replay()
    write(OUT/'summary.json', {'status': 'complete', 'utc': now(), 'seconds': time.monotonic()-start, 'contexts': records,
          'qualification_passed': True, 'full_replay': replay, 'files': {p.name: sha(p) for p in OUT.glob('*.npy')},
          'query_parallel_only_with_fixed_references': True, 'primary_candidate_changed': False,
          'new_confirmation_used': False, 'final_test_queries_used': False, 'production_promotion': False,
          'scope': 'Numerical/throughput experiment only: serialedge order within each independentquery,parallelquery rows.1/2/4thread repeat/batch/permutation/publiccanaries on realOpenAlex2D/3D,MONET1M2D/3D andcoincidentfixtures; then entire2,005,000-row local/85%primary maps mustmatchbitexact. No newfit,noqualitytuning,no newconfirmation.'})


if __name__ == '__main__':
    with threadpool_limits(limits=1): run()
