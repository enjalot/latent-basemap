"""Retained local2D recipe, parallelizing independent windows with serial kernels."""
from concurrent.futures import ProcessPoolExecutor, as_completed
import multiprocessing as mp
import os
from pathlib import Path
import time
import numba
import numpy as np
from threadpoolctl import threadpool_limits
from common import H, C, PRIOR, guard, read, write, sha, now
from incumbent_helpers import legacy, checked, bind_files


def replay_geometry_mixture(out):
    helper = legacy('openalex_confirmation_local')
    diagnosis = read(H/'incumbent-local-replay-diagnosis-v1.json')
    intent = read(H/'incumbent-local-rerun-intent-v3.json')
    assert intent['diagnosis_sha256'] == sha(H/'incumbent-local-replay-diagnosis-v1.json')
    arrays = {}
    for label, binding in diagnosis['bindings'].items():
        checked(binding['path'], binding['sha256'])
        arrays[label] = np.load(binding['path'], mmap_mode='r')
    assert arrays['candidate'].shape == (2005000, 2)
    for begin in range(0, 2005000, 131072):
        guard()
        end = min(begin+131072, 2005000)
        got = helper.mix(arrays['conditional'][begin:end], arrays['geometry'][begin:end], arrays['base'][begin:end])
        np.testing.assert_array_equal(got, arrays['candidate'][begin:end])
    result = {'status': 'passed', 'utc': now(), 'rows': 2005000,
              'entire_retained_geometry_mixture_bit_exact': True,
              'diagnosis_sha256': sha(H/'incumbent-local-replay-diagnosis-v1.json'),
              'bindings': diagnosis['bindings'],
              'scope': 'Selected geometry map supplies local coordinates; arbitrary union-window coordinates are not substituted.'}
    write(out/'retained-full-mixture-replay.json', result)
    return result


def one(window, output):
    numba.set_num_threads(1)
    with threadpool_limits(limits=1):
        return inner(window, Path(output))


def inner(window, out):
    tick = time.monotonic()
    helper = legacy('openalex_confirmation_local')
    helper.check = guard
    for filename, digest in read(helper.VENDOR/'manifest.json').items():
        checked(helper.VENDOR/filename, digest)
    key = f'2d-w{window:03d}'
    folder = out/key
    folder.mkdir()
    search = H/'incumbent-source-v2'/key
    sr = bind_files(search, 'complete.json')
    assert sr['gate_passed']
    fit = PRIOR/'openalex-4m-full-fit-v1'/key
    fr = bind_files(fit, 'complete.json')
    assert fr['graph_receipt_sha256'] == sr['graph_receipt_sha256']
    previous = H/'incumbent-local-v2'/key
    if (previous/'complete.json').exists():
        intent = read(H/'incumbent-local-rerun-intent-v3.json')
        assert sha(previous/'complete.json') == intent['completed_window_receipts'][key]
        record = bind_files(previous, 'complete.json')
        assert record['search_receipt_sha256'] == sha(search/'complete.json')
        assert record['fit_receipt_sha256'] == sha(fit/'complete.json')
        np.testing.assert_array_equal(np.load(previous/'positions.u32.npy'), np.load(search/'query-rows.u32.npy'))
        for filename in record['files']:
            os.link(previous/filename, folder/filename)
        record.update(utc=now(), reused_qualified_window_receipt_sha256=sha(previous/'complete.json'),
                      full_selected_geometry_mixture_replay_sha256=sha(out/'retained-full-mixture-replay.json'))
        write(folder/'complete.json', record)
        return record
    raw = np.load(fit/'local.f32.npy')
    alignment = fr['alignment']
    np.testing.assert_array_equal(helper.aligned(raw, alignment), np.load(fit/'aligned.f64.npy'))
    native = np.load(H/'incumbent-native-v2/native-2d.f32.npy')
    route = np.load(H/'incumbent-source-v2/geometry-route.i16.npy')
    oldnative = np.load(C/'density-300k-v1/maps/2m-constant-2d-300000/coordinates.f32.npy', mmap_mode='r')
    oldsearch = PRIOR/'openalex-local-search-v1'/key
    oldinsert = PRIOR/'openalex-local-insert-v1'/key
    bind_files(oldsearch, 'complete.json')
    bind_files(oldinsert, 'complete.json')
    oldrows = np.load(oldsearch/'map-rows.u32.npy')
    witness = np.array([0, len(oldrows)-1])
    oldnn = np.load(oldsearch/'nearest-local.i32.npy', mmap_mode='r')[witness]
    oldcos = np.load(oldsearch/'cosine.f64.npy', mmap_mode='r')[witness]
    cold, report = helper.insert(raw, oldnn, oldcos, mode='standard', check=guard)
    coldcoords, _ = helper.totalcap(oldnative[oldrows[witness]], helper.aligned(cold, alignment).astype(np.float32))
    expected = np.load(oldinsert/'coordinates.f32.npy', mmap_mode='r')[witness]
    np.testing.assert_array_equal(coldcoords, expected)
    assert report['fixed_reference_unchanged']
    oldincumbent = np.load(C/'partial-dose-extension-v1/maps/2d-i00100/coordinates.f32.npy', mmap_mode='r')[oldrows[witness]]
    oldcandidate = np.load(PRIOR/'openalex-placement-mix-v1/maps/selected085/coordinates.f32.npy', mmap_mode='r')[oldrows[witness]]
    oldgeometry = np.load(PRIOR/'openalex-local-insert-v1/maps/geometry/coordinates.f32.npy', mmap_mode='r')[oldrows[witness]]
    np.testing.assert_array_equal(helper.mix(oldincumbent, oldgeometry, oldnative[oldrows[witness]]), oldcandidate)
    rows = np.load(search/'query-rows.u32.npy')
    assert np.all(route[rows] == window)
    nn = np.load(search/'nearest-local.i32.npy')
    cosine = np.load(search/'cosine.f64.npy')
    coordinates = np.empty((len(rows), 2), np.float32)
    rawquery = np.empty_like(coordinates)
    clipped, public_checked = 0, False
    for begin in range(0, len(rows), 256):
        guard()
        end = min(begin+256, len(rows))
        placed, report = helper.insert(raw, nn[begin:end], cosine[begin:end], mode='standard', check=guard)
        assert report['fixed_reference_unchanged']
        rawquery[begin:end] = placed
        proposed = helper.aligned(placed, alignment).astype(np.float32)
        coordinates[begin:end], active = helper.totalcap(native[rows[begin:end]], proposed)
        clipped += int(active.sum())
        np.testing.assert_allclose(helper.scalar_cap(native[rows[begin:end]], proposed), coordinates[begin:end], atol=2e-6, rtol=1e-7)
        positions = [begin, end-1]
        replay, _ = helper.insert(raw, nn[positions], cosine[positions], mode='standard', check=guard)
        np.testing.assert_array_equal(replay, placed[[0, -1]])
        if not public_checked:
            for local in [0, len(placed)-1]:
                control = helper.wrapper_single(raw, nn[begin+local:begin+local+1], cosine[begin+local:begin+local+1])
                np.testing.assert_array_equal(control[0], placed[local])
            public_checked = True
        write(folder/'progress.json', {'status': 'serial_retained_insertion', 'utc': now(), 'rows': end, 'total': len(rows)})
    assert np.isfinite(coordinates).all()
    if len(rows):
        assert public_checked and np.linalg.norm(coordinates.astype(np.float64)-native[rows], axis=1).max() <= 5
    for filename, value in [('positions.u32.npy', rows), ('raw-query.f32.npy', rawquery), ('coordinates.f32.npy', coordinates)]:
        np.save(folder/filename, value)
    checked(fit/'local.f32.npy', fr['files']['local.f32.npy'])
    record = {'status': 'complete', 'utc': now(), 'window': window, 'rows': len(rows),
              'seconds': time.monotonic()-tick, 'cold_two_old_points_and_mix_bitexact': True,
              'old_mixture_local_source': 'selected assembled geometry map, not arbitrary union-window placement',
              'full_selected_geometry_mixture_replay_sha256': sha(out/'retained-full-mixture-replay.json'),
              'batch_edge_points_bitexact': True, 'public_wrapper_actual_input_bitexact': public_checked,
              'empty_window': len(rows) == 0, 'clipped_to_native_cap5': clipped,
              'search_receipt_sha256': sha(search/'complete.json'), 'fit_receipt_sha256': sha(fit/'complete.json'),
              'old_insertion_receipt_sha256': sha(oldinsert/'complete.json'),
              'files': {p.name: sha(p) for p in folder.glob('*.npy')}}
    write(folder/'complete.json', record)
    return record


def run():
    tick = time.monotonic()
    out = Path(os.environ['TRANSFER_OUT'])
    write(out/'intent.json', read(H/'openalex-incumbent-intent-v2.json'))
    for dirname in ['incumbent-native-v2', 'incumbent-conditional-v2', 'incumbent-source-v2']:
        bind_files(H/dirname)
    full_replay = replay_geometry_mixture(out)
    records = []
    workers = int(os.environ.get('TRANSFER_THREADS', '4'))
    with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context('spawn')) as pool:
        futures = [pool.submit(one, window, str(out)) for window in range(128)]
        for future in as_completed(futures):
            records.append(future.result())
            write(out/'progress.json', {'status': 'retained_local_placement', 'utc': now(), 'completed_windows': len(records), 'total': 128})
    base = np.load(H/'incumbent-native-v2/native-2d.f32.npy')
    result = np.empty_like(base)
    seen = np.zeros(len(base), np.uint8)
    for record in records:
        folder = out/f"2d-w{record['window']:03d}"
        rows = np.load(folder/'positions.u32.npy')
        result[rows] = np.load(folder/'coordinates.f32.npy')
        seen[rows] += 1
    assert np.all(seen == 1)
    helper = legacy('openalex_confirmation_local')
    incumbent = np.load(H/'incumbent-conditional-v2/selected-2d.f32.npy')
    candidate = helper.mix(incumbent, result, base)
    proposed = ((1-.85)*incumbent.astype(np.float64)+.85*result.astype(np.float64)).astype(np.float32)
    np.testing.assert_allclose(helper.scalar_cap(base, proposed), candidate, atol=2e-6, rtol=1e-7)
    assert np.linalg.norm(candidate.astype(np.float64)-base, axis=1).max() <= 5
    np.save(out/'local-2d.f32.npy', result)
    np.save(out/'selected085-2d.f32.npy', candidate)
    write(out/'summary.json', {'status': 'complete', 'utc': now(), 'seconds': time.monotonic()-tick,
          'rows': len(base), 'regions': records, 'every_input_assigned_once': True,
          'all128_retained_local_rules_replayed': True, 'backend': f'{workers}independentwindows,1serialNumba threadperwindow',
          'full_retained_mixture_replay': full_replay,
          'reused_qualified_v2_windows': sum('reused_qualified_window_receipt_sha256' in r for r in records),
          'conditional_summary_sha256': sha(H/'incumbent-conditional-v2/summary.json'),
          'source_summary_sha256': sha(H/'incumbent-source-v2/summary.json'),
          'files': {p.name: sha(p) for p in out.glob('*.npy')},
          'scope': 'Retained85percentlocal15percentconditionalrecipe oncurrentreference/queryroles. No mapquality here.'})


if __name__ == '__main__':
    run()
