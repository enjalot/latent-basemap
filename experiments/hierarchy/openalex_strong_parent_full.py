"""Advance only the admitted2D strong-parent pilot, retaining all4M supports."""
from concurrent.futures import ProcessPoolExecutor, as_completed
import gc
import multiprocessing as mp
import os
import time
import numpy as np
from hierarchy_common import H, C, read, write, now, sha, checked
import openalex_strong_parent_pilot as pilot

OUT = H / 'openalex-strong-parent-full-v1'
PILOT = H / 'openalex-strong-parent-pilot-v1'
pilot.OUT = OUT


def assemble(results):
    folder = OUT / 'fits/2d'; folder.mkdir(parents=True)
    old = C / 'window-refinement-v1/fits/2d'
    prior = read(old / 'complete.json')
    checked(old / 'owner.i16.npy', prior['owner_sha256'])
    owner = np.load(old / 'owner.i16.npy')
    parent_path = C / 'support4m-refinement-v2/fits/2d/i00050/anchors.f64.npy'
    parent = np.load(parent_path)
    assert parent.shape == (4000000, 2) and owner.shape == (2000000,)
    frame = read(C / 'support4m-projection-v1/complete-2d.json')
    center = np.asarray(frame['mean_native_coordinates']); scale = frame['scale']
    arrays = {name: parent.copy() for name in ['hard', 'taper']}
    seen = np.zeros(len(owner), np.uint8); records = []
    for w in range(128):
        pilot.check(); record = results[w]; path = OUT / f'2d-w{w:03d}'
        for name, digest in record['files'].items(): checked(path / name, digest)
        graph = C / f'window-graph-v1/graphs/2d-c{w:03d}'
        checked(graph / 'complete.json', record['graph_receipt_sha256'])
        rows = np.load(graph / 'anchor_indices.u32.npy')
        raw = np.load(path / 'local.f32.npy').astype(np.float64); a = record['alignment']
        aligned = a['scale']*raw @ np.asarray(a['rotation'])+a['offset']
        np.testing.assert_array_equal(aligned, np.load(path / 'aligned.f64.npy'))
        baseline = parent[rows]/scale+center
        taper = np.load(path / 'taper.f64.npy')
        tapered = baseline+taper[:, None]*(aligned-baseline)
        np.testing.assert_array_equal(tapered, np.load(path / 'tapered.f64.npy'))
        chosen = owner[rows] == w
        assert not seen[rows[chosen]].any()
        for name, coordinates in [('hard', aligned), ('taper', tapered)]:
            arrays[name][rows[chosen]] = (coordinates[chosen]-center)*scale
        seen[rows[chosen]] += 1
        records.append({'window': w, 'owned_rows': int(chosen.sum()),
                        'receipt_sha256': sha(path / 'complete.json'),
                        'pilot_reused': w in pilot.WINDOWS})
    np.testing.assert_array_equal(seen, (owner >= 0).astype(np.uint8))
    os.link(old / 'owner.i16.npy', folder / 'owner.i16.npy')
    files = {}
    for name, array in arrays.items():
        np.testing.assert_array_equal(array[2000000:], parent[2000000:])
        np.testing.assert_array_equal(array[:2000000][owner < 0], parent[:2000000][owner < 0])
        assert np.isfinite(array).all()
        np.save(folder / f'{name}-anchors.f64.npy', array)
        files[f'{name}-anchors.f64.npy'] = sha(folder / f'{name}-anchors.f64.npy')
    files['owner.i16.npy'] = sha(folder / 'owner.i16.npy')
    result = {'status': 'complete', 'utc': now(), 'dimension': 2, 'support_rows': 4000000,
              'fitted_population': 'First2M training identities only; remaining2M strong-parent supports retained exactly.',
              'covered_first2M': int(seen.sum()), 'additional2M_unchanged_exactly': True,
              'uncovered_first2M_unchanged_exactly': True, 'all_owned_rows_rebuilt_exactly': True,
              'parent_sha256': sha(parent_path), 'files': files, 'window_receipts': records,
              'frame': 'Original selected4M raw tSNE frame', 'final_test_queries_used': False,
              'candidate_quality_computed': False}
    write(folder / 'complete.json', result)
    return result


def run():
    start = time.monotonic(); plan = read(H / 'openalex-strong-parent-full-intent-v1.json')
    write(OUT / 'contract.json', plan)
    for path, digest in plan['input_sha256'].items(): checked(path, digest)
    summary = read(PILOT / 'summary.json')
    assert all(summary['dimensions']['2']['training_only_gates'][name]['admit_full_followup'] for name in ['hard', 'taper'])
    assert not any(summary['dimensions']['3']['training_only_gates'][name]['admit_full_followup'] for name in ['hard', 'taper'])
    vendor = read(pilot.VENDOR / 'manifest.json')
    checked(pilot.VENDOR / 'manifest.json', plan['vendor_manifest_sha256'])
    for name, digest in vendor.items(): checked(pilot.VENDOR / name, digest)
    results = {}
    for w in pilot.WINDOWS:
        previous = PILOT / f'2d-w{w:03d}'; record = read(previous / 'complete.json')
        assert (record['dimension'], record['window']) == (2, w)
        dest = OUT / previous.name; dest.mkdir()
        for name, digest in record['files'].items():
            checked(previous / name, digest); os.link(previous / name, dest / name)
        write(dest / 'complete.json', record); results[w] = record
    with ProcessPoolExecutor(max_workers=4, mp_context=mp.get_context('spawn')) as pool:
        pending = [pool.submit(pilot.one, (2, w)) for w in range(128) if w not in pilot.WINDOWS]
        for future in as_completed(pending):
            record = future.result(); results[record['window']] = record
            write(OUT / 'progress.json', {'status': 'fitting2D_strong_parent_windows', 'utc': now(),
                  'completed': len(results), 'total': 128, 'pilot_reused': 8, 'seconds': time.monotonic()-start})
    fit = assemble(results)
    write(OUT / 'summary.json', {'status': 'complete', 'utc': now(), 'seconds': time.monotonic()-start,
          'fits_receipt_sha256': sha(OUT / 'fits/2d/complete.json'), 'fit': fit,
          'pilot_reused': 8, 'new_fits': 120, 'dimension3_not_admitted': True,
          'scope': 'Training-only local refinement and exact assembly. Unseen query quality remains a separate comparison.',
          'final_test_queries_used': False})
    gc.collect()


if __name__ == '__main__': run()
