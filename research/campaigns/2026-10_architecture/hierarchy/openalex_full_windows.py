"""Fixed full-window nsr60 experiment, reusing the completed paired pilot fits."""
from concurrent.futures import ProcessPoolExecutor, as_completed
import gc
import multiprocessing as mp
import os
from pathlib import Path
import time
import numpy as np
from hierarchy_common import C, H, read, write, now, guard, sha, checked
import openalex_window_pilot as pilot

OUT = H / 'openalex-nsr60-full-v1'
PILOT = H / 'openalex-window-negative-rate-pilot-v2'
pilot.OUT = OUT


def assemble(dim, results, contract_hash):
    start = time.monotonic()
    folder = OUT / f'fits/{dim}d'; folder.mkdir(parents=True)
    old = C / f'window-refinement-v1/fits/{dim}d'
    receipt = read(old / 'complete.json')
    checked(old / 'owner.i16.npy', receipt['owner_sha256'])
    owner = np.load(old / 'owner.i16.npy')
    native = np.load(C / f'training-generalization-v1/native-{dim}d-training.f32.npy')
    stitched = native.astype(np.float64)
    seen = np.zeros(len(native), np.uint8)
    records = []
    for k in range(128):
        guard(float(os.environ['HIERARCHY_STUDY_DEADLINE']))
        case = OUT / f'{dim}d-w{k:03d}-nsr60'
        result = results[(dim, k)]
        for name in ['local.f32.npy', 'aligned.f64.npy']:
            checked(case / name, result['files'][name])
        local = np.load(case / 'local.f32.npy').astype(np.float64)
        aligned = np.load(case / 'aligned.f64.npy')
        transform = result['alignment']
        expected = transform['scale'] * local @ np.asarray(transform['rotation']) + transform['offset']
        np.testing.assert_array_equal(expected, aligned)
        ids = np.load(C / f'window-graph-v1/graphs/{dim}d-c{k:03d}/anchor_indices.u32.npy')
        chosen = owner[ids] == k
        assert not seen[ids[chosen]].any()
        stitched[ids[chosen]] = aligned[chosen]
        seen[ids[chosen]] += 1
        records.append({'window': k, 'owned_rows': int(chosen.sum()),
                        'case_receipt': str(case / 'complete.json'),
                        'case_receipt_sha256': sha(case / 'complete.json'),
                        'fit_seconds': result['fit_seconds'],
                        'pilot_reused': k in pilot.WINDOWS})
    assert np.array_equal(seen > 0, owner >= 0)
    np.testing.assert_array_equal(stitched[owner < 0], native[owner < 0])
    assert np.isfinite(stitched).all()
    os.link(old / 'owner.i16.npy', folder / 'owner.i16.npy')
    np.save(folder / 'stitched.f64.npy', stitched)
    output = {'status': 'complete', 'utc': now(), 'dimension': dim,
              'training_anchors': len(native), 'windows': 128, 'epochs_per_window': 200,
              'negative_sample_rate': 60, 'covered_anchors': int(seen.sum()),
              'uncovered_unchanged': True, 'ownership_matches_prior_control': True,
              'all_similarity_transforms_reconstructed_exactly': True,
              'contract_sha256': contract_hash, 'stitched_sha256': sha(folder / 'stitched.f64.npy'),
              'owner_sha256': sha(folder / 'owner.i16.npy'), 'window_receipts': records,
              'seconds_assembly': time.monotonic() - start,
              'final_test_queries_used': False, 'unseen_quality_scored': False}
    write(folder / 'complete.json', output)
    print(f'{dim}D complete: 128 windows stitched; ready for independent placement/scoring', flush=True)
    del native, owner, stitched, seen; gc.collect()
    return output


def run():
    start = time.monotonic()
    intent = H / 'openalex-nsr60-full-intent-v1.json'
    contract = read(intent)
    assert contract['status'] == 'registered'
    checked(PILOT / 'summary.json', contract['pilot_summary_sha256'])
    assert read(PILOT / 'terminal.json')['status'] == 'complete'
    guard(float(os.environ['HIERARCHY_STUDY_DEADLINE']))
    assert time.time() + contract['forecast_seconds_with_margin'] < float(os.environ['HIERARCHY_STUDY_DEADLINE'])
    write(OUT / 'contract.json', contract)
    contract_hash = sha(OUT / 'contract.json')
    results = {}
    fits = {}
    # Reuse exactly the same cases and retain their previous per-query arrays.
    for dim in [2, 3]:
        for k in pilot.WINDOWS:
            previous = PILOT / f'{dim}d-w{k:03d}-nsr60'
            result = read(previous / 'complete.json')
            assert (result['dimension'], result['window'], result['negative_sample_rate'], result['epochs']) == (dim, k, 60, 200)
            case = OUT / previous.name; case.mkdir()
            for name, digest in result['files'].items():
                checked(previous / name, digest); os.link(previous / name, case / name)
            write(case / 'complete.json', result)
            results[(dim, k)] = result
    cases = [(d, k, 60) for d in [2, 3] for k in range(128) if k not in pilot.WINDOWS]
    with ProcessPoolExecutor(max_workers=4, mp_context=mp.get_context('spawn')) as pool:
        pending = {pool.submit(pilot.fit_case, case): case for case in cases}
        for future in as_completed(pending):
            result = future.result()
            results[(result['dimension'], result['window'])] = result
            for d in [2, 3]:
                if d not in fits and all((d, k) in results for k in range(128)):
                    fits[d] = assemble(d, results, contract_hash)
            write(OUT / 'progress.json', {'status': 'fitting_training_windows', 'utc': now(),
                  'completed': len(results), 'total': 256, 'pilot_reused': 16,
                  'dimensions_ready_for_scoring': list(fits), 'seconds': time.monotonic() - start})
    assert set(fits) == {2, 3}
    write(OUT / 'fits/terminal.json', {'status': 'complete', 'utc': now(), 'dimensions': fits,
          'seconds': time.monotonic() - start, 'all256_windows_complete': True, 'pilot_reused': 16,
          'final_test_queries_used': False})
    write(OUT / 'summary.json', {'status': 'complete', 'utc': now(), 'seconds': time.monotonic() - start,
          'scope': 'Fits and audited assembly complete; unseen-map placement and quality evaluation remain separate.',
          'fit_terminal_sha256': sha(OUT / 'fits/terminal.json'),
          'final_test_queries_used': False, 'comparative_quality_claim': False})


if __name__ == '__main__':
    run()
