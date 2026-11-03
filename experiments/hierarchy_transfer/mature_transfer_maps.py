"""Transfer the exact mature parent/local recipe without new global fitting."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import multiprocessing as mp
import os
from pathlib import Path
import time
import subprocess
import numba
import numpy as np
from threadpoolctl import threadpool_limits
from common import H, guard, read, write, sha, now
from layout import partition
from scaled_math import bound, timing_gate
from scaled_local_maps import fit_window, inner as local_maps
from support_dose_factorial_math import exclusion_check
from mature_transfer_math import ALLOCATION, fixture, bytes_guard


def parents(out):
    tick = time.monotonic()
    numba.set_num_threads(2)
    import mature_transfer_evaluation
    import mature_transfer_report
    from report_policy_comparisons import specification, preflight as report_preflight
    from mature_transfer_math import columns
    assert specification('mature_transfer', read(H/'mature-transfer-intent-v1.json')) == columns()
    subprocess.run(['/home/enjalot/code/latent-basemap/.venv/bin/python', '-c', 'import mature_transfer_source'],
                   env=dict(os.environ, PYTHONPATH=str(Path(__file__).parent)), check=True, timeout=60)
    schemas = report_preflight()
    # Validate every retained control alias before admitting new searches/fits.
    for name in read(H/'mature-transfer-intent-v1.json')['panels']:
        for d in [2, 3]:
            key = f'{name}-{d}d'
            for stage, filename in [('large-evaluation-v1', 'flat263-long-recall.f64.npy'),
                                    ('large-evaluation-v1', 'coarse200-recall.f64.npy'),
                                    ('zoom-evaluation-v1', 'fine15-recall.f64.npy'),
                                    ('static-evaluation-v2', 'whole250-recall.f64.npy')]:
                assert bound(H/stage/key, filename).shape == (2048, 4)
            oldlocal = read(H/'local-maps-v2'/key/'complete.json')
            assert len(oldlocal['fits']) == 16
            assert sum(x['fit']['row_epochs'] for x in oldlocal['fits']) == 16*6144*100
    excluded_replay = exclusion_check('monet-clip512')
    replay = []
    for d in [2, 3]:
        key = f'monet-clip512-{d}d'
        old = H/'scaled-parents-v1'/key
        points = bound(old, 'parent200.f32.npy')
        owner, pieces = partition(points)
        windows = old/ALLOCATION
        np.testing.assert_array_equal(owner, bound(windows, 'owner.i16.npy'))
        for w, piece in enumerate(pieces):
            for label in ['core', 'ids']:
                np.testing.assert_array_equal(piece[label], bound(windows, f'window{w:02d}-{label}.i32.npy'))
        source = H/'scaled-local-source-v1'/key/ALLOCATION/'w00'
        raw, fr, aligned, transform = fit_window(points, pieces[0]['ids'],
            bound(source, 'neighbors.i32.npy'), bound(source, 'cosine.f64.npy'), d, 0, 33)
        oldfit = H/'scaled-local-maps-v1'/key/ALLOCATION
        np.testing.assert_array_equal(raw, bound(oldfit, 'w00-raw.f32.npy'))
        np.testing.assert_array_equal(aligned, bound(oldfit, 'w00-aligned.f64.npy'))
        replay.append({'dimension': d, 'all16_partitions_bitexact': True, 'first_raw_and_aligned_fit_bitexact': True,
                       'fit': fr, 'alignment': transform, 'original_fit_receipt_sha256': sha(oldfit/'complete.json')})
    write(out/'old-input-replay.json', {'status': 'passed', 'utc': now(), 'cases': replay, 'fixture': fixture(),
        'actual_PY_source_import_and_UPY_evaluation_report_imports': True, 'all_retained_control_aliases_checked': 32,
        'report_schema_and_independent_statistical_checks': schemas, 'replay_fresh_exclusion': excluded_replay})
    records = []
    for name in read(H/'mature-transfer-intent-v1.json')['panels']:
        excluded = exclusion_check(name)
        for d in [2, 3]:
            guard()
            key = f'{name}-{d}d'
            folder = out/key
            folder.mkdir()
            old = H/'large-maps-v1'/key
            oldr = read(old/'complete.json')
            points = bound(old, 'coarse200.f32.npy', oldr)
            assert points.shape == (262144, d)
            os.link(old/'coarse200.f32.npy', folder/'parent200.f32.npy')
            part = folder/ALLOCATION
            part.mkdir()
            owner, pieces = partition(points)
            np.save(part/'owner.i16.npy', owner)
            seen = np.zeros(262144, np.uint8)
            for w, piece in enumerate(pieces):
                core, ids = piece['core'], piece['ids']
                assert len(core) == 16384 and len(ids) == len(np.unique(ids)) == 24576
                np.testing.assert_array_equal(ids[:len(core)], core)
                assert np.all(owner[core] == w)
                seen[core] += 1
                for label, a in [('core', core), ('ids', ids)]:
                    np.save(part/f'window{w:02d}-{label}.i32.npy', a)
            np.testing.assert_array_equal(seen, np.ones_like(seen))
            write(part/'complete.json', {'status': 'complete', 'utc': now(), 'allocation': ALLOCATION,
                'rows': 262144, 'windows': 16, 'core_rows': 16384, 'halo_rows': 8192,
                'parent_coordinates_sha256': sha(folder/'parent200.f32.npy'),
                'files': {p.name: sha(p) for p in part.glob('*.npy')}})
            write(folder/'complete.json', {'status': 'complete', 'utc': now(), 'name': name, 'dimension': d,
                'training_rows': 262144, 'parent200_reused_fit': oldr['fits']['coarse200'],
                'large_fit_receipt_sha256': sha(old/'complete.json'), 'window_receipts': {ALLOCATION: sha(part/'complete.json')},
                'fresh_exclusion': excluded, 'files': {'parent200.f32.npy': sha(folder/'parent200.f32.npy')},
                'new_fit_rows': 0, 'quality_scored': False})
            records.append({'name': name, 'dimension': d, 'receipt_sha256': sha(folder/'complete.json')})
    write(out/'summary.json', {'status': 'complete', 'utc': now(), 'cases': records,
        'old_replay_sha256': sha(out/'old-input-replay.json'), 'seconds': time.monotonic()-tick,
        'new_quality_opened': False, 'artifact_bytes': bytes_guard()})


def one(name, d, output):
    numba.set_num_threads(2)
    with threadpool_limits(limits=2):
        guard()
        assert time.time() < read(H/'contract.json')['fit_cutoff_timestamp']
        excluded = exclusion_check(name)
        result = local_maps(name, d, Path(output), parent_stage='mature-transfer-parents-v1',
                            source_stage='mature-transfer-source-v1', allocations=[ALLOCATION])
        root = Path(output)/f'{name}-{d}d'
        result['fresh_exclusion'] = excluded
        write(root/'complete.json', result)
        bytes_guard()
        return {'name': name, 'dimension': d, 'seconds': result['seconds'], 'receipt_sha256': sha(root/'complete.json')}


def run(only_parents):
    tick = time.monotonic()
    out = Path(os.environ['TRANSFER_OUT'])
    intent = read(H/'mature-transfer-intent-v1.json')
    write(out/'intent.json', intent)
    if only_parents:
        parents(out)
        return
    cases = [(n, d) for n in intent['panels'] for d in [2, 3]]
    results = [one(*cases[0], str(out))]
    gate = timing_gate(results[0]['seconds'], sum(d/2 for _, d in cases[1:]), 2, 7200)
    write(out/'first-case-timing.json', {'status': 'passed', 'utc': now(), **gate})
    with ProcessPoolExecutor(max_workers=2, mp_context=mp.get_context('spawn')) as pool:
        futures = [pool.submit(one, n, d, str(out)) for n, d in cases[1:]]
        for future in as_completed(futures):
            results.append(future.result())
            write(out/'progress.json', {'status': 'mature_transfer_fits', 'utc': now(), 'complete': len(results), 'total': 8})
    write(out/'summary.json', {'status': 'complete', 'utc': now(), 'cases': results,
        'seconds': time.monotonic()-tick, 'first_case_timing_gate': gate, 'artifact_bytes': bytes_guard()})


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--parents', action='store_true')
    args = parser.parse_args()
    with threadpool_limits(limits=2):
        run(args.parents)
