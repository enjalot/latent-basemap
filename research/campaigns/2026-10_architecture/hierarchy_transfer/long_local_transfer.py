"""Preflight, fit and evaluate longer local schedules on the extra spaces."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import multiprocessing as mp
import os
from pathlib import Path
import time
import numba
import numpy as np
from threadpoolctl import threadpool_limits
from common import H, array_sha, guard, read, write, sha, now
from layout import graph_from_neighbors, fit
from scaled_math import bound, timing_gate
from scaled_local_maps import inner as fit_case, fit_window
from mature_transfer_evaluation import inner as evaluate_case
from support_dose_factorial_math import exclusion_check
from long_local_transfer_math import ALLOCATION, BASE, fixture, bytes_guard

def preflight(out, intent):
    numba.set_num_threads(2)
    from report_policy_comparisons import specification
    from long_local_transfer_math import columns
    assert specification('long_local_transfer', intent) == columns()
    checks, replays, bindings = [], [], {}
    for stage in ['mature-transfer-maps-v1', 'mature-transfer-evaluation-v1', 'hierarchy-duration-maps-v1', 'hierarchy-duration-report-v1']:
        terminal = read(H/stage/'terminal.json')
        assert terminal['status'] == 'complete' and terminal['summary_sha256'] == sha(H/stage/'summary.json')
        bindings[str(H/stage/'summary.json')] = sha(H/stage/'summary.json')
    for d in [2, 3]:
        key = f'monet-clip512-{d}d'
        parent = H/'scaled-parents-v1'/key
        source = H/'scaled-local-source-v1'/key/BASE/'w00'
        raw, fr, _, _ = fit_window(bound(parent, 'parent200.f32.npy'),
            bound(parent/BASE, 'window00-ids.i32.npy'), bound(source, 'neighbors.i32.npy'),
            bound(source, 'cosine.f64.npy'), d, 0, 100)
        old = H/'hierarchy-duration-maps-v1'/key/ALLOCATION
        np.testing.assert_array_equal(raw, bound(old, 'w00-raw.f32.npy'))
        replays.append({'dimension': d, 'window': 0, 'all_coordinates_bitexact': True, 'receipt_sha256': sha(old/'complete.json')})
    for name in intent['panels']:
        exclusion = exclusion_check(name)
        for d in [2, 3]:
            key = f'{name}-{d}d'
            parent = H/'mature-transfer-parents-v1'/key
            points = bound(parent, 'parent200.f32.npy')
            old = H/'mature-transfer-maps-v1'/key/BASE
            oldr = read(old/'complete.json')
            for w in range(16):
                guard()
                source = H/'mature-transfer-source-v1'/key/BASE/f'w{w:02d}'
                sr = read(source/'complete.json')
                ids = bound(parent/BASE, f'window{w:02d}-ids.i32.npy')
                assert sr['window_ids_sha256'] == sha(parent/BASE/f'window{w:02d}-ids.i32.npy')
                assert oldr['fits'][w]['graph_receipt_sha256'] == sha(source/'complete.json')
                seed = 202610182130+100*d+w
                graph, _, _ = graph_from_neighbors(bound(source, 'neighbors.i32.npy'), bound(source, 'cosine.f64.npy'), seed)
                initial = points[ids].astype(np.float64); initial -= initial.mean(0)
                initial = (initial/np.max(np.abs(initial))*10).astype(np.float32)
                previous = oldr['fits'][w]['fit']
                assert previous['requested_seed'] == seed and previous['epochs'] == 33
                assert np.sum(graph.data >= graph.data.max()/33) == previous['directed_edges_after_pruning']
                if w == 0:
                    repeated, _ = fit(initial, graph, 33, seed)
                    np.testing.assert_array_equal(repeated, bound(old, 'w00-raw.f32.npy'))
                checks.append({'name': name, 'dimension': d, 'window': w, 'initial_sha256': array_sha(initial),
                    'graph_hashes': {k: array_sha(getattr(graph, k)) for k in ['data', 'indices', 'indptr']},
                    'source_receipt_sha256': sha(source/'complete.json'), 'fresh_exclusion': exclusion})
                for p in [source/'complete.json', old/'complete.json', parent/'complete.json']:
                    bindings[str(p)] = sha(p)
    write(out/'summary.json', {'status': 'complete', 'utc': now(), 'fixture': fixture(), 'windows': checks,
        'core_local100_replays': replays, 'extra_local33_replays': 8, 'bindings': bindings,
        'new_quality_opened': False, 'fresh_roles_closed': True})

def one(name, d, output, mode):
    numba.set_num_threads(2)
    with threadpool_limits(limits=2):
        tick = time.monotonic()
        excluded = exclusion_check(name)
        if mode == 'maps':
            assert time.time() < read(H/'contract.json')['fit_cutoff_timestamp']
            result = fit_case(name, d, Path(output), parent_stage='mature-transfer-parents-v1',
                source_stage='mature-transfer-source-v1', allocations=[ALLOCATION],
                allocation_specs={ALLOCATION: (100, 200)}, window_allocations={ALLOCATION: BASE})
            result['fresh_exclusion'] = excluded
            write(Path(output)/f'{name}-{d}d'/'complete.json', result)
        else:
            result = evaluate_case(name, d, Path(output), fit_stage='long-local-transfer-maps-v1',
                fit_allocation=ALLOCATION, long_local=True)
        bytes_guard()
        return {'name': name, 'dimension': d, 'seconds': time.monotonic()-tick,
            'receipt_sha256': sha(Path(output)/f'{name}-{d}d'/'complete.json')}

def run(mode):
    tick = time.monotonic(); out = Path(os.environ['TRANSFER_OUT'])
    intent = read(H/'long-local-transfer-intent-v1.json'); write(out/'intent.json', intent)
    if mode == 'preflight':
        preflight(out, intent); return
    pre = H/'long-local-transfer-preflight-v1'
    terminal = read(pre/'terminal.json')
    assert terminal['status'] == 'complete' and terminal['summary_sha256'] == sha(pre/'summary.json')
    for p, digest in read(pre/'summary.json')['bindings'].items():
        assert sha(p) == digest
    cases = [(n, d) for n in intent['panels'] for d in [2, 3]]
    results = [one(*cases[0], str(out), mode)]
    gate = timing_gate(results[0]['seconds'], sum(d/2 for _, d in cases[1:]), 2, 7200)
    write(out/'first-case-timing.json', {'status': 'passed', 'utc': now(), **gate})
    with ProcessPoolExecutor(max_workers=2, mp_context=mp.get_context('spawn')) as pool:
        futures = [pool.submit(one, n, d, str(out), mode) for n, d in cases[1:]]
        for future in as_completed(futures):
            results.append(future.result())
            write(out/'progress.json', {'status': 'long_local_transfer_'+mode, 'utc': now(), 'complete': len(results), 'total': 8})
    write(out/'summary.json', {'status': 'complete', 'utc': now(), 'cases': results,
        'seconds': time.monotonic()-tick, 'first_case_timing_gate': gate, 'artifact_bytes': bytes_guard()})

if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('--mode', choices=['preflight', 'maps', 'evaluation'], required=True)
    with threadpool_limits(limits=2): run(p.parse_args().mode)
