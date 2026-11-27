"""Prospective transfer of one fixed fine/parent policy to four more spaces."""
from concurrent.futures import ProcessPoolExecutor, as_completed
import multiprocessing as mp
import os
from pathlib import Path
import time
import numba
import numpy as np
from threadpoolctl import threadpool_limits
from common import H, guard, read, write, sha, now
from projection import project
from scaled_math import bound, placement_check, view_scores, timing_gate
from followup_stats import analyze
from mature_transfer_math import ALLOCATION, BUDGETS, policy, contrasts, columns, bytes_guard


def one(name, d, output):
    numba.set_num_threads(2)
    with threadpool_limits(limits=2):
        return inner(name, d, Path(output))


def inner(name, d, out, fit_stage='mature-transfer-maps-v1', fit_allocation=ALLOCATION,
          long_local=False):
    tick = time.monotonic()
    key = f'{name}-{d}d'
    folder = out/key
    folder.mkdir()
    parent, local, source = (H/stage/key for stage in
        ['mature-transfer-parents-v1', fit_stage, 'mature-transfer-source-v1'])
    pr, lr, sr = [read(p/'complete.json') for p in [parent, local, source]]
    assert lr['parent_receipt_sha256'] == sr['parent_receipt_sha256'] == sha(parent/'complete.json')
    assert lr['source_receipt_sha256'] == sha(source/'complete.json')
    global_source = H/'large-source-search-v1'/name
    gr = read(global_source/'complete.json')
    assert sr['source_receipt_sha256'] == sha(global_source/'complete.json')
    assert sr['role_receipt_sha256'] == gr['role_receipt_sha256'] == sha(H/'evaluation-panels-v1'/name/'complete.json')
    truth_root = H/'source-search-v1'/name
    assert gr['unchanged_truth_receipt_sha256'] == sha(truth_root/'complete.json')
    truth = [bound(truth_root, f) for f in ['truth-indptr.i64.npy', 'truth-indices.i32.npy', 'truth-weights.f64.npy']]
    large = H/'large-evaluation-v1'/key
    er = read(large/'complete.json')
    assert er['source_receipt_sha256'] == sha(global_source/'complete.json')
    assert er['fit_receipt_sha256'] == pr['large_fit_receipt_sha256'] == sha(H/'large-maps-v1'/key/'complete.json')
    coarse = bound(large, 'coarse200-recall.f64.npy', er)
    scores = {'flat263_long': bound(large, 'flat263-long-recall.f64.npy', er),
              'small_fine15': bound(H/'zoom-evaluation-v1'/key, 'fine15-recall.f64.npy'),
              'small_whole250': bound(H/'static-evaluation-v2'/key, 'whole250-recall.f64.npy')}
    windows = source/ALLOCATION
    wr = read(windows/'complete.json')
    fitroot = local/fit_allocation
    fr = read(fitroot/'complete.json')
    assert sha(windows/'complete.json') == sr['allocation_receipts'][ALLOCATION] == fr['source_receipt_sha256']
    assert sha(fitroot/'complete.json') == lr['allocation_receipts'][fit_allocation]
    route = bound(windows, 'route.u8.npy', wr)
    assert len(route) == 264192
    views = np.empty((264192, d), np.float32)
    fine, coverage = np.empty((2048, 2)), np.empty(2048)
    seen, seenq = np.zeros(264192, np.uint8), np.zeros(2048, np.uint8)
    checks, projection_seconds, score_seconds = [], 0., 0.
    for w in range(16):
        guard()
        root = windows/f'w{w:02d}'
        r = read(root/'complete.json')
        assert r == wr['windows'][w] and fr['fits'][w]['graph_receipt_sha256'] == sha(root/'complete.json')
        positions = bound(root, 'assigned-positions.i32.npy', r)
        np.testing.assert_array_equal(positions, np.flatnonzero(route == w))
        nn, cosine = bound(root, 'nearest.i32.npy', r), bound(root, 'support-cosine.f64.npy', r)
        fixed = bound(fitroot, f'w{w:02d}-raw.f32.npy', fr)
        chosen, expected, canary = placement_check(fixed, nn, cosine)
        start = time.monotonic()
        points = project(fixed, nn, cosine, batch=256, parallel=True)
        projection_seconds += time.monotonic()-start
        np.testing.assert_array_equal(points[chosen], expected)
        views[positions] = points
        seen[positions] += 1
        refids, qids = positions[positions < 262144], positions[positions >= 262144]-262144
        count = len(refids)
        np.testing.assert_array_equal(positions[:count], refids)
        if len(qids):
            start = time.monotonic()
            fine[qids], coverage[qids], diagnostic = view_scores(refids, points[:count], qids, points[count:], *truth)
            score_seconds += time.monotonic()-start
            seenq[qids] += 1
        else:
            diagnostic = {'no_queries': True}
        checks.append({'window': w, 'references': count, 'queries': len(qids), 'placement_check': canary,
            'production_witnesses_bitexact': True, 'score_audit': diagnostic,
            'source_receipt_sha256': sha(root/'complete.json'), 'fit_coordinates_sha256': sha(fitroot/f'w{w:02d}-raw.f32.npy')})
        write(folder/'progress.json', {'status': 'mature_transfer_fine_projection', 'utc': now(), 'windows_complete': w+1, 'total': 16})
    np.testing.assert_array_equal(seen, np.ones_like(seen))
    np.testing.assert_array_equal(seenq, np.ones_like(seenq))
    assert np.isfinite(views).all() and np.isfinite(fine).all()
    scores['mature_fine15'] = policy(fine, coarse)
    if long_local:
        from long_local_transfer_math import columns as long_columns, contrasts as long_contrasts
        old = H/'mature-transfer-evaluation-v1'/key
        oldfine = bound(old, 'fine-recall.f64.npy')
        np.testing.assert_array_equal(coverage, bound(old, 'source-route-coverage.f64.npy'))
        np.testing.assert_array_equal(scores['mature_fine15'][:, 1:], bound(old, 'mature_fine15-recall.f64.npy')[:, 1:])
        delta = long_contrasts(fine, oldfine, scores['mature_fine15'], scores['flat263_long'])
        inference_columns, inference_seed = long_columns(), 202610183300
        for label, value in [('local100-fine-recall.f64.npy', fine), ('local33-fine-recall.f64.npy', oldfine)]:
            np.save(folder/label, value)
    else:
        delta = contrasts(scores)
        inference_columns, inference_seed = columns(), 202610183000
    for f, value in [('per-view-raw.f32.npy', views), ('fine-recall.f64.npy', fine),
                     ('source-route-coverage.f64.npy', coverage), ('route.u8.npy', route),
                     ('mature_fine15-recall.f64.npy', scores['mature_fine15']), ('query-delta.f64.npy', delta)]:
        np.save(folder/f, value)
    inference = analyze(name, key, delta, inference_columns, inference_seed, folder)
    record = {'status': 'complete', 'utc': now(), 'name': name, 'dimension': d,
        'means': {k: v.mean(0).tolist() for k, v in scores.items()}, 'inference': inference,
        'fine_means': fine.mean(0).tolist(), 'mean_source_route_coverage': float(coverage.mean()),
        'policy_nonmonotone_query_fraction': float(np.mean(np.any(np.diff(scores['mature_fine15'], axis=1) < -1e-13, axis=1))),
        'checks': checks, 'projection_seconds': projection_seconds, 'score_seconds': score_seconds,
        'files': {p.name: sha(p) for p in folder.glob('*.npy')},
        'bindings': {str(p): sha(p) for p in [parent/'complete.json', local/'complete.json', source/'complete.json',
            windows/'complete.json', fitroot/'complete.json', global_source/'complete.json', truth_root/'complete.json',
            large/'complete.json', H/'zoom-evaluation-v1'/key/'complete.json', H/'static-evaluation-v2'/key/'complete.json']},
        'seconds': time.monotonic()-tick,
        'scope': 'Exact fixed recipe transfer to additional representations, using their exposed development queries. Not fresh confirmation or a nested single map.'}
    write(folder/'complete.json', record)
    if long_local:
        record['long_local'] = {'local_epochs': 100, 'old_fine_means': oldfine.mean(0).tolist(),
            'coverage_and_broad_policy_bitexact': True, 'old_evaluation_sha256': sha(old/'complete.json')}
        record['bindings'][str(old/'complete.json')] = sha(old/'complete.json')
        write(folder/'complete.json', record)
        from long_local_transfer_math import bytes_guard as long_guard
        long_guard()
    else:
        bytes_guard()
    return {'name': name, 'dimension': d, 'seconds': record['seconds'], 'receipt_sha256': sha(folder/'complete.json')}


def run():
    tick = time.monotonic()
    out = Path(os.environ['TRANSFER_OUT'])
    intent = read(H/'mature-transfer-intent-v1.json')
    write(out/'intent.json', intent)
    cases = [(n, d) for n in intent['panels'] for d in [2, 3]]
    results = [one(*cases[0], str(out))]
    gate = timing_gate(results[0]['seconds'], sum(d/2 for _, d in cases[1:]), 2, 3600)
    write(out/'first-case-timing.json', {'status': 'passed', 'utc': now(), **gate})
    with ProcessPoolExecutor(max_workers=2, mp_context=mp.get_context('spawn')) as pool:
        futures = [pool.submit(one, n, d, str(out)) for n, d in cases[1:]]
        for future in as_completed(futures):
            results.append(future.result())
            write(out/'progress.json', {'status': 'mature_transfer_evaluation', 'utc': now(), 'complete': len(results), 'total': 8})
    write(out/'summary.json', {'status': 'complete', 'utc': now(), 'cases': results,
        'seconds': time.monotonic()-tick, 'first_case_timing_gate': gate, 'artifact_bytes': bytes_guard()})


if __name__ == '__main__':
    run()
