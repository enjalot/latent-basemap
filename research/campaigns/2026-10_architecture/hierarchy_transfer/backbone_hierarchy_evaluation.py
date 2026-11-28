"""Fixed stronger-parent views, equal-work flat map, and transition diagnostics."""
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
from score_math import map_recall, audit
from followup_stats import analyze
from backbone_hierarchy_math import PART, PREFIX, SEED, BUDGETS, columns, contrasts, old_fine, bytes_guard


def one(name, d, output):
    numba.set_num_threads(2)
    with threadpool_limits(limits=2): return inner(name, d, Path(output))


def inner(name, d, out):
    tick = time.monotonic(); key = f'{name}-{d}d'; folder = out/key; folder.mkdir()
    bindings = {}

    def receipt(root):
        p = root/'complete.json'; bindings[str(p)] = sha(p); r = read(p)
        assert r['status'] == 'complete'; return r

    parent, source, local, flatroot = [H/(PREFIX+x+'-v1')/key for x in ['parents', 'source', 'maps', 'flat']]
    pr, sr, lr, flatrecord = [receipt(p) for p in [parent, source, local, flatroot]]
    assert sr['parent_receipt_sha256'] == lr['parent_receipt_sha256'] == sha(parent/'complete.json')
    assert lr['source_receipt_sha256'] == sha(source/'complete.json')
    large = H/'large-evaluation-v1'/key; er = receipt(large)
    search = H/'large-source-search-v1'/name; gr = receipt(search)
    truthroot = H/'source-search-v1'/name; tr = receipt(truthroot)
    assert gr['unchanged_truth_receipt_sha256'] == sha(truthroot/'complete.json')
    assert er['source_receipt_sha256'] == sr['source_receipt_sha256'] == sha(search/'complete.json')
    assert er['fit_receipt_sha256'] == pr['large_fit_receipt_sha256']
    assert gr['role_receipt_sha256'] == sr['role_receipt_sha256'] == sha(H/'evaluation-panels-v1'/name/'complete.json')
    truth = [bound(truthroot, f, tr) for f in ['truth-indptr.i64.npy', 'truth-indices.i32.npy', 'truth-weights.f64.npy']]
    parent_points = bound(large, 'flat263-long-projected.f32.npy', er)
    scores = {'flat263_long': bound(large, 'flat263-long-recall.f64.npy', er)}

    fixed = bound(flatroot, 'flat413-long.f32.npy', flatrecord)
    nn, cosine = bound(search, 'nearest-support.i32.npy', gr), bound(search, 'support-cosine.f64.npy', gr)
    chosen, expected, flat_check = placement_check(fixed, nn, cosine)
    start = time.monotonic()
    def progress(done, total):
        write(folder/'progress.json', {'status': 'flat413_projection', 'utc': now(), 'complete': done, 'total': total})
    points = project(fixed, nn, cosine, batch=256, parallel=True, progress=progress)
    flat_projection_seconds = time.monotonic()-start
    np.testing.assert_array_equal(points[chosen], expected)
    np.save(folder/'flat413-long-projected.f32.npy', points)
    start = time.monotonic(); flat, ties = map_recall(points[:262144], points[262144:], *truth, workers=2)
    flat_witness = audit(points[:262144], points[262144:], *truth, flat)
    flat_score_seconds = time.monotonic()-start; scores['flat413_long'] = flat
    del points, nn, cosine

    windows, fits = source/PART, local/PART; wr, fr = receipt(windows), receipt(fits)
    assert sha(windows/'complete.json') == sr['allocation_receipts'][PART] == fr['source_receipt_sha256']
    assert sha(fits/'complete.json') == lr['allocation_receipts'][PART]
    route = bound(windows, 'route.u8.npy', wr); assert len(route) == 264192
    views = np.empty((264192, d), np.float32)
    fine, coverage = np.empty((2048, 2)), np.empty(2048)
    seen, seenq = np.zeros(264192, np.uint8), np.zeros(2048, np.uint8)
    query_shift = np.empty(2048); reference_shift = np.empty(262144)
    coarse = bound(parent, 'parent263.f32.npy', pr).astype(np.float64)
    radius = np.sqrt(np.mean(np.sum((coarse-coarse.mean(0))**2, axis=1)))
    checks, projection_seconds, score_seconds = [], 0., 0.
    for window in range(16):
        guard(); root = windows/f'w{window:02d}'; r = receipt(root)
        assert r == wr['windows'][window] and fr['fits'][window]['graph_receipt_sha256'] == sha(root/'complete.json')
        positions = bound(root, 'assigned-positions.i32.npy', r)
        np.testing.assert_array_equal(positions, np.flatnonzero(route == window))
        fixed = bound(fits, f'w{window:02d}-raw.f32.npy', fr)
        nn, cosine = bound(root, 'nearest.i32.npy', r), bound(root, 'support-cosine.f64.npy', r)
        chosen, expected, check = placement_check(fixed, nn, cosine)
        start = time.monotonic(); points = project(fixed, nn, cosine, batch=256, parallel=True)
        projection_seconds += time.monotonic()-start
        np.testing.assert_array_equal(points[chosen], expected)
        views[positions] = points; seen[positions] += 1
        refs, qids = positions[positions < 262144], positions[positions >= 262144]-262144
        count = len(refs); np.testing.assert_array_equal(positions[:count], refs)
        if len(qids):
            start = time.monotonic()
            fine[qids], coverage[qids], witness = view_scores(refs, points[:count], qids, points[count:], *truth)
            score_seconds += time.monotonic()-start; seenq[qids] += 1
        else: witness = {'no_queries': True}
        transform = fr['fits'][window]['alignment']
        aligned = transform['scale']*points.astype(np.float64)@np.asarray(transform['rotation'])+np.asarray(transform['offset'])
        shifts = np.linalg.norm(aligned-parent_points[positions], axis=1)/radius
        reference_shift[refs] = shifts[:count]; query_shift[qids] = shifts[count:]
        checks.append({'window': window, 'references': count, 'queries': len(qids), 'placement_check': check,
            'production_witnesses_bitexact': True, 'score_audit': witness,
            'source_receipt_sha256': sha(root/'complete.json'), 'fit_coordinates_sha256': sha(fits/f'w{window:02d}-raw.f32.npy')})
        write(folder/'progress.json', {'status': 'backbone_fine_projection', 'utc': now(), 'complete': window+1, 'total': 16})
    np.testing.assert_array_equal(seen, np.ones_like(seen)); np.testing.assert_array_equal(seenq, np.ones_like(seenq))
    assert np.isfinite(views).all() and np.isfinite(fine).all()
    oldroot, oldfile = old_fine(name, d); oldr = receipt(oldroot)
    scores['fine200'] = bound(oldroot, oldfile, oldr); scores['fine263'] = fine
    scores['backbone_fine15'] = np.column_stack([fine[:, 0], scores['flat263_long'][:, 1:]])
    np.testing.assert_array_equal(scores['backbone_fine15'][:, 1:], scores['flat263_long'][:, 1:])
    delta = contrasts(scores); assert delta.shape == (2048, 11)
    for label, values in scores.items(): np.save(folder/f'{label}-recall.f64.npy', values)
    for f, values in [('per-view-raw.f32.npy', views), ('route.u8.npy', route), ('source-route-coverage.f64.npy', coverage),
        ('query-delta.f64.npy', delta), ('query-transition-shift.f64.npy', query_shift), ('reference-transition-shift.f64.npy', reference_shift)]:
        np.save(folder/f, values)
    inference = analyze(name, key, delta, columns(), SEED, folder)
    transition = np.diff(scores['backbone_fine15'], axis=1)
    write(folder/'complete.json', {'status': 'complete', 'utc': now(), 'name': name, 'dimension': d,
        'references': 262144, 'queries': 2048, 'inference': inference, 'means': {k: v.mean(0).tolist() for k, v in scores.items()},
        'checks': checks, 'flat_placement_check': flat_check, 'flat_distance_audit': flat_witness, 'flat_ties': ties,
        'fine_projection_seconds': projection_seconds, 'fine_score_seconds': score_seconds,
        'flat_projection_seconds': flat_projection_seconds, 'flat_score_seconds': flat_score_seconds,
        'broad_policy_identity_with_flat263': True, 'mean_source_route_coverage': float(coverage.mean()),
        'policy_nonmonotone_query_fraction': float(np.mean(np.any(transition < -1e-13, axis=1))),
        'transitions': [{'from_budget': a, 'to_budget': b, 'loss_fraction': float(np.mean(transition[:, j] < -1e-13)),
            'mean_delta': float(transition[:, j].mean()), 'quantiles': np.quantile(transition[:, j], [0, .05, .5, .95, 1]).tolist()}
            for j, (a, b) in enumerate(zip(BUDGETS[:-1], BUDGETS[1:]))],
        'geometry_transition': {'alignment': 'Training-only similarity; no query fitting or clipping', 'parent_RMS_radius': float(radius),
            'query_shift_quantiles': np.quantile(query_shift, [0, .1, .5, .9, .95, 1]).tolist(),
            'reference_shift_quantiles': np.quantile(reference_shift, [0, .1, .5, .9, .95, 1]).tolist()},
        'bindings': bindings, 'files': {p.name: sha(p) for p in folder.glob('*.npy')}, 'seconds': time.monotonic()-tick,
        'scope': 'Fixed development study. Parent263 versus parent200 changes training, partitions, local initialization and routing together. Fine15/global263 is a multiview policy, not a nested single map or continuous-zoom guarantee. Flat413 matches total training row-epochs, not edges, search or projection work.'})
    bytes_guard()
    return {'name': name, 'dimension': d, 'seconds': time.monotonic()-tick, 'receipt_sha256': sha(folder/'complete.json')}


def run():
    tick = time.monotonic(); out = Path(os.environ['TRANSFER_OUT']); intent = read(H/'backbone-hierarchy-intent-v1.json')
    write(out/'intent.json', intent)
    for stage in [PREFIX+x+'-v1' for x in ['parents', 'source', 'maps', 'flat']]:
        t = read(H/stage/'terminal.json'); assert t['status'] == 'complete' and t['summary_sha256'] == sha(H/stage/'summary.json')
    cases = [(n, d) for n in intent['panels'] for d in [2, 3]]
    records = [one(*cases[0], str(out))]
    gate = timing_gate(records[0]['seconds'], sum(d/2 for _, d in cases[1:]), 2, 10800)
    write(out/'first-case-timing.json', {'status': 'passed', 'utc': now(), **gate})
    with ProcessPoolExecutor(max_workers=2, mp_context=mp.get_context('spawn')) as pool:
        futures = [pool.submit(one, n, d, str(out)) for n, d in cases[1:]]
        for future in as_completed(futures):
            records.append(future.result())
            write(out/'progress.json', {'status': 'backbone_evaluation', 'utc': now(), 'complete': len(records), 'total': 16})
    write(out/'summary.json', {'status': 'complete', 'utc': now(), 'cases': records,
        'seconds': time.monotonic()-tick, 'first_case_timing_gate': gate, 'artifact_bytes': bytes_guard(), 'fresh_roles_closed': True})


if __name__ == '__main__':
    with threadpool_limits(limits=2): run()
