"""Coordinate routing versus source-majority routing with fixed local fits."""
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
from score_math import BUDGETS
from followup_stats import analyze
from scaled_math import bound, view_scores, placement_check
from coordinate_routing_math import ROUTERS


def one(name, d, out):
    numba.set_num_threads(2)
    with threadpool_limits(limits=2):
        return inner(name, d, Path(out))


def inner(name, d, out):
    tick = time.monotonic()
    key = f'{name}-{d}d'
    folder = out/key
    folder.mkdir()
    source = H/'coordinate-routing-source-v1'/key
    sr = read(source/'complete.json')
    old = H/'zoom-evaluation-v1'/key
    oldr = read(old/'complete.json')
    neighbors = H/'zoom-neighbors-v1'/key
    nr = read(neighbors/'complete.json')
    assert sha(neighbors/'complete.json') == sr['old_neighbor_receipt_sha256'] == oldr['zoom_neighbor_receipt_sha256']
    assert sha(neighbors/'route.u8.npy') == nr['route_sha256']
    oldroute = np.load(neighbors/'route.u8.npy')
    routes = {a: bound(source, f'{a}-route.u8.npy', sr) for a in ROUTERS}
    oldviews = bound(old, 'per-view-raw.f32.npy', oldr)
    hard = bound(old, 'fine-recall.f64.npy', oldr)
    oldcoverage = bound(old, 'source-route-coverage.f64.npy', oldr)
    fitroot = H/'local-maps-v2'/key
    fr = read(fitroot/'complete.json')
    static = H/'static-evaluation-v2'/key
    st = read(static/'complete.json')
    assert sha(static/'complete.json') == sr['static_receipt_sha256']
    truth = H/'source-search-v1'/name
    tr = read(truth/'complete.json')
    assert sha(truth/'complete.json') == oldr['source_search_receipt_sha256'] == nr['source_search_receipt_sha256']
    assert tr['role_receipt_sha256'] == sr['role_receipt_sha256']
    ip, ids, mass = (bound(truth, p, tr) for p in ['truth-indptr.i64.npy', 'truth-indices.i32.npy', 'truth-weights.f64.npy'])
    nref, nq = 262144, 2048
    views = {a: np.empty_like(oldviews) for a in ROUTERS}
    fine = {a: np.empty_like(hard) for a in ROUTERS+['exclusive_replay']}
    coverage = {a: np.empty(nq) for a in fine}
    seen = {a: np.zeros(nq, np.uint8) for a in fine}
    seen_points = {a: np.zeros(nref+nq, np.uint8) for a in ROUTERS}
    windows, changed_projection_seconds = [], 0.
    for w in range(16):
        guard()
        root = source/f'w{w:02d}'
        wr = read(root/'complete.json')
        assert wr == sr['windows'][w]
        coordinate = bound(fitroot, f'w{w:02d}-raw.f32.npy', fr)
        positions = bound(root, 'changed-positions.i32.npy', wr)
        expected = np.flatnonzero((oldroute != w) & ((routes[ROUTERS[0]] == w) | (routes[ROUTERS[1]] == w)))
        np.testing.assert_array_equal(positions, expected)
        nn, cos = bound(root, 'nearest.i32.npy', wr), bound(root, 'cosine.f64.npy', wr)
        chosen, expected_points, changed_canary = placement_check(coordinate, nn, cos)
        start = time.monotonic()
        changed = project(coordinate, nn, cos, batch=256, parallel=True)
        changed_projection_seconds += time.monotonic()-start
        np.testing.assert_array_equal(changed[chosen], expected_points)
        oldpart = neighbors/f'w{w:02d}'
        opr = read(oldpart/'complete.json')
        oldpositions = bound(oldpart, 'assigned-positions.i32.npy', opr)
        on, oc = bound(oldpart, 'nearest.i32.npy', opr), bound(oldpart, 'cosine.f64.npy', opr)
        witness_ids, witness_points, old_canary = placement_check(coordinate, on, oc)
        np.testing.assert_array_equal(oldviews[oldpositions[witness_ids]], witness_points)
        inverse = np.full(nref+nq, -1, np.int32)
        inverse[positions] = np.arange(len(positions))
        refids = np.flatnonzero(oldroute[:nref] == w)
        qids = np.flatnonzero(oldroute[nref:] == w)
        diagnostics = {}
        if len(qids):
            values, cov, diag = view_scores(refids, oldviews[refids], qids, oldviews[nref+qids], ip, ids, mass)
            np.testing.assert_array_equal(values, hard[qids])
            np.testing.assert_array_equal(cov, oldcoverage[qids])
            fine['exclusive_replay'][qids], coverage['exclusive_replay'][qids] = values, cov
            seen['exclusive_replay'][qids] += 1
            diagnostics['exclusive_replay'] = diag
        populations = {}
        for a in ROUTERS:
            assigned = np.flatnonzero(routes[a] == w)
            points = oldviews[assigned].copy()
            moved = oldroute[assigned] != w
            assert np.all(inverse[assigned[moved]] >= 0)
            points[moved] = changed[inverse[assigned[moved]]]
            np.testing.assert_array_equal(points[~moved], oldviews[assigned[~moved]])
            views[a][assigned] = points
            seen_points[a][assigned] += 1
            refids, qids = assigned[assigned < nref], assigned[assigned >= nref]-nref
            count = len(refids)
            populations[a] = {'references': count, 'queries': len(qids), 'changed_inputs': int(moved.sum())}
            if len(qids):
                values, cov, diag = view_scores(refids, points[:count], qids, points[count:], ip, ids, mass)
                fine[a][qids], coverage[a][qids] = values, cov
                seen[a][qids] += 1
                diagnostics[a] = diag
        windows.append({'window': w, 'populations': populations, 'changed_placement_canary': changed_canary,
                        'old_actual_placement_replay_canary': old_canary, 'changed_union_rows': len(positions),
                        'score_audits': diagnostics, 'source_receipt_sha256': sha(root/'complete.json'),
                        'fit_coordinates_sha256': sha(fitroot/f'w{w:02d}-raw.f32.npy')})
        write(folder/'progress.json', {'status': 'coordinate_routing_comparisons', 'utc': now(), 'windows_complete': w+1, 'total': 16})
    for a in fine:
        assert np.all(seen[a] == 1) and np.isfinite(fine[a]).all()
        np.save(folder/f'{a}-fine-recall.f64.npy', fine[a])
        np.save(folder/f'{a}-coverage.f64.npy', coverage[a])
    for a in ROUTERS:
        assert np.all(seen_points[a] == 1) and np.isfinite(views[a]).all()
        np.save(folder/f'{a}-per-view-raw.f32.npy', views[a])
    np.testing.assert_array_equal(fine['exclusive_replay'], hard)
    parent, flat = bound(static, 'parent100-recall.f64.npy', st), bound(static, 'whole250-recall.f64.npy', st)
    policies = {a: np.column_stack([fine[a][:, 0], parent[:, 1:]]) for a in ROUTERS}
    columns, deltas = [], []
    for a in ROUTERS:
        for j, b in enumerate([15, 250]):
            columns.append({'candidate': a+'_fine', 'control': 'source_majority_fine', 'budget': b})
            deltas.append(fine[a][:, j]-hard[:, j])
    for a in ROUTERS:
        np.save(folder/f'{a}-policy-recall.f64.npy', policies[a])
        for j, b in enumerate(BUDGETS):
            columns.append({'candidate': a+'_fine15_policy', 'control': 'whole250', 'budget': b})
            deltas.append(policies[a][:, j]-flat[:, j])
    delta = np.column_stack(deltas)
    assert delta.shape == (2048, 12)
    np.save(folder/'query-delta.f64.npy', delta)
    inference = analyze(name, key, delta, columns, 202610182200, folder)
    r = {'status': 'complete', 'utc': now(), 'name': name, 'dimension': d,
         'fine_means': {a: values.mean(0).tolist() for a, values in fine.items()},
         'mean_coverage': {a: float(values.mean()) for a, values in coverage.items()},
         'covered_but_not_retrieved_mass': {a: (coverage[a][:, None]-fine[a]).mean(0).tolist() for a in fine},
         'policy_means': {a: values.mean(0).tolist() for a, values in policies.items()}, 'whole250_means': flat.mean(0).tolist(),
         'route_disagreement_with_source_majority': {a: {'references': float(np.mean(routes[a][:nref] != oldroute[:nref])),
                                                         'queries': float(np.mean(routes[a][nref:] != oldroute[nref:]))} for a in ROUTERS},
         'inference': inference, 'windows': windows, 'original_scores_and_coverage_replayed_exactly': True,
         'changed_projection_seconds_shared_union': changed_projection_seconds,
         'changed_neighbor_search_seconds_shared_union': sum(w['seconds'] for w in sr['windows']),
         'policy_training_row_epochs': fr['total_parent_plus_local_row_epochs'],
         'coordinates_and_route_bytes_per_million_per_policy': 1000000*(2*d*4+1),
         'query_placement_requirement': 'Parent placement followed by one fine placement; parent required even for a fine-only request.',
         'router_sha256': sr['router_sha256'], 'source_receipt_sha256': sha(source/'complete.json'),
         'local_fit_receipt_sha256': sha(fitroot/'complete.json'), 'old_zoom_receipt_sha256': sha(old/'complete.json'),
         'static_receipt_sha256': sha(static/'complete.json'), 'truth_receipt_sha256': sha(truth/'complete.json'),
         'files': {p.name: sha(p) for p in folder.glob('*.npy')}, 'seconds': time.monotonic()-tick,
         'scope': 'Fixed coordinate routers; changed view membership and placement context together. Original development roles and source truth; no camera-frustum or full-corpus guarantee.'}
    assert r['policy_training_row_epochs'] == 250*65536
    write(folder/'complete.json', r)
    return {'name': name, 'dimension': d, 'receipt_sha256': sha(folder/'complete.json')}


def run():
    tick = time.monotonic()
    out = Path(os.environ['TRANSFER_OUT'])
    intent = read(H/'coordinate-routing-intent-v1.json')
    write(out/'intent.json', intent)
    records = []
    with ProcessPoolExecutor(max_workers=4, mp_context=mp.get_context('spawn')) as pool:
        futures = [pool.submit(one, n, d, str(out)) for n in intent['panels'] for d in intent['dimensions']]
        for future in as_completed(futures):
            records.append(future.result())
            write(out/'progress.json', {'status': 'coordinate_routing_cases', 'utc': now(), 'complete': len(records), 'total': 16})
    write(out/'summary.json', {'status': 'complete', 'utc': now(), 'seconds': time.monotonic()-tick, 'cases': records})


if __name__ == '__main__':
    run()
