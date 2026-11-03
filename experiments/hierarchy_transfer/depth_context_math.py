"""Count-matched secondary reference views in the fixed nested64 maps."""
import math
import numpy as np
from common import H, guard
from depth_resolution_math import N, Q, BUDGETS, Inputs
from depth_wide_math import allocated
from score_math import map_recall, audit

PREFIX = 'depth-context-'
SEED = 202610196900
SHUFFLE_SEED = 202610196800
PAIRS = [('target', 'exclusive64'), ('shuffled', 'exclusive64'),
         ('target', 'shuffled'), ('target', 'fine16'),
         ('target_policy', 'flat413'), ('target_three', 'flat563')]


def columns():
    return [dict(candidate=c, control=k, budget=b) for c, k in PAIRS for b in BUDGETS]


def secondary_routes(primary, votes, dimension):
    assert votes.shape == (len(primary), 4)
    np.testing.assert_array_equal(votes.argmax(1), primary % 4)
    residual = votes.copy(); residual[np.arange(len(primary)), primary % 4] = -1
    child = residual.argmax(1); eligible = residual[np.arange(len(primary)), child] > 0
    target = np.full(len(primary), -1, np.int16)
    target[eligible] = 4*(primary[eligible].astype(np.int16)//4)+child[eligible]
    shuffled = target.copy()
    for owner in range(64):
        rows = np.flatnonzero(eligible & (primary == owner))
        rng = np.random.default_rng(SHUFFLE_SEED+1000*dimension+owner)
        shuffled[rows] = target[rows][rng.permutation(len(rows))]
        np.testing.assert_array_equal(np.sort(shuffled[rows]), np.sort(target[rows]))
    for route in [target, shuffled]:
        assert np.all(route[eligible] != primary[eligible])
        np.testing.assert_array_equal(route[eligible]//4, primary[eligible]//4)
    np.testing.assert_array_equal(np.bincount(target[eligible], minlength=64),
                                  np.bincount(shuffled[eligible], minlength=64))
    return target, shuffled


def bytes_guard(admission=False):
    guard()
    used = allocated([p for p in H.glob(PREFIX+'*') if p.is_dir()])
    assert used < .2*2**30, 'Depth-context 0.2GiB artifact cap'
    if admission:
        wide = allocated([p for p in H.glob('depth-wide-*') if p.is_dir()])
        total = allocated([H]); reserved = max(0, .4*2**30-wide)+100*2**20
        assert total+max(0, .2*2**30-used)+reserved < 80*2**30
        return dict(campaign_bytes=total, context_bytes=used, wide_bytes=wide,
                    remaining_wide_and_other_closure_reserve_bytes=int(reserved),
                    context_allowance_bytes=int(.2*2**30))
    return used


def view_scores(refids, coordinates, old_count, queryids, queries, truth,
                nref=N, budgets=BUDGETS, witnesses=2):
    assert len(refids) == len(coordinates) == len(np.unique(refids))
    assert 0 <= old_count <= len(refids)
    inverse = np.full(nref, -1, np.int32); inverse[refids] = np.arange(len(refids))
    ip, ids, mass = truth
    offsets, selected, weights, old_weights, coverage = [0], [], [], [], []
    for q in queryids:
        lo, hi = ip[q:q+2]; local = inverse[ids[lo:hi]]; keep = local >= 0
        selected.extend(local[keep]); weights.extend(mass[lo:hi][keep])
        old_weights.extend(mass[lo:hi][keep]*(local[keep] < old_count))
        offsets.append(len(selected)); coverage.append(math.fsum(mass[lo:hi][keep])/15)
    coverage = np.asarray(coverage)
    if not len(refids):
        values = np.zeros((len(queryids), len(budgets)))
        return values, values.copy(), coverage, dict(empty_view=True)
    ip = np.asarray(offsets, np.int64); ids = np.asarray(selected, np.int32)
    effective = [min(b, len(refids)) for b in budgets]
    arrays, checks = [], []
    for weight in [weights, old_weights]:
        weight = np.asarray(weight, np.float64)
        values, ties = map_recall(coordinates, queries, ip, ids, weight, workers=2, budgets=effective)
        check = audit(coordinates, queries, ip, ids, weight, values,
                      count=min(witnesses, len(queryids)), budgets=effective)
        arrays.append(values); checks.append(dict(ties=ties, geometry=check))
    assert np.all(arrays[1] <= arrays[0]+1e-13) and np.all(arrays[0] <= coverage[:, None]+1e-13)
    return *arrays, coverage, dict(effective_budgets=effective, total_and_old_truth_checks=checks)


def scalar_view(refids, coordinates, old_count, queryids, queries, truth,
                total_scores, old_scores, budgets=BUDGETS):
    ip, ids, weights = truth; maximum = 0.
    lookup = {int(x): i for i, x in enumerate(refids)}
    for j, q in enumerate(queryids):
        if not len(refids):
            np.testing.assert_array_equal(total_scores[j], 0); np.testing.assert_array_equal(old_scores[j], 0)
            continue
        distances = np.sqrt(np.sum((coordinates.astype(np.float64)-queries[j].astype(np.float64))**2, axis=1))
        for bi, requested in enumerate(budgets):
            b = min(requested, len(refids)); cutoff = float(np.partition(distances, b-1)[b-1])
            epsilon = 8*np.finfo(float).eps*max(1., cutoff)
            below = np.count_nonzero(distances <= cutoff-epsilon) if cutoff >= epsilon else 0
            boundary = np.count_nonzero(distances <= cutoff+epsilon)-below; fraction = (b-below)/boundary
            values, old_values = [], []
            for index, weight in zip(ids[ip[q]:ip[q+1]], weights[ip[q]:ip[q+1]]):
                position = lookup.get(int(index))
                if position is None: continue
                distance = distances[position]
                credit = 1. if distance <= cutoff-epsilon else fraction if distance <= cutoff+epsilon else 0.
                value = float(weight)*credit/15; values.append(value)
                if position < old_count: old_values.append(value)
            maximum = max(maximum, abs(math.fsum(values)-total_scores[j, bi]), abs(math.fsum(old_values)-old_scores[j, bi]))
    assert maximum <= 1e-13
    return dict(query_rows=len(queryids), scalar_cells=2*len(queryids)*len(budgets), maximum_error=maximum)


def qualify():
    rng = np.random.default_rng(SEED); records = []
    votes = rng.integers(0, 4, size=(512, 4), dtype=np.int16)
    votes[:4] = [[8, 0, 0, 0], [4, 4, 0, 0], [3, 3, 3, 3], [0, 0, 0, 12]]
    primary = (4*(np.arange(512) % 16)+votes.argmax(1)).astype(np.uint8)
    target, shuffled = secondary_routes(primary, votes, 2)
    for row in range(len(primary)):
        candidates = sorted((i for i in range(4) if i != primary[row] % 4), key=lambda i: (-votes[row, i], i))
        child = candidates[0]
        assert target[row] == (4*(primary[row]//4)+child if votes[row, child] > 0 else -1)
    nref, nq = 41, 7
    truth = (np.arange(0, 30*(nq+1), 30, dtype=np.int64), np.tile(np.arange(30, dtype=np.int32), nq), np.full(30*nq, .5))
    for dimension in [2, 3]:
        for tied in [False, True]:
            points = rng.normal(size=(nref, dimension)).astype(np.float32)
            queries = rng.normal(size=(nq, dimension)).astype(np.float32)
            if tied: points[:] = 0; queries[:] = 0
            for count in [0, 3, 23, 41]:
                refids = np.arange(count, dtype=np.int32); old_count = count//2
                values, old, coverage, _ = view_scores(refids, points[refids], old_count, np.arange(nq), queries, truth, nref=nref)
                check = scalar_view(refids, points[refids], old_count, np.arange(nq), queries, truth, values, old)
                if tied:
                    expected = np.asarray([min(b, count)/count if count else 0 for b in BUDGETS])
                    np.testing.assert_allclose(values, np.tile(expected*min(count, 30)/30, (nq, 1)), rtol=0, atol=1e-13)
                    np.testing.assert_allclose(old, np.tile(expected*min(old_count, 30)/30, (nq, 1)), rtol=0, atol=1e-13)
                np.testing.assert_allclose(coverage, min(count, 30)/30, rtol=0, atol=1e-13)
                records.append(dict(dimension=dimension, tied=tied, references=count, **check))
    # Adding coordinates at fixed query/primary coordinates cannot improve credit
    # for original truth; shared boundary ties retain fractional credit.
    assert target[0] == -1 and target[1] == 5 and target[2] == 9 and target[3] == -1
    return dict(status='passed', independent_route_rows=512,
                scalar_score_cells=sum(r['scalar_cells'] for r in records), fixtures=records,
                source_fractional_ties=True, map_ties=True, empty_views=True, capped_budgets=True)
