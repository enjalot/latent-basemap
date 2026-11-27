"""Split recall into retained primary truth and newly eligible extra truth."""
import numpy as np
from scipy.spatial import cKDTree
from score_math import map_recall


def decomposition(reference, queries, offsets, indices, mass, nprimary, budgets, workers=2):
    reference, queries = np.asarray(reference, np.float64), np.asarray(queries, np.float64)
    assert 0 <= nprimary <= len(reference) and min(budgets) > 0
    shape = (len(queries), len(budgets))
    if not len(reference):
        assert len(indices) == len(mass) == 0 and np.all(offsets == 0)
        return (*[np.zeros(shape) for _ in range(4)],
                [{'budget': b, 'effective_budget': 0, 'empty_view': True} for b in budgets])
    effective = [min(b, len(reference)) for b in budgets]
    tree, primary_tree = cKDTree(reference), cKDTree(reference[:nprimary])
    distances, _ = tree.query(queries, k=effective, workers=workers)
    total_score, primary_score, extra_score, extra_share = [np.empty(shape) for _ in range(4)]
    diagnostics = []
    for bi, budget in enumerate(budgets):
        effective_budget = effective[bi]
        cut = distances[:, bi]
        eps = 8*np.finfo(np.float64).eps*np.maximum(1, cut)
        inner, outer = cut-eps, cut+eps
        inside = tree.query_ball_point(queries, np.maximum(inner, 0), return_length=True, workers=workers)
        inside[inner < 0] = 0
        total = tree.query_ball_point(queries, outer, return_length=True, workers=workers)
        p_inside = primary_tree.query_ball_point(queries, np.maximum(inner, 0), return_length=True, workers=workers)
        p_inside[inner < 0] = 0
        p_total = primary_tree.query_ball_point(queries, outer, return_length=True, workers=workers)
        assert np.all(inside <= effective_budget) and np.all(total >= effective_budget) and np.all(total > inside)
        boundary = (effective_budget-inside)/(total-inside)
        extra_share[:, bi] = ((inside-p_inside)+boundary*((total-inside)-(p_total-p_inside)))/effective_budget
        for q in range(len(queries)):
            lo, hi = offsets[q:q+2]
            selected, weights = indices[lo:hi], mass[lo:hi]
            distance = np.linalg.norm(reference[selected]-queries[q], axis=1)
            credit = np.where(distance <= inner[q], 1., np.where(distance <= outer[q], boundary[q], 0.))
            is_primary = selected < nprimary
            total_score[q, bi] = np.dot(weights, credit)/15
            primary_score[q, bi] = np.dot(weights[is_primary], credit[is_primary])/15
            extra_score[q, bi] = np.dot(weights[~is_primary], credit[~is_primary])/15
        diagnostics.append({'budget': budget, 'effective_budget': effective_budget,
                            'unfilled_slots': budget-effective_budget, 'queries_with_ties': int(np.sum(total-inside > 1)),
                            'largest_tie': int(np.max(total-inside))})
    np.testing.assert_allclose(primary_score+extra_score, total_score, rtol=0, atol=2e-13)
    assert extra_share.min() >= -2e-13 and extra_share.max() <= 1+2e-13
    return total_score, primary_score, extra_score, extra_share, diagnostics


def witness(reference, queries, offsets, indices, mass, nprimary, budgets, observed, count=8):
    reference, queries = np.asarray(reference, np.float64), np.asarray(queries, np.float64)
    if not len(reference):
        assert len(indices) == len(mass) == 0 and all(np.all(v == 0) for v in observed)
        return {'empty_reference_view': True, 'all_credit_zero': True}
    selected = np.unique(np.linspace(0, len(queries)-1, min(count, len(queries))).astype(int))
    maximum, budget_error = 0., 0.
    for q in selected:
        distances = np.sqrt(np.sum((reference-queries[q])**2, axis=1))
        lo, hi = offsets[q:q+2]
        for bi, budget in enumerate(budgets):
            effective_budget = min(budget, len(reference))
            cut = np.partition(distances, effective_budget-1)[effective_budget-1]
            eps = 8*np.finfo(float).eps*max(1, cut)
            inside = int(np.count_nonzero(distances <= cut-eps)) if cut-eps >= 0 else 0
            within = int(np.count_nonzero(distances <= cut+eps))
            border = (effective_budget-inside)/(within-inside)
            credits = np.where(distances <= cut-eps, 1., np.where(distances <= cut+eps, border, 0.))
            budget_error = max(budget_error, abs(float(credits.sum())-effective_budget))
            primary = sum(float(mass[j])*float(credits[indices[j]]) for j in range(lo, hi) if indices[j] < nprimary)/15
            extra = sum(float(mass[j])*float(credits[indices[j]]) for j in range(lo, hi) if indices[j] >= nprimary)/15
            all_truth = sum(float(mass[j])*float(credits[indices[j]]) for j in range(lo, hi))/15
            extra_budget = float(credits[nprimary:].sum())/effective_budget
            expected = np.asarray([all_truth, primary, extra, extra_budget])
            actual = np.asarray([v[q, bi] for v in observed])
            maximum = max(maximum, float(abs(expected-actual).max()))
            np.testing.assert_allclose(actual, expected, atol=2e-13, rtol=0)
    assert budget_error < 2e-10
    return {'query_rows': selected.tolist(), 'max_scalar_decomposition_error': maximum,
            'max_fractional_budget_error': budget_error, 'full_FP64_distances': True}


def fixture():
    records = []
    budgets = [1, 3, 4, 8]
    for d in [2, 3]:
        primary = np.zeros((8, d)); primary[:, 0] = np.arange(1, 9)
        extra = np.zeros((4, d)); extra[:, 0] = [0, .25, 2, 8]
        points = np.concatenate([primary, extra])
        queries = np.zeros((3, d)); queries[1, 0] = 2; queries[2, 1] = 1
        indices = np.tile([1, 7, 8, 10], 3).astype(np.int32)
        mass = np.tile([1., .5, 1., .5], 3)
        offsets = np.arange(0, 13, 4, dtype=np.int64)
        result = decomposition(points, queries, offsets, indices, mass, 8, budgets, workers=1)
        check = witness(points, queries, offsets, indices, mass, 8, budgets, result[:4], count=3)
        original, _ = map_recall(primary, queries, np.arange(0, 7, 2, dtype=np.int64),
                                 np.tile([1, 7], 3), np.tile([1., .5], 3), workers=1, budgets=budgets)
        new, _ = map_recall(points, queries, offsets, indices, mass, workers=1, budgets=budgets)
        np.testing.assert_array_equal(result[0], new)
        displaced = original-result[1]
        assert displaced.min() >= -2e-13 and displaced.max() > 0 and result[2].max() > 0
        np.testing.assert_allclose(new-original, result[2]-displaced, rtol=0, atol=2e-13)
        empty = decomposition(primary, queries, np.arange(0, 7, 2, dtype=np.int64),
                              np.tile([1, 7], 3), np.tile([1., .5], 3), 8, budgets, workers=1)
        np.testing.assert_array_equal(empty[0], original)
        assert np.all(empty[2] == 0) and np.all(empty[3] == 0)
        records.append({'dimension': d, 'tie_mass_and_missing_truth': True, 'both_gain_and_displacement': True,
                        'no_extra_points_identity': True, 'score_math_bitexact': True, 'witness': check})
    return {'status': 'passed', 'fixtures': records}
