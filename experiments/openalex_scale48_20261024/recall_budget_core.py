"""Invert exact saved-rank recall, retaining unreachable query targets."""
import numpy as np
from .metric_profiles import recall_at


TARGETS = [.25, .50, .75, .90]
TOLERANCE = 1e-12
QUANTILES = [.05, .5, .9, .95]


def inverse(arrays, targets=TARGETS):
    targets = np.asarray(targets, np.float64)
    eligible = np.asarray(arrays['eligible_reference_count'], np.int64)
    full = np.asarray(arrays['full_reference_count_after_self_exclusion'], np.int64)
    assert targets.ndim == 1 and np.all((targets > 0) & (targets <= 1))
    assert eligible.shape == full.shape and np.all((eligible >= 0) & (eligible <= full))
    assert np.all(full > 0)
    coverage = recall_at(arrays, eligible[:, None])[:, 0]
    np.testing.assert_allclose(coverage, arrays['coverage'], rtol=0, atol=TOLERANCE)
    budgets = np.full((len(eligible), len(targets)), -1, np.int64)
    iterations = []
    for j, target in enumerate(targets):
        attainable = coverage + TOLERANCE >= target
        low = np.zeros(len(eligible), np.int64)
        high = np.where(attainable, eligible, 0)
        count = 0
        while np.any(high-low > 1):
            active = high-low > 1
            middle = (low+high)//2
            reaches = recall_at(arrays, middle[:, None])[:, 0] + TOLERANCE >= target
            high = np.where(active & reaches, middle, high)
            low = np.where(active & ~reaches, middle, low)
            count += 1
            assert count <= int(full.max()).bit_length()
        budgets[attainable, j] = high[attainable]
        at = recall_at(arrays, high[:, None])[:, 0]
        before = recall_at(arrays, np.maximum(high-1, 0)[:, None])[:, 0]
        assert np.all(at[attainable]+TOLERANCE >= target)
        assert np.all(before[attainable]+TOLERANCE < target)
        iterations.append(count)
    valid = budgets >= 0
    fractions = np.full(budgets.shape, np.nan)
    fractions[valid] = (budgets/full[:, None])[valid]
    for j in range(1, len(targets)):
        if targets[j] >= targets[j-1]:
            assert np.all(~valid[:, j] | valid[:, j-1])
            both = valid[:, j] & valid[:, j-1]
            assert np.all(budgets[both, j] >= budgets[both, j-1])
    return dict(budgets=budgets, fractions=fractions, coverage=coverage,
        attainable=valid, iterations=iterations)


def nearest_rank(values, population):
    """Missing targets rank after every finite value; no infinity interpolation."""
    values = np.sort(np.asarray(values))
    assert len(values) <= population and population > 0 and np.isfinite(values).all()
    return [float(values[int(np.ceil(q*population))-1]) if int(np.ceil(q*population)) <= len(values)
            else None for q in QUANTILES]


def describe(result, targets=TARGETS):
    n = len(result['budgets']); rows = []
    for j, target in enumerate(targets):
        valid = result['attainable'][:, j]; count = int(valid.sum())
        budgets = result['budgets'][valid, j]; fractions = result['fractions'][valid, j]
        rows.append(dict(target_recall=float(target), queries=n,
            attainable_queries=count, unattainable_queries=n-count,
            attainable_fraction=count/n, quantile_levels=QUANTILES,
            unconditional_budget_quantiles=nearest_rank(budgets, n),
            unconditional_fraction_quantiles=nearest_rank(fractions, n),
            attainable_only_budget_quantiles=nearest_rank(budgets, count) if count else [None]*len(QUANTILES),
            attainable_only_fraction_quantiles=nearest_rank(fractions, count) if count else [None]*len(QUANTILES)))
    return rows
