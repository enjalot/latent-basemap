"""Registered M3 full-view, six-budget fractional source-distance excess.

No profile is selected here. Complete map boundary ties use their inspection
probabilities; operational stable-ID truncation is a separate product.
"""
import math
import numpy as np
from experiments.benchmark_20261019.metrics import _map_distance
from .architecture_truth_v1 import ordered_distances


def six_budget_excess(qsource, rsource, qm, rm, qi, ri, qf, rf, source_top15_mean,
                      budgets=(15, 250, 2000, 100, 1000, 10000)):
    budgets = np.asarray(budgets, np.int64)
    if (qm.shape != (len(qi), 3) or rm.shape != (len(ri), 3) or
            len(qsource) != len(qi) or len(rsource) != len(ri) or
            budgets.ndim != 1 or np.any(budgets <= 0)):
        raise ValueError('Fixed 3D maps, source populations and positive integer budgets required')
    means = np.empty((len(qi), len(budgets)), np.float64)
    strict_counts = np.empty_like(means, dtype=np.int64)
    tie_counts = np.empty_like(strict_counts)
    actual = np.empty_like(strict_counts)
    source_rows_read = 0
    for q in range(len(qi)):
        legal = (ri != qi[q]) & (rf != qf[q])
        count = int(legal.sum())
        if count < 15:
            raise ValueError('M3 intended panels require at least15 legal references')
        use = np.minimum(budgets, count)
        distance = _map_distance(qm[q], rm)
        if not np.isfinite(distance).all():
            raise FloatingPointError('Nonfinite map distances')
        thresholds = np.partition(distance[legal], use-1)[use-1]
        strict = np.asarray([np.count_nonzero(legal & (distance < value)) for value in thresholds], np.int64)
        tied = np.asarray([np.count_nonzero(legal & (distance == value)) for value in thresholds], np.int64)
        if not np.all((strict < use) & (strict+tied >= use)):
            raise AssertionError('Incomplete map budget boundary')
        probability = (use-strict)/tied
        strict_sum, tie_sum = [[] for _ in budgets], [[] for _ in budgets]
        query = np.asarray(qsource[np.asarray([q])], np.float32)
        for first in range(0, len(ri), 16384):
            last = min(first+16384, len(ri))
            positions = np.arange(first, last, dtype=np.int64)
            choose = legal[first:last] & (distance[first:last] <= thresholds.max())
            if not choose.any(): continue
            selected = positions[choose]
            refs = np.array(rsource[selected], np.float32, copy=True)
            src = ordered_distances(query, refs)[0]
            if not np.isfinite(src).all() or np.any(src < 0):
                raise FloatingPointError('Nonfinite source distances')
            source_rows_read += len(selected)
            md = distance[selected]
            for j, threshold in enumerate(thresholds):
                strict_sum[j].append(math.fsum(float(v) for v in src[md < threshold]))
                tie_sum[j].append(math.fsum(float(v) for v in src[md == threshold]))
        means[q] = [(math.fsum(s)+p*math.fsum(t))/int(b)
                    for s, t, p, b in zip(strict_sum, tie_sum, probability, use)]
        strict_counts[q], tie_counts[q], actual[q] = strict, tied, use
    base = np.asarray(source_top15_mean, np.float64)
    if base.shape != (len(qi),) or not np.isfinite(base).all() or np.any(base < 0):
        raise ValueError('Finite nonnegative source15 mean required')
    difference = means-base[:, None]
    normalized = np.full_like(difference, np.nan)
    normalized[base > 0] = difference[base > 0]/base[base > 0, None]
    return dict(budgets=budgets, actual_budgets=actual, source_mean=means,
        source_excess=difference, source_excess_normalized=normalized,
        source_zero_denominator=base == 0, map_strict_count=strict_counts,
        map_tie_count=tie_counts, source_rows_read=source_rows_read)


def qualify():
    """Small exhaustive scalar witness for ties, exclusions and zero means."""
    positions = np.arange(64, dtype=np.int64)
    ri, rf = positions+100, positions//2
    qi, qf = np.asarray([100, 999], np.int64), np.asarray([0, 999], np.int64)
    refs = np.column_stack((positions*.125, (positions % 7)*.25, positions % 3)).astype(np.float32)
    query = np.asarray([[0, 0, 0], [1.5, .75, 1]], np.float32)
    maps = [np.zeros((64, 3), np.float32), np.column_stack((positions//4, positions % 2, np.zeros(64))).astype(np.float32)]
    cases = []
    for rm in maps:
        qm = np.asarray([[0, 0, 0], [2, 0, 0]], np.float32)
        budgets = (1, 2, 15, 17, 63, 10000)
        got = six_budget_excess(query, refs, qm, rm, qi, ri, qf, rf, np.asarray([0., 1.]), budgets)
        expected = np.empty_like(got['source_mean'])
        for q in range(2):
            legal = [j for j in range(64) if ri[j] != qi[q] and rf[j] != qf[q]]
            distances = {j: sum((float(rm[j,d])-float(qm[q,d]))**2 for d in range(3)) for j in legal}
            source = {j: sum((float(refs[j,d])-float(query[q,d]))**2 for d in range(3)) for j in legal}
            for col, budget in enumerate(budgets):
                use = min(budget, len(legal)); cutoff = sorted(distances.values())[use-1]
                closer = sum(v < cutoff for v in distances.values())
                tied = sum(v == cutoff for v in distances.values())
                expected[q,col] = math.fsum(source[j]*(1. if distances[j] < cutoff else (use-closer)/tied if distances[j] == cutoff else 0.) for j in legal)/use
        if not np.allclose(got['source_mean'], expected, atol=1e-12, rtol=1e-12):
            raise AssertionError('Fractional all-budget source mean differs from scalar witness')
        if not np.isnan(got['source_excess_normalized'][0]).all():
            raise AssertionError('Zero source denominator was imputed')
        cases.append(dict(rows=64, queries=2, complete_ties=True, max_absolute_error=float(np.max(np.abs(got['source_mean']-expected)))))
    return dict(status='passed', cases=cases, scope='Fixed scalar small-population arithmetic checks, not full-population quality.')
