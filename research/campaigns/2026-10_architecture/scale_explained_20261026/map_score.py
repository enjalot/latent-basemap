"""Bound orchestration of the existing qualified exact map scorers."""
from .common import *
import numpy as np
from experiments.benchmark_20261019 import metrics
from . import rank_f64 as ranker
from experiments.openalex_scale48_20261024 import query_adaptive_zoom_core as restricted
from experiments.openalex_scale48_20261024 import recall_budget_core as inverse_core


def load(binding):
    return np.load(checked(binding), mmap_mode='r')


def positions(ri, ids):
    order = np.argsort(ri, kind='stable')
    found = order[np.searchsorted(ri[order], ids)]
    np.testing.assert_array_equal(ri[found], ids)
    return found


def global_score(q, r, qi, ri, truth, identity):
    ranker.validate()
    ranks = ranker.exact_map_rank(q, r, qi, ri, truth, k=15)
    result = metrics.score_exact(q, r, qi, ri, truth,
        budgets=metrics.PRIMARY_BUDGETS, scaled_fractions=metrics.SCALED_FRACTIONS,
        k=15, rank_result=ranks, comparison_identity=identity)
    # An exhaustive scalar oracle is independent of the pruning/index backend.
    witnesses = np.linspace(0, len(q)-1, 6, dtype=int)
    tp = positions(ri, truth['ids'])
    for row in witnesses:
        d = np.zeros(len(r), np.float64)
        for axis in range(r.shape[1]):
            delta = np.asarray(r[:, axis], np.float64)-np.float64(q[row, axis])
            d += delta*delta
        d[ri == qi[row]] = np.inf
        a, b = truth['offsets'][row:row+2]
        for j, p in enumerate(tp[a:b]):
            assert np.count_nonzero(d < d[p]) == result['rank_strictly_closer'][a+j]
            assert np.count_nonzero(d == d[p]) == result['rank_tie_count'][a+j]
        cutoff = np.partition(d, 14)[14]
        eligible = np.flatnonzero(d <= cutoff)
        top = eligible[np.lexsort((ri[eligible], d[eligible]))][:15]
        np.testing.assert_array_equal(ri[top], result['map_top15_reference_ids'][row])
    return result, dict(full_reference_scalar_witnesses=witnesses.tolist(),
                       rank_execution=ranks['execution_receipt'])


def view_score(q, r, qi, ri, truth, reference_groups, selected_groups):
    """All positions in the selected groups are eligible; source truth stays global."""
    proof = read(PRIOR/'reports/query-adaptive-zoom-qualification-v1.json')
    assert proof['status'] == 'passed' and proof['source'] == bind(restricted.__file__)
    offsets, tids, weights = metrics._validate_truth(truth, qi, ri)
    tp = positions(ri, tids)
    groups = np.asarray(reference_groups, np.int64)
    order = np.argsort(groups, kind='stable')
    starts = np.r_[0, np.cumsum(np.bincount(groups))]
    result = dict(truth_offsets=offsets, truth_ids=tids, truth_weights=weights,
        rank_strictly_closer=np.empty(len(tids), np.int64),
        rank_tie_count=np.empty(len(tids), np.int64))
    for row, selected in enumerate(selected_groups):
        selected = np.asarray(selected, np.int64)
        assert len(np.unique(selected)) == len(selected)
        pos = np.concatenate([order[starts[g]:starts[g+1]] for g in selected])
        a, b = offsets[row:row+2]
        value = restricted.score_view(q[row], r[pos], pos, ri, tp[a:b], weights[a:b], int(qi[row]))
        for key, item in value.items():
            if key.startswith('rank_'):
                result[key][a:b] = item
            else:
                if key not in result:
                    result[key] = np.empty((len(q), *np.shape(item)), dtype=np.asarray(item).dtype)
                result[key][row] = item
    result['map_top15_reference_ids'] = ri[result['map_top15_reference_positions']]
    np.testing.assert_allclose(inverse_core.recall_at(result, result['requested_budget']),
                               result['recall'], rtol=0, atol=2e-15)
    return result


def save(folder, result):
    folder.mkdir(parents=True, exist_ok=False)
    arrays = {}
    for key, value in result.items():
        if isinstance(value, np.ndarray):
            path = folder/(key+'.npy'); np.save(path, value); arrays[key] = bind(path)
    inverse = inverse_core.inverse(result)
    inverse_arrays = {}
    for key, value in inverse.items():
        if isinstance(value, np.ndarray):
            path = folder/('inverse-'+key+'.npy'); np.save(path, value); inverse_arrays[key] = bind(path)
    return dict(arrays=arrays, inverse_arrays=inverse_arrays,
        inverse_summary=inverse_core.describe(inverse), means=result['recall'].mean(0).tolist(),
        coverage_mean=float(result['coverage'].mean()),
        zero_fraction=(result['recall'] == 0).mean(0).tolist())
