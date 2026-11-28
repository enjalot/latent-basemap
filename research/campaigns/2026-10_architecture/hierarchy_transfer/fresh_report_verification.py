"""Independent arithmetic checks for the three final report formats.

This module performs no I/O or nomination. Its caller must bind complete input
artifacts and the frozen contract. It verifies report arithmetic, not source
neighbor correctness, placement correctness, or complete lifecycle costs.
"""
import math
import numpy as np


def close(actual, expected):
    a, b = np.asarray(actual, dtype=np.float64), np.asarray(expected, dtype=np.float64)
    assert a.shape == b.shape and np.isfinite(a).all() and np.isfinite(b).all()
    assert np.all(np.abs(a-b) <= 2e-13), 'Report arithmetic mismatch'


def mean(values):
    return math.fsum(float(v) for v in values)/len(values)


def quantiles(values, probabilities):
    """Linear order-statistic interpolation, separate from np.quantile."""
    ordered = sorted(float(x) for x in values)
    assert ordered and all(math.isfinite(x) for x in ordered)
    result = []
    for p in probabilities:
        index = (len(ordered)-1)*p; low = math.floor(index); high = math.ceil(index)
        result.append(ordered[low]+(index-low)*(ordered[high]-ordered[low]))
    return result


def verify(record, arrays, axes, families, samples, expected, evaluation_receipts):
    """Check every exported statistic and five independent bootstrap draws.

    ``expected`` supplies the already frozen name/dimension/population/budgets,
    ordered contrasts and inference seed. No default acceptance thresholds are
    supplied here. Five draws cover the start, a batch boundary, middle and end;
    the entire stored bootstrap array supplies the checked interval endpoints.
    """
    for k in ['name', 'dimension', 'references', 'budgets', 'queries']:
        assert record[k] == expected[k], k
    assert record['status'] == 'complete'
    budgets, n = record['budgets'], record['queries']
    assert len(families) == n and len(np.unique(families)) == n
    assert set(arrays) == set(record['maps']) == set(record['transitions'])
    assert set(arrays) == set(record['query_only_cost']) == set(evaluation_receipts)
    assert set(axes) == set(record['cohorts'])
    for values in arrays.values():
        assert values.shape == (n, len(budgets)) and np.isfinite(values).all()
        assert np.all((values >= -1e-13) & (values <= 1+1e-13))
    contrasts = record['contrasts']; specifications = expected['contrasts']; count = len(contrasts)
    assert count == len(specifications) and count > 0
    keys = [(r['candidate'], r['control'], r['budget']) for r in contrasts]
    assert len(set(keys)) == count
    for actual, fixed in zip(contrasts, specifications):
        for k in ['candidate', 'control', 'budget', 'minimum_delta']: assert actual[k] == fixed[k], k
    delta = np.column_stack([arrays[c['candidate']][:, budgets.index(c['budget'])]-
                             arrays[c['control']][:, budgets.index(c['budget'])] for c in contrasts])
    inference = record['inference']; assert inference['draws'] == expected['inference']['draws'] == 20000
    assert inference['seed'] == expected['inference']['seed']
    assert inference['unit'] == expected['inference']['unit'] == 'unique query family'
    assert inference['metrics_in_family'] == count and inference['family_confidence'] == .95
    assert samples.shape == (20000, count) and np.isfinite(samples).all()
    if 'tail_probability' in inference: close(inference['tail_probability'], .025/count)
    if 'expected_bootstrap_draws_per_tail' in inference:
        close(inference['expected_bootstrap_draws_per_tail'], 20000*.025/count)
    probabilities = [0, .05, .5, .95, 1]
    for j, c in enumerate(contrasts):
        b = budgets.index(c['budget']); values = delta[:, j]
        close(c['candidate_mean'], mean(arrays[c['candidate']][:, b]))
        close(c['control_mean'], mean(arrays[c['control']][:, b]))
        close(c['delta'], mean(values))
        ci = quantiles(samples[:, j], [.025/count, 1-.025/count])
        close(c['conditional_family_adjusted95_percentile_interval'], ci)
        assert c['clears_frozen_conditional_margin'] == (ci[0] >= c['minimum_delta'])
        close(c['gain_fraction'], sum(float(v) > 1e-13 for v in values)/n)
        close(c['loss_fraction'], sum(float(v) < -1e-13 for v in values)/n)
        close(c['per_query_delta_quantiles'], quantiles(values, probabilities))
    # Reconstruct the original RNG stream but use scalar sums, not count @ delta.
    chosen = {0, 127, 128, 9999, 19999}; witnessed = 0
    rng = np.random.default_rng(expected['inference']['seed'])
    for begin in range(0, 20000, 128):
        indices = rng.integers(n, size=(min(128, 20000-begin), n))
        for row in sorted(chosen.intersection(range(begin, begin+len(indices)))):
            for j in range(count): close(samples[row, j], mean(delta[indices[row-begin], j]))
            witnessed += 1
    assert witnessed == 5
    group_cells = 0; map_cells = 0; transitions = 0
    for label, values in arrays.items():
        close(record['maps'][label]['mean'], [mean(values[:, j]) for j in range(len(budgets))])
        close(record['maps'][label]['query_score_quantiles'],
              np.asarray([quantiles(values[:, j], probabilities) for j in range(len(budgets))]).T)
        ts = record['transitions'][label]
        assert [(t['from_budget'], t['to_budget']) for t in ts] == list(zip(budgets[:-1], budgets[1:]))
        for j, t in enumerate(ts):
            diff = values[:, j+1]-values[:, j]
            close(t['delta_mean'], mean(diff))
            close(t['gain_fraction'], sum(float(v) > 1e-13 for v in diff)/n)
            close(t['loss_fraction'], sum(float(v) < -1e-13 for v in diff)/n)
            close(t['delta_quantiles'], quantiles(diff, probabilities)); transitions += 1
        costs = record['query_only_cost'][label]; receipt = evaluation_receipts[label]
        fields = ['placement_seconds', 'score_seconds', 'cost_scope']
        if record['references'] == 1048576: fields.append('reused_main_placement_seconds')
        assert set(costs) == set(fields)
        for f in fields: assert costs[f] == receipt[f], 'Reported incremental cost must match receipt'
        for f in fields:
            if f == 'cost_scope': assert isinstance(costs[f], str) and costs[f]
            elif costs[f] is not None: assert math.isfinite(costs[f]) and costs[f] >= 0
    for axis, source_labels in axes.items():
        labels = np.asarray(source_labels); assert labels.shape == (n,)
        data = record['cohorts'][axis]; groups = data['groups']
        assert set(groups) == set(str(x) for x in np.unique(labels))
        eligible = {}; total = 0
        for label, g in groups.items():
            mask = labels == label; size = int(mask.sum()); total += size
            assert g['queries'] == size and g['eligible'] == (size >= 40)
            means = [mean(delta[mask, j]) for j in range(count)]
            close(g['delta_means'], means); group_cells += count
            assert set(g['map_means']) == set(arrays)
            for name, values in arrays.items():
                close(g['map_means'][name], [mean(values[mask, j]) for j in range(len(budgets))])
                map_cells += len(budgets)
            if size >= 40: eligible[label] = means
        assert total == n
        assert set(data['unassessable_groups']) == set(groups)-set(eligible)
        summary = data['eligible_summary']
        if not eligible: assert summary is None
        else:
            means = np.asarray(list(eligible.values()))
            close(summary['equal_group_macro_delta'], [mean(means[:, j]) for j in range(count)])
            close(summary['worst_eligible_delta'], means.min(0))
            assert len(summary['worst_eligible_group']) == count
            for j, label in enumerate(summary['worst_eligible_group']):
                assert label in eligible; close(eligible[label][j], means[:, j].min())
    return {'status': 'passed', 'contrasts': count, 'cohort_delta_cells': group_cells,
        'cohort_map_mean_cells': map_cells, 'transition_records': transitions,
        'bootstrap_draws_independently_replayed': witnessed,
        'bootstrap_scalar_values': witnessed*count,
        'scope': 'All report means, intervals, quantiles, cohort groups/macros/worst values, transitions and incremental cost fields checked. Five bootstrap draws independently replayed; not every draw. Source truth, geometric scoring, placement and full lifecycle costs require their separate bound audits.'}
