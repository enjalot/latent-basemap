"""Explicit decision algebra, independent of placement and inference engines.

Rules and thresholds must be frozen in the final opening contract. This module
does not select rules, open queries, establish the correctness of input scores,
or promote a recipe. The final caller must bind independently audited reports
and the complete lifecycle cost basis before using its conclusions.
"""
import math

SCHEMA = 'quality_cohort_transition_cost_v1'
PASS, FAIL, UNKNOWN = 'meets', 'does_not_meet', 'unassessable'


def finite(x):
    assert not isinstance(x, bool) and isinstance(x, (int, float)) and math.isfinite(x)
    return float(x)


def validate(rule):
    assert rule['schema'] == SCHEMA
    assert rule['candidate'] and rule['name'] and rule['dimension'] in [2, 3]
    assert rule['references'] in [217782, 262144, 1048576]
    budgets = rule['budgets']
    assert budgets == ([15, 250, 2000, 16000, 64000] if rule['references'] == 1048576
                       else [15, 250, 2000, 16000])
    controls = rule['controls']; assert controls and len(set(controls)) == len(controls)
    assert rule['candidate'] not in controls
    keys = [(c['control'], c['budget']) for c in rule['contrasts']]
    assert len(keys) == len(set(keys))
    assert set(keys) == {(c, b) for c in controls for b in budgets}, 'Every named control needs every budget'
    for c in rule['contrasts']:
        assert -1 <= finite(c['minimum_delta']) <= 1
        assert c['comparison'] in ['lower_bound_ge', 'lower_bound_gt']
    cohort = rule['cohort_guard']
    assert cohort['minimum_queries'] == 40
    assert cohort['axes'] and len(set(cohort['axes'])) == len(cohort['axes'])
    assert -1 <= finite(cohort['minimum_descriptive_delta']) <= 0
    assert 0 <= finite(rule['maximum_query_loss_fraction']) <= 1
    assert 0 <= finite(rule['transition_guard']['maximum_loss_fraction']) <= 1
    assert -1 <= finite(rule['transition_guard']['minimum_mean_delta']) <= 0
    assert rule['cost_limits']
    for maximum in rule['cost_limits'].values(): assert finite(maximum) >= 0


def interval_state(lo, hi, margin, comparison):
    lo, hi, margin = finite(lo), finite(hi), finite(margin)
    assert -1 <= lo <= hi <= 1
    assert comparison in ['lower_bound_ge', 'lower_bound_gt']
    if (lo >= margin if comparison == 'lower_bound_ge' else lo > margin): return PASS
    if (hi < margin if comparison == 'lower_bound_ge' else hi <= margin): return FAIL
    return 'unresolved_interval'


def decide(record, rule, lifecycle_costs):
    validate(rule)
    for k in ['name', 'dimension', 'references', 'budgets']: assert record[k] == rule[k], k
    assert record['status'] == 'complete' and record['queries'] > 1
    candidate = rule['candidate']; checks, gaps = [], []

    def add(kind, identity, state, observed=None, threshold=None):
        checks.append({'kind': kind, 'identity': identity, 'state': state,
                       'observed': observed, 'threshold': threshold})

    columns = {}
    for i, c in enumerate(record['contrasts']):
        key = (c['candidate'], c['control'], c['budget'])
        assert key not in columns, 'Duplicate reported contrast'
        columns[key] = (i, c)
    required = {(candidate, c['control'], c['budget']) for c in rule['contrasts']}
    assert {k for k in columns if k[0] == candidate} <= required, 'Cannot silently drop a reported candidate contrast'
    cohort = rule['cohort_guard']; axes = record['cohorts']
    assert set(axes) <= set(cohort['axes']), 'Cannot ignore a reported cohort axis'
    for axis in cohort['axes']:
        data = axes.get(axis)
        if data is None:
            add('cohort_axis', axis, UNKNOWN); continue
        groups = data['groups']; assert groups
        assert sum(g['queries'] for g in groups.values()) == record['queries']
        eligible = []
        for label, g in groups.items():
            assert isinstance(g['queries'], int) and g['queries'] > 0
            assert g['eligible'] == (g['queries'] >= cohort['minimum_queries'])
            assert len(g['delta_means']) == len(record['contrasts'])
            for v in g['delta_means']: assert -1 <= finite(v) <= 1
            if g['eligible']: eligible.append(label)
            else: gaps.append({'kind': 'cohort_below_minimum_queries', 'axis': axis,
                               'group': label, 'queries': g['queries']})
        add('cohort_axis', axis, PASS if eligible else UNKNOWN, len(eligible), 'at least one eligible group')
    for c in rule['contrasts']:
        key = (candidate, c['control'], c['budget']); ident = list(key)
        if key not in columns:
            add('conditional_interval', ident, UNKNOWN); continue
        i, row = columns[key]
        assert finite(row['minimum_delta']) == c['minimum_delta'], 'Report and frozen rule margins must agree'
        lo, hi = row['conditional_family_adjusted95_percentile_interval']
        assert row['clears_frozen_conditional_margin'] == (finite(lo) >= c['minimum_delta'])
        state = interval_state(lo, hi, c['minimum_delta'], c['comparison'])
        add('conditional_interval', ident, state, [lo, hi],
            {'minimum_delta': c['minimum_delta'], 'comparison': c['comparison']})
        loss = finite(row['loss_fraction']); assert 0 <= loss <= 1
        add('query_loss_fraction', ident, PASS if loss <= rule['maximum_query_loss_fraction'] else FAIL,
            loss, rule['maximum_query_loss_fraction'])
        for axis in cohort['axes']:
            for label, group in axes.get(axis, {}).get('groups', {}).items():
                if not group['eligible']: continue
                value = group['delta_means'][i]
                add('descriptive_cohort_retention', ident+[axis, label],
                    PASS if value >= cohort['minimum_descriptive_delta'] else FAIL,
                    value, cohort['minimum_descriptive_delta'])
    transitions = record['transitions'].get(candidate, [])
    by_pair = {(t['from_budget'], t['to_budget']): t for t in transitions}
    expected = set(zip(rule['budgets'][:-1], rule['budgets'][1:]))
    assert len(by_pair) == len(transitions) and set(by_pair) <= expected
    for pair in sorted(expected):
        if pair not in by_pair:
            add('transition', list(pair), UNKNOWN); continue
        t = by_pair[pair]; loss, delta = finite(t['loss_fraction']), finite(t['delta_mean'])
        assert 0 <= loss <= 1 and -1 <= delta <= 1
        g = rule['transition_guard']
        add('transition_loss_fraction', list(pair), PASS if loss <= g['maximum_loss_fraction'] else FAIL,
            loss, g['maximum_loss_fraction'])
        add('transition_mean_delta', list(pair), PASS if delta >= g['minimum_mean_delta'] else FAIL,
            delta, g['minimum_mean_delta'])
    for metric, maximum in rule['cost_limits'].items():
        value = lifecycle_costs.get(metric)
        if value is None:
            add('lifecycle_cost', metric, UNKNOWN, None, maximum); continue
        value = finite(value); assert value >= 0
        add('lifecycle_cost', metric, PASS if value <= maximum else FAIL, value, maximum)
    states = [x['state'] for x in checks]
    status = ('does_not_meet_frozen_requirements' if FAIL in states else
              'not_established' if any(x != PASS for x in states) else 'meets_assessed_frozen_requirements')
    return {'status': status, 'candidate': candidate, 'checks': checks, 'scope_gaps': gaps,
        'scope': 'Conditional intervals belong to their original case/reference family. Cohort and transition guards are descriptive. Below-minimum cohorts are explicitly unassessed. Per-transition loss fractions are not the union across transitions. Costs must include full reused work; missing costs never become zero. This is not automatic production promotion or a campaign-wide significance claim.'}
