"""Audit every fixed support-versus-dose comparison after the complete sweep."""
import collections
import os
from pathlib import Path
import time

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from threadpoolctl import threadpool_limits

from common import H, guard, now, read, sha, write
from inference import intervals
from report_followup_round import walk_witnesses
from report_metric import LABELS, export
from wide_context_math import bound

BUDGETS = [15, 250, 2000, 16000]
SMALL_DEPS = {'small800': ['small800'],
              'small1052-restart': ['small800', 'small1052-restart'],
              'small1052-long': ['small1052-long']}
LARGE_DEPS = {'coarse200': ['coarse200'],
              'flat263-restart': ['coarse200', 'restart63'],
              'flat263-long': ['flat263long']}
TITLES = ['65K × 800 vs 262K × 200',
          '65K × (800 + 252) vs 262K × (200 + 63)',
          '65K × 1,052 vs 262K × 263']


def fit_cost(fits, names):
    assert len(names) == len(set(names))
    selected = [fits[name] for name in names]
    return {'fit_calls': len(selected),
            'fit_seconds': sum(x['seconds'] for x in selected),
            'row_epochs': sum(x['rows'] * x['epochs'] for x in selected),
            'CSR_schedule_checks': sum(x['directed_edges_after_pruning'] * x['epochs'] for x in selected)}


def fixture():
    fits = {'a': {'seconds': 2., 'rows': 3, 'epochs': 7, 'directed_edges_after_pruning': 11},
            'b': {'seconds': 5., 'rows': 3, 'epochs': 13, 'directed_edges_after_pruning': 17}}
    assert fit_cost(fits, ['a', 'b']) == {
        'fit_calls': 2, 'fit_seconds': 7., 'row_epochs': 60, 'CSR_schedule_checks': 298}
    assert fit_cost(fits, ['b'])['row_epochs'] == 39
    try:
        fit_cost(fits, ['a', 'a'])
    except AssertionError:
        pass
    else:
        raise AssertionError('Shared dependency may not be counted twice')
    assert 65536 * 800 == 262144 * 200
    assert 65536 * 1052 == 262144 * 263
    return {'status': 'passed', 'fit_dependency_arithmetic': True,
            'shared_dependency_duplicate_rejected': True, 'both_rowepoch_equalities': True}


def run():
    tick = time.monotonic()
    out = Path(os.environ['TRANSFER_OUT'])
    intent = read(H / 'dose-report-intent-v1.json')
    write(out / 'intent.json', intent)
    original = read(H / 'dose-control-intent-v1.json')
    assert intent['original_science_intent_sha256'] == sha(H / 'dose-control-intent-v1.json')
    root = H / 'dose-evaluation-v1'
    terminal = read(root / 'terminal.json')
    assert terminal['status'] == 'complete' and terminal['returncode'] == 0
    assert terminal['summary_sha256'] == sha(root / 'summary.json')
    summary = read(root / 'summary.json')
    assert len(summary['cases']) == 16
    rows, costs, bindings, records = [], [], {}, {}
    bindings[str(root / 'terminal.json')] = sha(root / 'terminal.json')
    for item in summary['cases']:
        guard()
        name, dimension = item['name'], item['dimension']
        key = f'{name}-{dimension}d'
        part = root / key
        r = read(part / 'complete.json')
        assert item['receipt_sha256'] == sha(part / 'complete.json')
        bindings[str(part / 'complete.json')] = sha(part / 'complete.json')
        small_fit, large_fit = H / 'dose-maps-v1' / key, H / 'large-maps-v1' / key
        large = H / 'large-evaluation-v1' / key
        sr, lr, er = read(small_fit / 'complete.json'), read(large_fit / 'complete.json'), read(large / 'complete.json')
        assert r['fit_receipt_sha256'] == sha(small_fit / 'complete.json')
        assert r['larger_receipt_sha256'] == sha(large / 'complete.json')
        assert er['fit_receipt_sha256'] == sha(large_fit / 'complete.json')
        assert r['source_truth_receipt_sha256'] == sha(H / 'source-search-v1' / name / 'complete.json')
        assert r['role_receipt_sha256'] == sha(H / 'evaluation-panels-v1' / name / 'complete.json')
        family = bound(H / 'evaluation-panels-v1' / name, 'query-family.npy')
        assert len(np.unique(family)) == len(family) == 2048
        boot = r['bootstrap']
        assert boot['draws'] == 20000 and boot['seed'] == 202610181930 and boot['family_size'] == 12
        assert boot['independent_scalar_max_error'] < 2e-13
        replicas = bound(part, 'paired-bootstrap-delta.f64.npy', r)
        assert r['bootstrap_sha256'] == sha(part / 'paired-bootstrap-delta.f64.npy')
        assert replicas.shape == (20000, 12) and np.isfinite(replicas).all()
        ci = intervals(replicas, 12)
        for j, contrast in enumerate(original['primary_contrasts']):
            candidate, control = contrast['candidate'], contrast['control']
            arm = r['arms'][candidate]
            assert arm['control'] == control and arm['actual_serial_parallel_batch_and_public_parity']
            walk_witnesses(arm['full_distance_witnesses'])
            walk_witnesses(er['maps'][control]['independent_distance_witnesses'])
            canary = next(c for c in er['placement_canaries'] if c['case'] == control)
            assert canary['serial_batch4_vs_parallel_batch8_bit_exact'] and canary['public_single_query_witness']
            assert arm['fit_sha256'] == sha(small_fit / (candidate + '.f32.npy'))
            assert arm['fit_sha256'] == sr['files'][candidate + '.f32.npy']
            assert arm['control_score_sha256'] == sha(large / (control + '-recall.f64.npy'))
            score = bound(part, candidate + '-recall.f64.npy', r)
            baseline = bound(large, control + '-recall.f64.npy', er)
            assert score.shape == baseline.shape == (2048, 4)
            np.testing.assert_allclose(score.mean(0), arm['means'], rtol=0, atol=2e-13)
            np.testing.assert_allclose(baseline.mean(0), arm['control_means'], rtol=0, atol=2e-13)
            delta = score - baseline
            small_cost = fit_cost(sr['fits'], SMALL_DEPS[candidate])
            large_cost = fit_cost(lr['fits'], LARGE_DEPS[control])
            assert small_cost['row_epochs'] == large_cost['row_epochs'] == sr['row_epochs'][candidate]
            assert sr['fits'][SMALL_DEPS[candidate][0]]['requested_seed'] == lr['fits'][LARGE_DEPS[control][0]]['requested_seed']
            for role, label, count, cost, projection_seconds in [
                ('candidate', candidate, 65536, small_cost, arm['projection_seconds']),
                ('control', control, 262144, large_cost, er['maps'][control]['projection_seconds']),
            ]:
                costs.append({'representation': name, 'dimension': dimension, 'comparison': j,
                    'role': role, 'arm': label, 'support_rows': count, **cost,
                    'projection_seconds': projection_seconds, 'points_projected': 264192,
                    'support_coordinate_bytes': count * dimension * 4,
                    'projected_coordinate_bytes': 264192 * dimension * 4,
                    'source_search_or_preprocessing_seconds_isolated': None,
                    'runtime_scope': 'Shared-host observations; missing isolated preparation is unknown, not zero. Equal row-epochs do not equalize edge checks or search work.'})
            for b, budget in enumerate(BUDGETS):
                c = r['contrasts'][j * 4 + b]
                assert c['candidate'] == candidate and c['control'] == control and c['budget'] == budget
                assert abs(c['delta'] - delta[:, b].mean()) < 2e-13
                np.testing.assert_array_equal(c['conditional_family_adjusted95_interval'], ci[j * 4 + b])
                low, high = ci[j * 4 + b]
                rows.append({'representation': name, 'dimension': dimension, 'comparison': j,
                    'candidate': candidate, 'control': control, 'budget': budget,
                    'candidate_recall_percent': 100 * score[:, b].mean(),
                    'control_recall_percent': 100 * baseline[:, b].mean(),
                    'delta_pp': 100 * c['delta'], 'CI_low_pp': 100 * low, 'CI_high_pp': 100 * high,
                    'family_size': 12,
                    'interval_sign': 'positive' if low > 2e-13 else 'negative' if high < -2e-13 else 'crosses_zero'})
        records[key] = r
    assert len(records) == 16 and len(rows) == 192 and len(costs) == 96
    export(out / 'all-fixed-dose-contrasts.csv', rows)
    export(out / 'matched-dose-costs.csv', costs)
    plt.rcParams.update({'font.size': 9, 'axes.spines.top': False, 'axes.spines.right': False})
    fig, axes = plt.subplots(3, 4, figsize=(18, 14), sharey=True)
    for j in range(3):
        for k, budget in enumerate(BUDGETS):
            ax = axes[j, k]
            for dimension, offset, color, marker in [(2, -.13, '#2271b2', 'o'), (3, .13, '#d55e00', 's')]:
                values = [next(r for r in rows if r['representation'] == name and r['dimension'] == dimension
                               and r['comparison'] == j and r['budget'] == budget) for name in original['panels']]
                y = np.arange(8) + offset
                ax.hlines(y, [r['CI_low_pp'] for r in values], [r['CI_high_pp'] for r in values], color=color)
                ax.scatter([r['delta_pp'] for r in values], y, color=color, marker=marker, s=18, label=f'{dimension}D')
            ax.axvline(0, color='#888888', lw=1)
            ax.set_yticks(np.arange(8), LABELS)
            ax.set_title(TITLES[j] + f'\nB{budget:,}', fontsize=9)
            ax.set_xlabel('65K minus 262K recall (pp)')
            ax.grid(axis='x', alpha=.2)
    axes[0, 0].invert_yaxis()
    axes[0, 3].legend(frameon=False)
    fig.suptitle('More updates on a smaller subset versus four times the support', fontsize=15)
    fig.text(.01, .012, 'Positive favors 65K trained longer; negative favors 262K support. Row-epoch totals match, not edge/search/wall costs.\n'
             '262,144 references; 2,048 unique query families; original cosine source15 truth with complete cutoff ties.\n'
             '20,000 paired resamples; twelve-contrast family separately per representation/dimension. Fixed development maps and roles.\n'
             'Eight representations span five corpus families. Zero-crossing intervals do not establish equivalence.', fontsize=8)
    fig.tight_layout(rect=(0, .075, 1, .96))
    fig.savefig(out / 'all-fixed-dose-contrasts.png', dpi=160)
    fig.savefig(out / 'all-fixed-dose-contrasts.svg')
    plt.close(fig)
    groups = []
    for j, contrast in enumerate(original['primary_contrasts']):
        for budget in BUDGETS:
            values = [r for r in rows if r['comparison'] == j and r['budget'] == budget]
            groups.append({**contrast, 'budget': budget, 'cases': len(values),
                'interval_sign_counts': dict(collections.Counter(r['interval_sign'] for r in values)),
                'delta_pp_range': [min(r['delta_pp'] for r in values), max(r['delta_pp'] for r in values)],
                'case_results': values})
    write(out / 'summary.json', {'status': 'complete', 'utc': now(), 'seconds': time.monotonic() - tick,
        'case_count': 16, 'contrast_count': len(rows), 'cost_rows': len(costs), 'groups': groups,
        'bindings': bindings, 'files': {p.name: sha(p) for p in out.iterdir() if p.suffix in ['.csv', '.png', '.svg']},
        'no_new_inference': True, 'no_fresh_validation_outcomes': True,
        'cohort_results_retained_in_bound_original_receipts': True, 'scope': intent['interpretation']})


if __name__ == '__main__':
    with threadpool_limits(limits=2):
        run()
