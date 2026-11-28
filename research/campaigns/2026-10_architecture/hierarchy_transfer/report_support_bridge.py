"""Conserve all matched-dose truth mass while summarizing support transitions."""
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
from report_metric import LABELS, export
from wide_context_math import bound

BUDGETS = [15, 250, 2000, 16000]
GROUP_LABELS = {
    'anchor': ['Shared in both', 'Shared only at 65K', 'Shared only at 262K', 'Shared in neither'],
    'radius': ['Below edge at both', 'Newly below at 262K', 'Below at neither', 'Below only at 65K', 'Undefined edge'],
}
COLORS = ['#0072b2', '#e69f00', '#009e73', '#cc79a7', '#777777']
PAIR_LABELS = ['262K × 200 minus 65K × 800', '262K × (200 + 63) minus 65K × (800 + 252)',
               '262K × 263 minus 65K × 1,052']


def partition(axis):
    size = 4 if axis == 'anchor' else 5
    labels = []
    for old in range(size):
        for new in range(size):
            a, b = old < 2, new < 2
            if axis == 'anchor':
                label = 0 if a and b else 1 if a else 2 if b else 3
            elif old == 4 or new == 4:
                label = 4
            else:
                label = 0 if a and b else 1 if b else 3 if a else 2
            labels.append(label)
    return np.asarray(labels)


def collapse(values, axis):
    values = np.asarray(values)
    labels = partition(axis)
    assert values.shape[-1] == len(labels)
    return np.stack([values[..., labels == j].sum(-1) for j in range(len(GROUP_LABELS[axis]))], axis=-1)


def fixture():
    rng = np.random.default_rng(202610182530)
    checks = []
    for axis, width in [('anchor', 16), ('radius', 25)]:
        x = rng.uniform(size=(7, 4, width))
        actual = collapse(x, axis)
        expected = np.zeros_like(actual)
        for q in range(7):
            for b in range(4):
                for j, label in enumerate(partition(axis)):
                    expected[q, b, label] += x[q, b, j]
        np.testing.assert_allclose(actual, expected, atol=1e-14, rtol=0)
        np.testing.assert_allclose(actual.sum(-1), x.sum(-1), atol=1e-14, rtol=0)
        checks.append({'axis': axis, 'input_categories': width, 'output_categories': actual.shape[-1]})
    np.testing.assert_array_equal(np.bincount(partition('anchor')), [4, 4, 4, 4])
    np.testing.assert_array_equal(np.bincount(partition('radius')), [4, 4, 4, 4, 9])
    return {'status': 'passed', 'scalar_conservation_fixtures': checks,
            'exhaustive_nonoverlapping_partitions': True}


def plot(out, axis, dimension, panels, rows, totals):
    plt.rcParams.update({'font.size': 9, 'axes.spines.top': False, 'axes.spines.right': False})
    fig, axes = plt.subplots(3, 4, figsize=(18, 14), sharey=True)
    for pair in range(3):
        for k, budget in enumerate(BUDGETS):
            ax = axes[pair, k]
            positive, negative = np.zeros(8), np.zeros(8)
            for j, label in enumerate(GROUP_LABELS[axis]):
                values = np.asarray([next(r['larger_minus_smaller_pp'] for r in rows
                    if r['representation'] == name and r['dimension'] == dimension and r['axis'] == axis
                    and r['pair'] == pair and r['budget'] == budget and r['group'] == label) for name in panels])
                left = np.where(values >= 0, positive, negative)
                ax.barh(np.arange(8), values, left=left, height=.65, color=COLORS[j], label=label)
                positive += np.maximum(values, 0)
                negative += np.minimum(values, 0)
            values = [next(r for r in totals if r['representation'] == name and r['dimension'] == dimension
                           and r['pair'] == pair and r['budget'] == budget) for name in panels]
            ax.hlines(np.arange(8), [r['CI_low_pp'] for r in values], [r['CI_high_pp'] for r in values], color='black', lw=1)
            ax.scatter([r['larger_minus_smaller_pp'] for r in values], np.arange(8), color='black', marker='D', s=14, zorder=5)
            ax.axvline(0, color='#888888', lw=.8)
            ax.set_yticks(np.arange(8), LABELS)
            ax.set_title(PAIR_LABELS[pair] + f'\nB{budget:,}', fontsize=8.5)
            ax.set_xlabel('Contribution to recall change (pp)')
            ax.grid(axis='x', alpha=.15)
    axes[0, 0].invert_yaxis()
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='lower center', bbox_to_anchor=(.5, .063), ncol=len(labels), frameon=False)
    definition = 'Top-15 training-neighbor overlap of true source-neighbor pairs' if axis == 'anchor' else 'Max nearest-training distance for each true pair, relative to its source-edge length'
    fig.suptitle(f'{dimension}D: {definition}', fontsize=14)
    fig.text(.01, .012, 'Positive favors 262K support; negative favors the smaller, longer-trained map. Colored contributions sum to the black total.\n'
             'Whiskers are the original twelve-contrast conditional intervals. Components are descriptive; all mass keeps the global source15 denominator.\n'
             'Same 2,048 development query families and 262,144 references. Shared-anchor/radius categories are not causal or necessary/sufficient recall conditions.', fontsize=8)
    fig.tight_layout(rect=(0, .10, 1, .96))
    stem = f'{axis}-contributions-{dimension}d'
    fig.savefig(out / (stem + '.png'), dpi=160)
    fig.savefig(out / (stem + '.svg'))
    plt.close(fig)


def run():
    tick = time.monotonic()
    out = Path(os.environ['TRANSFER_OUT'])
    intent = read(H / 'support-bridge-report-intent-v1.json')
    write(out / 'intent.json', intent)
    root = H / 'support-bridge-evaluation-v1'
    tr = read(root / 'terminal.json')
    assert tr['status'] == 'complete' and tr['summary_sha256'] == sha(root / 'summary.json')
    summary = read(root / 'summary.json')
    assert len(summary['cases']) == 16
    panels = read(H / 'dose-control-intent-v1.json')['panels']
    rows, totals, evidence, source_rows = [], [], [], []
    max_error = 0.
    for case in summary['cases']:
        guard()
        name, d = case['name'], case['dimension']
        folder = root / f'{name}-{d}d'
        r = read(folder / 'complete.json')
        assert sha(folder / 'complete.json') == case['receipt_sha256']
        for p, digest in r['bindings'].items():
            assert sha(p) == digest
        for m in r['maps'].values():
            assert m['saved_original_score_max_error'] < 2e-13
            assert m['per_edge_witness']['max_per_edge_credit_error'] < 2e-13
            assert len(m['per_edge_witness']['full_distance_query_witnesses']) == 16
        dose = H / 'dose-evaluation-v1' / folder.name
        dr = read(dose / 'complete.json')
        for pi, pair in enumerate(r['pairs']):
            a, b = pair['candidate'], pair['control']
            old_contrasts = [c for c in dr['contrasts'] if c['candidate'] == a and c['control'] == b]
            assert old_contrasts == pair['original_overall_contrasts']
            original_delta = bound(dose, a + '-recall.f64.npy') - bound(H / 'large-evaluation-v1' / folder.name, b + '-recall.f64.npy')
            for j, c in enumerate(old_contrasts):
                totals.append({'representation': name, 'dimension': d, 'pair': pi,
                    'small': a, 'large': b, 'budget': BUDGETS[j], 'larger_minus_smaller_pp': -100 * c['delta'],
                    'CI_low_pp': -100 * c['conditional_family_adjusted95_interval'][1],
                    'CI_high_pp': -100 * c['conditional_family_adjusted95_interval'][0]})
            overall_gain_loss = None
            for axis in ['anchor', 'radius']:
                ar = pair['axes'][axis]
                assert ar['maximum_query_reconstruction_error'] < 2e-13
                # Original "gain" means gain by the smaller support; swap for presentation.
                loss = bound(folder, f'{a}-minus-{b}-{axis}-gain.f64.npy', r)
                gain = bound(folder, f'{a}-minus-{b}-{axis}-loss.f64.npy', r)
                raw_net = bound(folder, f'{a}-minus-{b}-{axis}-net.f64.npy', r)
                np.testing.assert_allclose(raw_net, loss - gain, atol=2e-13, rtol=0)
                np.testing.assert_allclose(loss.mean(0), ar['gained_means'], atol=2e-13, rtol=0)
                np.testing.assert_allclose(gain.mean(0), ar['lost_means'], atol=2e-13, rtol=0)
                cg, cl = collapse(gain, axis), collapse(loss, axis)
                combined = np.stack([cg.sum(-1), cl.sum(-1)])
                if overall_gain_loss is None:
                    overall_gain_loss = combined
                else:
                    np.testing.assert_allclose(combined, overall_gain_loss, atol=2e-13, rtol=0)
                net = cg - cl
                error = float(np.max(abs(net.sum(-1) + original_delta)))
                assert error < 2e-13
                max_error = max(max_error, error)
                truth_mass = collapse(ar['transition_truth_mass_means'], axis)
                assert abs(truth_mass.sum() - 1) < 2e-13
                for j, budget in enumerate(BUDGETS):
                    for k, label in enumerate(GROUP_LABELS[axis]):
                        rows.append({'representation': name, 'dimension': d, 'pair': pi,
                            'small': a, 'large': b, 'budget': budget, 'axis': axis, 'group': label,
                            'source_truth_mass_percent': 100 * truth_mass[k],
                            'larger_support_gained_pp': 100 * cg[:, j, k].mean(),
                            'larger_support_lost_pp': 100 * cl[:, j, k].mean(),
                            'larger_minus_smaller_pp': 100 * net[:, j, k].mean(),
                            'descriptive_not_causal': True})
                    source_rows.append({'representation': name, 'dimension': d, 'pair': pi, 'axis': axis,
                        'budget': budget, 'larger_support_gained_pp': 100 * cg[:, j].sum(-1).mean(),
                        'larger_support_lost_pp': 100 * cl[:, j].sum(-1).mean(),
                        'larger_minus_smaller_pp': 100 * net[:, j].sum(-1).mean()})
        evidence.append({'name': name, 'dimension': d, 'receipt_sha256': sha(folder / 'complete.json'),
                         'original_dose_receipt_sha256': sha(dose / 'complete.json')})
    assert len(rows) == 1728 and len(totals) == 192 and len(source_rows) == 384
    export(out / 'all-collapsed-contributions.csv', rows)
    export(out / 'original-overall-contrasts-reversed.csv', totals)
    export(out / 'all-gained-and-lost-mass.csv', source_rows)
    for axis in ['anchor', 'radius']:
        for d in [2, 3]:
            plot(out, axis, d, panels, rows, totals)
    write(out / 'summary.json', {'status': 'complete', 'utc': now(), 'seconds': time.monotonic() - tick,
        'case_count': 16, 'pairs_per_case': 3, 'contribution_rows': len(rows), 'overall_contrasts': len(totals),
        'maximum_per_query_conservation_error': max_error, 'evidence': evidence,
        'source_terminal_sha256': sha(root / 'terminal.json'),
        'files': {p.name: sha(p) for p in out.iterdir() if p.suffix in ['.csv', '.png', '.svg']},
        'new_inference': False, 'cohorts_retained_in_bound_source_receipts': True,
        'interpretation': intent['interpretation']})


if __name__ == '__main__':
    with threadpool_limits(limits=2):
        run()
