"""Complete-stage exports, independent score arithmetic, and original inference."""
import argparse
import collections
import math
import os
from pathlib import Path
import textwrap
import time

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from threadpoolctl import threadpool_limits

from common import H, guard, now, read, sha, write
from report_metric import LABELS, export
from report_followup_round import walk_witnesses

B4 = [15, 250, 2000, 16000]
B5 = B4 + [64000]
OLD_CONTEXT_BUDGETS = [15, 30, 60, 120, 250, 500, 1000, 2000]
ALLOCATIONS = ['parent100_local100', 'parent200_local33']
ROUTERS = ['parent_partition', 'parent_centroid']
CHAIN = ['S_global_stitched', 'A_restricted_neighbors', 'B_local_stitched',
         'C_local_aligned', 'D_raw_sorted_then_align', 'E_raw_original_then_align']
FACTORIAL = ['dose_effect_small', 'dose_effect_large', 'support_effect_200',
             'support_effect_800', 'support_by_dose_interaction']
CONFIG = {
    'representative': ('representative-evaluation-v1', 'representative-support-intent-v1.json', 8, 202610182030),
    'routing': ('coordinate-routing-evaluation-v1', 'coordinate-routing-intent-v1.json', 12, 202610182200),
    'placement': ('placement-mechanism-v1', 'placement-mechanism-intent-v1.json', 46, 202610182230),
    'scaled': ('scaled-evaluation-v1', 'scaled-hierarchy-allocation-intent-v1.json', 20, 202610182130),
    'wide': ('wide-evaluation-v2', 'wide-reference-intent-v1.json', 20, 202610182010),
    'wide_context': ('wide-context-evaluation-v1', 'wide-context-budget-intent-v1.json', 80, 202610182400),
    'scaled_wide': ('scaled-wide-evaluation-v1', 'scaled-wide-evaluation-intent-v1.json', 25, 202610182410),
    'factorial': ('support-dose-factorial-evaluation-v1', 'support-dose-factorial-intent-v1.json', 20, 202610182520),
    'million': ('million-support-evaluation-v2', 'million-support-intent-v1.json', 18, 202610182610),
    'hierarchy_duration': ('hierarchy-duration-evaluation-v1', 'hierarchy-duration-intent-v1.json', 18, 202610182700),
    'family_context': ('family-context-evaluation-v1', 'family-context-intent-v1.json', 36, 202610182810),
    'mixture': ('mixture-support-evaluation-v1', 'mixture-support-intent-v1.json', 8, 202610182900),
    'mature_transfer': ('mature-transfer-evaluation-v1', 'mature-transfer-intent-v1.json', 12, 202610183000),
    'placement_frame': ('placement-frame-evaluation-v1', 'placement-frame-intent-v1.json', 30, 202610183100),
    'long_local_transfer': ('long-local-transfer-evaluation-v1', 'long-local-transfer-intent-v1.json', 6, 202610183300),
}
FIELDS = ['candidate', 'control', 'space', 'truth', 'contrast', 'budget', 'old_budget']


def specification(group, intent):
    columns = []
    def add(a, b, budgets, **extra):
        columns.extend({'candidate': a, 'control': b, **extra, 'budget': v} for v in budgets)
    if group == 'representative':
        for arm in intent['arms']:
            add(arm, 'uniform_whole250', B4)
    elif group == 'routing':
        for arm in ROUTERS:
            add(arm + '_fine', 'source_majority_fine', [15, 250])
        for arm in ROUTERS:
            add(arm + '_fine15_policy', 'whole250', B4)
    elif group == 'placement':
        for a, b in zip(CHAIN[1:], CHAIN[:-1]):
            add(a, b, B4, space='global')
        for a, b in zip(CHAIN[1:], CHAIN[:-1]):
            add(a, b, [15, 250], space='exclusive_fine')
        for arm in CHAIN[1:-1]:
            add(arm, 'whole250', B4, space='global')
    elif group in ['scaled', 'scaled_wide']:
        budgets = B4 if group == 'scaled' else B5
        for a in ALLOCATIONS:
            for b in ['flat250_restart', 'flat263_long']:
                add(a, b, budgets)
        add(ALLOCATIONS[1], ALLOCATIONS[0], budgets)
    elif group == 'wide':
        for pair in intent['primary_contrasts']:
            add(pair['candidate'], pair['control'], B5)
    elif group == 'wide_context':
        for a, b in intent['primary_contrasts']:
            add(a, b, intent['budgets'], truth='current1M')
        for b in OLD_CONTEXT_BUDGETS:
            columns.append({'candidate': '1M_context_effect', 'control': '262K_context_effect',
                            'budget': 4*b, 'old_budget': b, 'truth': 'population_specific_source15'})
    elif group == 'factorial':
        columns = [{'contrast': a, 'budget': b} for a in FACTORIAL for b in B4]
    elif group == 'million':
        from million_support_pipeline_math import columns as million_columns
        columns = million_columns()
    elif group == 'hierarchy_duration':
        from hierarchy_duration_math import columns as duration_columns
        columns = duration_columns()
    elif group == 'family_context':
        from family_context_math import columns as context_columns
        columns = context_columns()
    elif group == 'mixture':
        from mixture_support_math import columns as mixture_columns
        columns = mixture_columns()
    elif group == 'mature_transfer':
        from mature_transfer_math import columns as transfer_columns
        columns = transfer_columns()
    elif group == 'placement_frame':
        from placement_frame_math import columns as frame_columns
        columns = frame_columns()
    elif group == 'long_local_transfer':
        from long_local_transfer_math import columns as long_columns
        columns = long_columns()
    else:
        raise ValueError(group)
    assert len(columns) == CONFIG[group][2]
    return columns


def family_audit(delta, contrasts, replicates, seed):
    """Use scalar sums and direct quantiles, independently of followup_stats."""
    n, m = delta.shape
    assert n == 2048 and m == len(contrasts)
    assert replicates.shape == (20000, m)
    assert np.isfinite(delta).all() and np.isfinite(replicates).all()
    ci = np.quantile(replicates, [.05/(2*m), 1-.05/(2*m)], axis=0).T
    selected = np.random.default_rng(seed).integers(n, size=(128, n))[[0, 127]]
    max_mean, max_boot = 0., 0.
    for j, c in enumerate(contrasts):
        expected = math.fsum(float(x) for x in delta[:, j])/n
        error = abs(expected-c['delta'])
        assert error < 2e-13
        max_mean = max(max_mean, error)
        np.testing.assert_array_equal(c['conditional_family_adjusted95_interval'], ci[j])
        for indices, row in zip(selected, [0, 127]):
            error = abs(math.fsum(float(delta[i, j]) for i in indices)/n-replicates[row, j])
            assert error < 2e-13
            max_boot = max(max_boot, error)
    return {'maximum_scalar_mean_error': max_mean,
            'maximum_first_draw_scalar_bootstrap_error': max_boot,
            'all_original_interval_endpoints_exact': True,
            'independent_bootstrap_witness_columns': m, 'witness_draw_indices': [0, 127]}


class Scores:
    def __init__(self, group, name, d, folder, record, intent, bindings):
        self.group, self.name, self.d = group, name, d
        self.key, self.folder, self.r, self.intent = f'{name}-{d}d', folder, record, intent
        self.bindings, self.cache, self.exported = bindings, {}, {}

    def load(self, folder, filename, expected=None):
        folder = Path(folder)
        path = folder/filename
        if str(path) not in self.cache:
            receipt = read(folder/'complete.json')
            digest = sha(path)
            assert digest == receipt['files'][filename]
            self.bindings[str(folder/'complete.json')] = sha(folder/'complete.json')
            self.bindings[str(path)] = digest
            values = np.load(path)
            assert values.ndim == 2 and len(values) == 2048 and np.isfinite(values).all()
            self.cache[str(path)] = values
        values = self.cache[str(path)]
        if expected is not None:
            np.testing.assert_allclose(values.mean(0), expected, atol=2e-13, rtol=0)
        return values

    def score(self, label, budget, space='global'):
        group, r = self.group, self.r
        folder, filename, expected, budgets = self.folder, label+'-recall.f64.npy', None, B4
        if group == 'representative':
            if label == 'uniform_whole250':
                folder, filename = H/'static-evaluation-v2'/self.key, 'whole250-recall.f64.npy'
                expected = r['uniform_control_means']
            else:
                folder, filename = self.folder/label, 'recall.f64.npy'
                expected = r['arms'][label]['means']
        elif group == 'routing':
            if label == 'whole250':
                folder = H/'static-evaluation-v2'/self.key
                expected = r['whole250_means']
            elif label.endswith('_fine15_policy'):
                arm = label.removesuffix('_fine15_policy')
                filename = arm+'-policy-recall.f64.npy'
                expected = r['policy_means'][arm]
            else:
                arm = 'exclusive_replay' if label == 'source_majority_fine' else label.removesuffix('_fine')
                filename, budgets = arm+'-fine-recall.f64.npy', [15, 250]
                expected = r['fine_means'][arm]
        elif group == 'placement':
            if label == 'whole250':
                folder = H/'static-evaluation-v2'/self.key
                expected = r['whole250_means']
            elif space == 'exclusive_fine':
                filename, budgets = label+'-fine-recall.f64.npy', [15, 250]
                expected = r['maps'][label]['fine_means']
            else:
                expected = r['maps'][label]['global_means']
        elif group == 'wide_context':
            filename, budgets = 'current-'+label+'-recall.f64.npy', self.intent['budgets']
            expected = r['means']['current'][label]
        elif group == 'factorial':
            expected = r['cells'][label]['means']
        elif group == 'million':
            from million_support_pipeline_math import BUDGETS as population_budgets
            filename = space+'-'+label+'-recall.f64.npy'
            budgets = population_budgets[space]
            expected = r['means'][space][label]
        elif group == 'hierarchy_duration':
            if space == 'exclusive_fine':
                filename, budgets = label+'-fine-recall.f64.npy', [15, 250]
                expected = r['fine_means'][label]
            else:
                expected = r['policy_means'][label]
        elif group == 'placement_frame':
            budgets = [15, 250] if space == 'exclusive_fine' else B4
            filename = label+('-fine-recall.f64.npy' if space == 'exclusive_fine' else '-recall.f64.npy')
            expected = r['means'][space][label]
        elif group == 'family_context':
            filename = space+'-'+label+'-recall.f64.npy'
            expected = r['means'][space][label]
        elif group == 'mixture':
            if label == 'uniform_whole250':
                folder, filename = H/'static-evaluation-v2'/self.key, 'whole250-recall.f64.npy'
            elif label == 'farthest_first':
                folder, filename = H/'representative-evaluation-v1'/self.key/'farthest_first', 'recall.f64.npy'
            else:
                assert label == 'mixed25'
                filename = 'recall.f64.npy'
            expected = r['means'][label]
        elif group == 'long_local_transfer':
            if space == 'exclusive_fine':
                budgets, filename = [15, 250], label+'-fine-recall.f64.npy'
                expected = r['fine_means'] if label == 'local100' else r['long_local']['old_fine_means']
            elif label == 'flat263_long':
                folder, filename = H/'large-evaluation-v1'/self.key, 'flat263-long-recall.f64.npy'
                expected = r['means'][label]
            else:
                assert label == 'mature_fine15'
                expected = r['means'][label]
        elif group == 'mature_transfer':
            if label == 'flat263_long':
                folder, filename = H/'large-evaluation-v1'/self.key, 'flat263-long-recall.f64.npy'
            elif label == 'small_fine15':
                folder, filename = H/'zoom-evaluation-v1'/self.key, 'fine15-recall.f64.npy'
            elif label == 'small_whole250':
                folder, filename = H/'static-evaluation-v2'/self.key, 'whole250-recall.f64.npy'
            else:
                assert label == 'mature_fine15'
            expected = r['means'][label]
        else:
            budgets = B5 if group in ['wide', 'scaled_wide'] else B4
            expected = r['means'][label]
        values = self.load(folder, filename, expected)
        assert values.shape == (2048, len(budgets))
        assert np.min(values) >= -2e-13 and np.max(values) <= 1+2e-13
        self.exported[(label, space)] = (budgets, values.mean(0).tolist())
        return values[:, budgets.index(budget)]

    def difference(self, column):
        b = column['budget']
        if self.group == 'placement_frame':
            from placement_frame_math import CELLS, EFFECTS
            a, z, c, d = [self.score(cell, b, column['space']) for cell in CELLS]
            return [z-a, d-c, c-a, d-z, (d-z)-(c-a)][EFFECTS.index(column['contrast'])]
        if self.group == 'family_context':
            a, z, pop = column['candidate'], column['control'], column['truth']
            if pop in ['family', 'random']:
                return self.score(a, b, pop)-self.score(z, b, pop)
            if pop == 'family_minus_random_interaction':
                return (self.score(a, b, 'family')-self.score(a, b, 'random'))-(self.score(z, b, 'family')-self.score(z, b, 'random'))
            assert pop == 'family_minus_random_population' and a == z
            return self.score(a, b, 'family')-self.score(a, b, 'random')
        if self.group == 'million':
            return self.score(column['candidate'], b, column['truth'])-self.score(column['control'], b, column['truth'])
        if self.group == 'hierarchy_duration' and 'contrast' in column:
            from hierarchy_duration_math import CELLS, EFFECTS
            a, z, c, d = [self.score(cell, b, 'exclusive_fine') for cell in CELLS]
            return [z-a, d-c, c-a, d-z, (d-z)-(c-a)][EFFECTS.index(column['contrast'])]
        if self.group == 'factorial':
            s0, s1, l0, l1 = [self.score(n, b) for n in ['small200', 'small800', 'large200', 'large800']]
            # The interaction's alternative algebraic form checks the evaluation implementation.
            return [s1-s0, l1-l0, l0-s0, l1-s1, (l1-s1)-(l0-s0)][FACTORIAL.index(column['contrast'])]
        if self.group == 'wide_context' and 'old_budget' in column:
            folder = H/'context-budget-decomposition-v1'/self.key
            old = read(folder/'complete.json')
            assert old['budgets'] == OLD_CONTEXT_BUDGETS
            j = old['budgets'].index(column['old_budget'])
            a, c = [self.load(folder, arm+'-recall.f64.npy')[:, j] for arm in ['target', 'exclusive']]
            return self.score('target', b)-self.score('exclusive', b)-(a-c)
        return self.score(column['candidate'], b, column.get('space', 'global'))-self.score(column['control'], b, column.get('space', 'global'))


def cohort_audit(name, key, inference, delta, columns, bindings):
    root = H/'cohorts-v1'/name
    receipt = read(root/'complete.json')
    assert sha(root/'labels.json') == receipt['files']['labels.json']
    bindings[str(root/'complete.json')] = sha(root/'complete.json')
    bindings[str(root/'labels.json')] = sha(root/'labels.json')
    labels = read(root/'labels.json')
    boundary = H/'static-evaluation-v2'/key/'query-boundary.bool.npy'
    assert sha(boundary) == inference['boundary_sha256']
    bindings[str(boundary)] = sha(boundary)
    labels['boundary'] = np.where(np.load(boundary), 'boundary', 'interior').tolist()
    assert set(labels) == set(inference['cohorts'])
    rows, summaries = [], []
    for axis, raw in labels.items():
        values = np.asarray(raw)
        original = inference['cohorts'][axis]
        assert set(np.unique(values)) == set(original['groups'])
        eligible = []
        for label in np.unique(values):
            mask = values == label
            n = int(mask.sum())
            means = delta[mask].mean(0)
            source = original['groups'][str(label)]
            assert source['queries'] == n and source['eligible'] == (n >= 40)
            np.testing.assert_allclose(means, source['delta_means'], atol=2e-13, rtol=0)
            if n >= 40:
                eligible.append(means)
            for j, c in enumerate(columns):
                rows.append({'axis': axis, 'group': str(label), 'queries': n, 'eligible': n >= 40,
                             **{f: c.get(f, '') for f in FIELDS}, 'descriptive_delta_pp': 100*float(means[j])})
        assert set(original['unassessable_groups']) == {g for g, v in original['groups'].items() if not v['eligible']}
        if eligible:
            macro, worst = np.mean(eligible, axis=0), np.min(eligible, axis=0)
            np.testing.assert_allclose(macro, original['eligible_macro'], atol=2e-13, rtol=0)
            np.testing.assert_allclose(worst, original['worst_eligible'], atol=2e-13, rtol=0)
        else:
            assert original['eligible_macro'] is None and original['worst_eligible'] is None
            macro = worst = [None]*len(columns)
        for j, c in enumerate(columns):
            summaries.append({'axis': axis, 'eligible_groups': len(eligible),
                'unassessable_groups': len(original['unassessable_groups']), **{f: c.get(f, '') for f in FIELDS},
                'descriptive_macro_pp': None if macro[j] is None else 100*float(macro[j]),
                'descriptive_worst_pp': None if worst[j] is None else 100*float(worst[j])})
    return rows, summaries


def view_key(column):
    return tuple(column.get(f, '') for f in ['candidate', 'control', 'space', 'truth', 'contrast'])


def preflight():
    counts = {}
    for group, (_, filename, size, _) in CONFIG.items():
        columns = specification(group, read(H/filename))
        assert len({tuple(sorted(c.items())) for c in columns}) == size
        counts[group] = size
    # A completed, previously inspected study exercises the independent family
    # arithmetic without opening any partially completed study's new outcomes.
    folder = H/'dose-evaluation-v1/monet-clip512-2d'
    r = read(folder/'complete.json')
    inference = r.get('inference', r)
    arrays = []
    for c in inference['contrasts']:
        source = H/'large-evaluation-v1/monet-clip512-2d'
        a = np.load(folder/(c['candidate']+'-recall.f64.npy'))
        b = np.load(source/(c['control']+'-recall.f64.npy'))
        arrays.append(a[:, B4.index(c['budget'])]-b[:, B4.index(c['budget'])])
    delta = np.column_stack(arrays)
    bootpath = folder/'paired-bootstrap-delta.f64.npy'
    assert sha(bootpath) == inference['bootstrap_sha256']
    boot = np.load(bootpath)
    check = family_audit(delta, inference['contrasts'], boot, inference['bootstrap']['seed'])
    bad = [dict(c) for c in inference['contrasts']]
    bad[0]['delta'] += .001
    rejected = False
    try:
        family_audit(delta, bad, boot, inference['bootstrap']['seed'])
    except AssertionError:
        rejected = True
    assert rejected
    return {'status': 'passed', 'column_counts': counts, 'completed_dose_family_audit': check,
            'corrupt_mean_rejected': True, 'source_receipt_sha256': sha(folder/'complete.json'),
            'new_partial_quality_opened': False,
            'scope': 'Report schema and statistical arithmetic preflight. Full score-file aliases, bindings and cohort reconstruction are enforced on each complete source stage.'}


def plots(out, group, panels, columns, rows, references):
    names = read(H/'dose-control-intent-v1.json')['panels']
    labels = dict(zip(names, LABELS))
    views = list(dict.fromkeys(view_key(c) for c in columns))
    budgets = sorted({c['budget'] for c in columns})
    index = {(r['representation'], r['dimension'], view_key(r), r['budget']): r for r in rows}
    plt.rcParams.update({'font.size': 9, 'axes.spines.top': False, 'axes.spines.right': False})
    figures = []
    for vi in range(0, len(views), 3):
        for bi in range(0, len(budgets), 4):
            subset, bs = views[vi:vi+3], budgets[bi:bi+4]
            if not any((panels[0], 2, v, b) in index for v in subset for b in bs):
                continue
            population_label = '1,048,576 or262,144 references (panel-specific)' if group == 'million' else f'{references:,} references'
            if group == 'family_context':
                population_label = '262,144 + M references; panel-specific M, equal across family/random'
            footer_paragraphs = [f'{population_label}; 2,048 development query families. Original {CONFIG[group][2]}-contrast conditional family per representation/dimension.',
                'Paired representations are not independent corpora. Intervals crossing zero do not establish equivalence; cohort exports are descriptive.',
                'Density-effect interactions use population-specific source15 truth. Static maps, fine views and multilevel policies retain their registered scope.']
            width = 5*len(bs)
            footer = '\n'.join(textwrap.fill(p, max(40, int((width-.3)*72/4.1))) for p in footer_paragraphs)
            footer_inches = .18*(footer.count('\n')+1)+.18
            reserved_inches = footer_inches+.9
            height = 4.5*len(subset)+reserved_inches+.55
            fig, axes = plt.subplots(len(subset), len(bs), figsize=(width, height), sharey=True, squeeze=False)
            for i, view in enumerate(subset):
                a, c, space, truth, effect = view
                title = effect.replace('_', ' ') if effect else a.replace('_', ' ')+' minus '+c.replace('_', ' ')
                if effect == 'reference_expansion_interaction':
                    title += ' / '+a.replace('_', ' ')+' minus '+c.replace('_', ' ')
                if space:
                    title += ' / '+space.replace('_', ' ')
                if truth == 'population_specific_source15':
                    title += ' / changed truth populations'
                elif group == 'million':
                    title += ' / '+truth+' references'
                elif group == 'family_context':
                    if truth == 'family_minus_random_population':
                        title = a.replace('_', ' ')+' / family minus random population'
                    else:
                        title += ' / '+truth.replace('_', ' ')
                for j, b in enumerate(bs):
                    ax = axes[i, j]
                    if (panels[0], 2, view, b) not in index:
                        ax.text(.5, .5, 'Not registered', ha='center', va='center', transform=ax.transAxes)
                        ax.set_facecolor('#f4f4f4')
                    else:
                        for d, offset, color, marker in [(2, -.14, '#0072b2', 'o'), (3, .14, '#d55e00', 's')]:
                            rs = [index[(n, d, view, b)] for n in panels]
                            y = np.arange(len(panels))+offset
                            ax.hlines(y, [r['CI_low_pp'] for r in rs], [r['CI_high_pp'] for r in rs], color=color)
                            ax.scatter([r['delta_pp'] for r in rs], y, color=color, marker=marker, s=20, label=f'{d}D')
                    ax.axvline(0, color='#888888', lw=.8)
                    ax.set_yticks(np.arange(len(panels)), [labels[n] for n in panels])
                    ax.set_title(textwrap.fill(title, 44)+f'\nB{b:,}', fontsize=8.5)
                    ax.set_xlabel('Candidate minus control (pp)')
                    ax.grid(axis='x', alpha=.15)
            axes[0, 0].invert_yaxis()
            for ax in axes.flat:
                if ax.get_legend_handles_labels()[0]:
                    handles, legend = ax.get_legend_handles_labels()
                    break
            legend_artist = fig.legend(handles, legend, loc='lower center', bbox_to_anchor=(.5, (footer_inches+.22)/height), ncol=2, frameon=False)
            title = group.replace('_', ' ').title()+': every registered comparison'
            title_artist = fig.suptitle(textwrap.fill(title, max(24, int(width*72/8.5))), fontsize=14)
            footer_artist = fig.text(.01, .08/height, footer, fontsize=8, va='bottom')
            fig.tight_layout(rect=(0, reserved_inches/height, 1, .95))
            fig.canvas.draw()
            renderer = fig.canvas.get_renderer()
            titlebox = title_artist.get_window_extent(renderer)
            assert titlebox.x0 >= 0 and titlebox.x1 <= fig.bbox.width, 'figure title must fit canvas'
            assert titlebox.y0 >= 0 and titlebox.y1 <= fig.bbox.height, 'figure title must fit canvas'
            footbox, legbox = footer_artist.get_window_extent(renderer), legend_artist.get_window_extent(renderer)
            assert footbox.x0 >= 0 and footbox.x1 <= fig.bbox.width and footbox.y0 >= 0
            assert footbox.y1 < legbox.y0, 'scope footer must remain separate from legend'
            assert legbox.y1 < min(ax.get_tightbbox(renderer).y0 for ax in axes.flat), 'legend must not overlap plot labels'
            stem = f'contrasts-v{vi//3+1}-b{bi//4+1}'
            for extension in ['png', 'svg']:
                fig.savefig(out/(stem+'.'+extension), dpi=160)
            plt.close(fig)
            figures.append(stem)
    return figures


def run(group, report_intent_name='policy-comparison-report-intent-v1.json'):
    tick = time.monotonic()
    out = Path(os.environ['TRANSFER_OUT'])
    report_intent = read(H/report_intent_name)
    stage, intent_name, family, seed = CONFIG[group]
    assert sha(H/intent_name) == report_intent['groups'][group]['source_intent_sha256']
    intent = read(H/intent_name)
    columns = specification(group, intent)
    write(out/'intent.json', report_intent)
    root = H/stage
    terminal = read(root/'terminal.json')
    assert terminal['status'] == 'complete' and terminal['summary_sha256'] == sha(root/'summary.json')
    summary = read(root/'summary.json')
    panels = intent['panels']
    assert {(c['name'], c['dimension']) for c in summary['cases']} == {(n, d) for n in panels for d in [2, 3]}
    assert len(summary['cases']) == len(panels)*2
    bindings = {str(root/'terminal.json'): sha(root/'terminal.json'), str(root/'summary.json'): sha(root/'summary.json'), str(H/intent_name): sha(H/intent_name)}
    rows, cohort_rows, cohort_summaries, score_rows, audits = [], [], [], [], []
    for case in summary['cases']:
        guard()
        name, d = case['name'], case['dimension']
        key = f'{name}-{d}d'
        folder = root/key
        assert sha(folder/'complete.json') == case['receipt_sha256']
        r = read(folder/'complete.json')
        assert r['name'] == name and r['dimension'] == d and r['status'] == 'complete'
        bindings[str(folder/'complete.json')] = sha(folder/'complete.json')
        inference = r.get('inference', r)
        assert [{k: v for k, v in c.items() if k not in ['delta', 'conditional_family_adjusted95_interval']} for c in inference['contrasts']] == columns
        boot = inference['bootstrap']
        assert boot['draws'] == 20000 and boot['family_size'] == family and boot['seed'] == seed
        assert boot['independent_scalar_max_error'] < 2e-13
        for filename, digest in r.get('files', {}).items():
            assert sha(folder/filename) == digest
        for field in ['bindings', 'original_coordinate_bindings']:
            for path, digest in r.get(field, {}).items():
                assert sha(path) == digest
                bindings[path] = digest
        for path, value in r.get('input_receipts', {}).items():
            if isinstance(value, dict):
                path, digest = value['path'], value['sha256']
            else:
                digest = value
            assert sha(path) == digest
            bindings[path] = digest
        walk_witnesses(r)
        roles = H/'evaluation-panels-v1'/name
        assert sha(roles/'complete.json') == inference['role_receipt_sha256']
        rr = read(roles/'complete.json')
        assert sha(roles/'query-family.npy') == rr['files']['query-family.npy']
        families = np.load(roles/'query-family.npy')
        assert len(families) == len(np.unique(families)) == 2048
        bindings[str(roles/'complete.json')] = sha(roles/'complete.json')
        bindings[str(roles/'query-family.npy')] = sha(roles/'query-family.npy')
        scores = Scores(group, name, d, folder, r, intent, bindings)
        delta = np.column_stack([scores.difference(c) for c in columns])
        if 'query-delta.f64.npy' in r.get('files', {}):
            np.testing.assert_allclose(delta, np.load(folder/'query-delta.f64.npy'), atol=2e-13, rtol=0)
        bootpath = folder/'paired-bootstrap-delta.f64.npy'
        assert sha(bootpath) == inference['bootstrap_sha256']
        bindings[str(bootpath)] = sha(bootpath)
        check = family_audit(delta, inference['contrasts'], np.load(bootpath), seed)
        prefix = {'study': group, 'representation': name, 'dimension': d}
        for c in inference['contrasts']:
            lo, hi = c['conditional_family_adjusted95_interval']
            rows.append({**prefix, **{f: c.get(f, '') for f in FIELDS}, 'delta_pp': 100*c['delta'],
                         'CI_low_pp': 100*lo, 'CI_high_pp': 100*hi, 'family_size': family,
                         'interval_sign': 'positive' if lo > 2e-13 else 'negative' if hi < -2e-13 else 'crosses_zero'})
        groups, summaries = cohort_audit(name, key, inference, delta, columns, bindings)
        cohort_rows.extend({**prefix, **x} for x in groups)
        cohort_summaries.extend({**prefix, **x} for x in summaries)
        for (label, space), (budgets, means) in scores.exported.items():
            score_rows.extend({**prefix, 'arm': label, 'space': space, 'budget': b, 'recall_percent': 100*v} for b, v in zip(budgets, means))
        audits.append({'name': name, 'dimension': d, 'receipt_sha256': case['receipt_sha256'], **check,
                       'all_original_cohorts_reconstructed': True})
    assert len(rows) == len(panels)*2*family
    for filename, data in [('all-fixed-contrasts.csv', rows), ('all-cohort-results.csv', cohort_rows),
                           ('cohort-macro-and-worst.csv', cohort_summaries), ('all-primary-score-means.csv', score_rows)]:
        export(out/filename, data)
    references = 1048576 if group in ['wide', 'wide_context', 'scaled_wide'] else 262144
    figures = plots(out, group, panels, columns, rows, references)
    grouped = collections.defaultdict(list)
    for row in rows:
        grouped[(view_key(row), row['budget'])].append(row)
    totals = [{'comparison': list(v), 'budget': b, 'cases': len(rs),
               'interval_sign_counts': dict(collections.Counter(r['interval_sign'] for r in rs)),
               'delta_pp_range': [min(r['delta_pp'] for r in rs), max(r['delta_pp'] for r in rs)],
               'case_results': rs} for (v, b), rs in grouped.items()]
    write(out/'summary.json', {'status': 'complete', 'utc': now(), 'seconds': time.monotonic()-tick,
          'group': group, 'case_count': len(audits), 'contrast_count': len(rows), 'cohort_rows': len(cohort_rows),
          'groups': totals, 'audits': audits, 'bindings': bindings, 'figures': figures,
          'files': {p.name: sha(p) for p in out.iterdir() if p.suffix in ['.csv', '.png', '.svg']},
          'no_new_inference_or_selection': True, 'scope': report_intent['scope'],
          'scientific_source_checks': 'Bound completed-stage receipts retain placement, search and distance witnesses. This report reconstructs saved score arithmetic, inference and cohorts; it does not rerun placement or source search.'})


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--group', choices=list(CONFIG), required=True)
    args = parser.parse_args()
    with threadpool_limits(limits=2):
        run(args.group)
