"""Join completed evidence without pooling corpora or generating new inference."""
import os
from pathlib import Path
import time
import textwrap
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from threadpoolctl import threadpool_limits
from common import H, guard, now, read, sha, write
from report_metric import LABELS, export


class Evidence:
    def __init__(self):
        self.bindings = {}

    def load(self, path, expected=None):
        path = Path(path)
        digest = sha(path)
        if expected is not None:
            assert digest == expected, str(path)
        self.bindings[str(path)] = digest
        return read(path)

    def completed(self, stage, expected=None):
        root = H/stage
        terminal = self.load(root/'terminal.json')
        assert terminal['status'] == 'complete'
        summary = self.load(root/'summary.json', terminal['summary_sha256'])
        if expected is not None:
            assert sha(root/'summary.json') == expected
        return summary


def geometry(intent, e):
    family = e.completed('family-geometry-v1')
    by_family = {(c['name'], c['training_rows']): c for c in family['cases']}
    bridge = e.completed('support-source-report-v1')
    assert bridge['panels'] == intent['panels']
    selected = e.load(H/'representative-routing-inspection-v1.json')
    assert selected['status'] == 'passed'
    coverage = {r['name']: r for r in selected['source_coverage_checks']}
    paired = e.completed('paired-spaces-v1')
    pairs, neighbor_agreement = [], {}
    for pair in paired['pairs']:
        for p, digest in pair['bindings'].items():
            # Bind receipts only; earlier qualified pair study retains array checks.
            if p.endswith('.json'):
                e.load(p, digest)
        q = pair['query_truth']
        assert q['references'] == 262144 and q['queries'] == 2048
        a, b = pair['representations']
        pair_record = {'first': a, 'second': b, 'query_source15_weighted_agreement_percent': 100*q['mean_shared_weighted_mass'],
            'training65K_neighbor_ID_overlap_percent': 100*pair['graphs']['profiles-v1']['mean_identity_overlap_at15'],
            'training262K_neighbor_ID_overlap_percent': 100*pair['graphs']['scale-profiles-v1']['mean_identity_overlap_at15'],
            'scope': 'Matched identities; graph lists are deterministic15 IDs, query truth retains complete cutoff ties. Different representations, not architecture-only causality.'}
        pairs.append(pair_record)
        neighbor_agreement[a] = neighbor_agreement[b] = pair_record['query_source15_weighted_agreement_percent']
    rows = []
    for i, name in enumerate(intent['panels']):
        train = e.load(H/'training-panels-v1'/name/'complete.json')
        source = train['source']
        for n, stage in [(65536, 'profiles-v1'), (262144, 'scale-profiles-v1')]:
            p = H/stage/name/'complete.json'
            r = e.load(p)
            assert r['rows'] == n and r['training_receipt_sha256'] == sha(H/'training-panels-v1'/name/'complete.json')
            f = by_family[(name, n)]
            fr = e.load(H/'family-geometry-v1'/f'{name}-{n}'/'complete.json', f['receipt_sha256'])
            assert fr['source_profile_receipt_sha256'] == sha(p)
            all_rows = f['all_rows']
            assert all_rows['rows'] == n and all_rows['assessable']
            s, hub = r['spectrum'], r['hubness_k15']
            old, outside = all_rows['original_TWONN_on_common_rows'], all_rows['outside_own_family_TWONN_on_common_rows']
            c = coverage[name]
            row = {'representation': name, 'source_population_name': source['name'], 'support_rows': n,
                'embedding_dimensions': train['dim'], 'source_rows_if_declared': source.get('rows'),
                'paired_source15_agreement_percent': neighbor_agreement.get(name),
                'mean_direction_norm': s['mean_direction_norm'], 'participation_rank': s['participation_rank'],
                'participation_rank_over_embedding_width': s['participation_rank']/train['dim'],
                'top10_variance_fraction': s['variance_top1_top10_top50'][1],
                'random_distance_over_neighbor15_median': r['contrast_median_random_over_k15'],
                'neighbor15_radius_p90_over_p10': r['density_radius15_p90_over_p10'],
                'hub_top1percent_edge_share': hub['top1pct_edge_share'], 'zero_indegree_fraction': hub['zero_indegree_fraction'],
                'mutual_neighbor15_edge_fraction': r['k15_mutual_edge_fraction'],
                'largest_component_fraction': r['largest_component_fraction'],
                'same_family_nearest_neighbor_fraction': all_rows['same_family_neighbor_fractions']['1'],
                'same_family_top15_fraction': all_rows['same_family_neighbor_fractions']['15'],
                'TWONN_raw_common_rows': old, 'TWONN_outside_family_common_rows': outside,
                'TWONN_outside_over_raw_ratio': outside/old,
                'common_dimension_eligible_rows': all_rows['common_eligible_rows'],
                'source15_mass_both_anchors_closer_percent': bridge['source_mass_percent'][str(n)][i][0],
                'source15_mass_any_shared15_anchor_percent': bridge['source_mass_percent'][str(n)][i][1],
                'FPS_uniform_common_unselected_mean_distance': c['common_unselected_mean_uniform_farthest'][0],
                'FPS_farthest_common_unselected_mean_distance': c['common_unselected_mean_uniform_farthest'][1],
                'FPS_uniform_common_unselected_max_distance': c['common_unselected_max_uniform_farthest'][0],
                'FPS_farthest_common_unselected_max_distance': c['common_unselected_max_uniform_farthest'][1],
                'FPS_query_mean_distance_change': c['query_mean_distance_change'],
                'FPS_descriptor_support_rows': 65536,
                'scope': 'Training profiles at stated support size; FPS descriptors always compare65K selections from262K reservoir. Dimension estimates and rank are different descriptors, not certified manifold dimensions.'}
            assert all(np.isfinite(v) for v in row.values() if isinstance(v, (int, float)))
            rows.append(row)
    assert len(rows) == 16
    return rows, pairs


def contrasts(intent, e):
    rows = []
    families = {'static-inference-v1': 16, 'zoom-inference-v1': 16, 'context-budget-decomposition-v1': 48,
        'dose-evaluation-v1': 12, 'representative-evaluation-v1': 8, 'metric-evaluation-v1': 8, 'coordinate-routing-evaluation-v1': 12}
    scope = {'static-inference-v1': 'static map; seam solve adds work',
        'zoom-inference-v1': 'multiple-view zoom policy', 'context-budget-decomposition-v1': 'two-view union or its registered controls',
        'dose-evaluation-v1': 'support size and training schedule; matched rowepochs not runtime',
        'representative-evaluation-v1': 'same-size support selection; extra selection work',
        'metric-evaluation-v1': 'original-source truth after training-fitted metric transform',
        'coordinate-routing-evaluation-v1': 'fine routing/placement context or multiple-view policy'}
    for stage, digest in intent['all_contrast_stages'].items():
        summary = e.completed(stage, digest)
        cases = summary['cases']
        assert {(c['name'], c['dimension']) for c in cases} == {(n, d) for n in intent['panels'] for d in [2, 3]}
        for case in cases:
            guard()
            key = f"{case['name']}-{case['dimension']}d"
            path = H/stage/key/'complete.json'
            r = e.load(path, case['receipt_sha256'])
            inf = r.get('inference', r)
            cc = r.get('original_truth_primary_contrasts', r.get('contrasts', inf.get('contrasts')))
            boot = inf if 'draws' in inf else inf['bootstrap']
            assert len(cc) == families[stage] == boot.get('family_size', boot.get('metrics_in_family'))
            assert boot['draws'] == 20000 and boot['independent_scalar_max_error'] < 2e-13
            role = H/'evaluation-panels-v1'/case['name']/'complete.json'
            expected_role = r.get('source_roles_sha256', r.get('role_receipt_sha256', inf.get('role_receipt_sha256')))
            e.load(role, expected_role)
            assert expected_role == sha(role)
            for c in cc:
                lo, hi = c.get('conditional_family_adjusted95_interval', c.get('conditional_family_adjusted95_percentile_interval'))
                assert lo <= hi and all(np.isfinite(v) for v in [lo, hi, c['delta']])
                candidate, control = (c['arm'], 'original_whole250') if stage == 'metric-evaluation-v1' else (c['candidate'], c['control'])
                rows.append({'study': stage, 'representation': case['name'], 'dimension': case['dimension'],
                    'references': 262144, 'queries': 2048, 'candidate': candidate, 'control': control, 'budget': c['budget'],
                    'delta_pp': 100*c['delta'], 'CI_low_pp': 100*lo, 'CI_high_pp': 100*hi,
                    'original_conditional_family_size': families[stage],
                    'interval_sign': 'positive' if lo > 2e-13 else 'negative' if hi < -2e-13 else 'crosses_zero',
                    'map_scope': scope[stage], 'source_case_and_cohort_receipt': str(path), 'source_receipt_sha256': sha(path)})
    assert len(rows) == 1920
    return rows


def classify(intent, geometry_rows, effect_rows):
    lookup = {(r['study'], r['representation'], r['dimension'], r['candidate'], r['control'], r['budget']): r for r in effect_rows}
    result = []
    for name in intent['panels']:
        g = next(r for r in geometry_rows if r['representation'] == name and r['support_rows'] == 65536)
        def signs(stage, candidate, control, budget, sign):
            return all(lookup[(stage, name, d, candidate, control, budget)]['interval_sign'] == sign for d in [2, 3])
        dose = all(signs('dose-evaluation-v1', a, b, 2000, 'positive') for a, b in
            [('small800', 'coarse200'), ('small1052-restart', 'flat263-restart'), ('small1052-long', 'flat263-long')])
        local = signs('zoom-inference-v1', 'fine15', 'whole250', 15, 'positive') and signs('zoom-inference-v1', 'fine15', 'whole250', 2000, 'negative')
        family = g['same_family_nearest_neighbor_fraction'] >= .1 and g['TWONN_outside_over_raw_ratio'] >= 1.25
        minimax = (g['FPS_farthest_common_unselected_max_distance'] < g['FPS_uniform_common_unselected_max_distance']
            and g['FPS_farthest_common_unselected_mean_distance'] > g['FPS_uniform_common_unselected_mean_distance']
            and g['FPS_query_mean_distance_change'] > 0 and signs('representative-evaluation-v1', 'farthest_first', 'uniform_whole250', 250, 'negative'))
        result.append({'representation': name, 'family_sensitive_neighborhood_descriptor': family,
            'smaller_longer_broad_advantage_all_three_dose_controls_both_dimensions': dose,
            'fine_policy_tight_gain_broad_loss_both_dimensions': local,
            'minimax_typical_distance_fidelity_tradeoff': minimax,
            'same_family_NN1_percent_65K': 100*g['same_family_nearest_neighbor_fraction'],
            'outside_family_TWONN_ratio_65K': g['TWONN_outside_over_raw_ratio'],
            'paired_model_source15_agreement_percent': g['paired_source15_agreement_percent'],
            'scope': 'Retrospective descriptive flags with registered display rules. Not a predictive classifier, causal attribution or fresh validation.'})
    return result, lookup


def plots(out, intent, lookup):
    labels = dict(zip(intent['panels'], LABELS))
    cases = [(n, d) for n in intent['panels'] for d in [2, 3]]
    columns = intent['figure_columns']
    plt.rcParams.update({'font.size': 9})
    figures = []
    for b in intent['figure_budgets']:
        values = np.array([[lookup[(c['stage'], n, d, c['candidate'], c['control'], b)]['delta_pp'] for c in columns] for n, d in cases])
        fig, ax = plt.subplots(figsize=(16, 10))
        heat = ax.imshow(values, cmap='RdBu', vmin=-15, vmax=15, aspect='auto')
        for i, (n, d) in enumerate(cases):
            for j, c in enumerate(columns):
                row = lookup[(c['stage'], n, d, c['candidate'], c['control'], b)]
                mark = '*' if row['interval_sign'] != 'crosses_zero' else ''
                ax.text(j, i, f"{row['delta_pp']:+.2f}{mark}", ha='center', va='center',
                    color='white' if abs(values[i, j]) > 8 else '#111111', fontsize=9)
        ax.set_yticks(range(16), [f'{labels[n]} / {d}D' for n, d in cases])
        ax.set_xticks(range(len(columns)), [textwrap.fill(c['label'], 23) for c in columns])
        ax.xaxis.tick_top()
        ax.tick_params(axis='both', length=0, pad=8)
        for y in np.arange(1.5, 16, 2):
            ax.axhline(y, color='white', lw=1.5)
        fig.colorbar(heat, ax=ax, label='Candidate minus control: source15 recall (pp)', shrink=.75, extend='both')
        ax.set_title(f'Completed mechanism evidence at map budget {b:,}', pad=58, fontsize=14)
        foot = ('Each cell retains its original conditional interval; * means that interval excludes zero. Family sizes differ by study: seam16, zoom16, context48, sampling8, dose12, metric8.\n'
                '2,048 development query families;262,144 references. Five corpus families; paired representations are not independent replications. No new pooled inference.\n'
                'Columns have different map, work and control scopes. Local/second-view policies are not single static maps. Metric scores retain original-source truth.\n'
                'Colors saturate at ±15 pp; labels retain actual values. All1,920 original contrasts and links to cohort evidence are exported, including controls absent from this figure.')
        footer = fig.text(.015, .012, foot, fontsize=8, va='bottom')
        fig.tight_layout(rect=(0, .10, 1, .98))
        fig.canvas.draw()
        box = footer.get_window_extent(fig.canvas.get_renderer())
        assert box.x1 < fig.bbox.width and box.y1 < ax.get_tightbbox(fig.canvas.get_renderer()).y0
        stem = f'mechanism-matrix-B{b}'
        for ext in ['png', 'svg']:
            fig.savefig(out/(stem+'.'+ext), dpi=150)
        plt.close(fig)
        figures.append(stem)
    return figures


def run():
    tick = time.monotonic()
    out = Path(os.environ['TRANSFER_OUT'])
    e = Evidence()
    intent = e.load(H/'mechanism-evidence-matrix-intent-v1.json')
    write(out/'intent.json', intent)
    for p, digest in intent['supporting_receipts'].items():
        e.load(p, digest)
    g, pairs = geometry(intent, e)
    effects = contrasts(intent, e)
    classes, lookup = classify(intent, g, effects)
    for filename, rows in [('training-space-descriptors.csv', g), ('all-completed-original-contrasts.csv', effects),
        ('descriptive-evidence-classes.csv', classes), ('matched-model-neighbor-agreement.csv', pairs)]:
        export(out/filename, rows)
    figures = plots(out, intent, lookup)
    result = {'status': 'complete', 'utc': now(), 'seconds': time.monotonic()-tick,
        'geometry_rows': len(g), 'contrast_rows': len(effects), 'representation_rows': len(classes),
        'descriptive_classes': classes, 'matched_pairs': pairs, 'figures': figures,
        'bindings': e.bindings, 'files': {p.name: sha(p) for p in out.iterdir() if p.suffix in ['.csv', '.png', '.svg']},
        'no_new_map_quality_or_inference': True, 'fresh_validation_quality_opened': False,
        'scope': intent['scope'], 'rules': intent['descriptive_flags']}
    assert sum(p.stat().st_size for p in out.rglob('*') if p.is_file()) < .25*2**30
    write(out/'summary.json', result)


if __name__ == '__main__':
    with threadpool_limits(limits=1):
        run()
