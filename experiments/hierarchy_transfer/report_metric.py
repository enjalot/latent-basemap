"""Audit and export completed geometry interventions on both neighbor tasks."""
import collections
import csv
import os
from pathlib import Path
import time
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from threadpoolctl import threadpool_limits
from common import H, read, write, sha, now, guard
from inference import intervals
from report_followup_round import walk_witnesses
from wide_context_math import bound


LABELS = ['MONET / CLIP', 'MONET / DINO', 'OpenAlex / DenseOn', 'Fineweb / Jina',
          'Pile / Jina', 'Wikipedia / MiniLM', 'Paired Fineweb / Jina', 'Paired Fineweb / Qwen']
BUDGETS = [15, 250, 2000, 16000]


def geometry(name, arm, r):
    return {'representation': name, 'arm': arm, 'training_rows': 65536,
            'mean_direction_norm': r['spectrum']['mean_direction_norm'],
            'participation_rank': r['spectrum']['participation_rank'],
            'participation_rank_over_embedding_dimension': r['spectrum']['participation_rank']/read(H/'training-panels-v1'/name/'complete.json')['dim'],
            'top10_variance_share': r['spectrum']['variance_top1_top10_top50'][1],
            'hub_top1pct_edge_share': r['hubness_k15']['top1pct_edge_share'],
            'zero_indegree_fraction': r['hubness_k15']['zero_indegree_fraction'],
            'mutual_edge_fraction': r['k15_mutual_edge_fraction'],
            'radius15_p90_over_p10': r['density_radius15_p90_over_p10'],
            'random_over_neighbor15_distance': r['contrast_median_random_over_k15'],
            'raw_TWONN_estimate': r['twonn_untrimmed_MLE'],
            'original_source15_mass_retained': r.get('mean_original_truth_shared_mass', 1.)}


def export(path, rows):
    assert rows
    with path.open('w') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def run():
    tick = time.monotonic()
    out = Path(os.environ['TRANSFER_OUT'])
    intent = read(H/'metric-report-intent-v1.json')
    write(out/'intent.json', intent)
    root = H/'metric-evaluation-v1'
    terminal = read(root/'terminal.json')
    assert terminal['status'] == 'complete' and terminal['returncode'] == 0
    assert terminal['summary_sha256'] == sha(root/'summary.json')
    summary = read(root/'summary.json')
    assert len(summary['cases']) == 16
    source_intent = read(H/'metric-map-intent-v1.json')
    panels, arms = source_intent['panels'], source_intent['arms']
    bindings = {str(root/'terminal.json'): sha(root/'terminal.json')}
    records, rows, task_rows, geometries, costs = {}, [], [], [], []
    groups = collections.defaultdict(list)
    for name in panels:
        path = H/'profiles-v1'/name/'complete.json'
        original = read(path)
        bindings[str(path)] = sha(path)
        geometries.append(geometry(name, 'original', original))
        for arm in arms:
            path = H/'metric-source-v1'/name/arm/'complete.json'
            source = read(path)
            bindings[str(path)] = sha(path)
            assert source['training_rows'] == 65536 and source['reference_rows'] == 262144 and source['query_rows'] == 2048
            transform = path.parent.parent/'transform.json'
            assert source['transform_receipt_sha256'] == sha(transform)
            assert read(transform)['training_only'] and read(transform)['fit_rows'] == 65536
            assert source['original_truth_receipt_sha256'] == sha(H/'source-search-v1'/name/'complete.json')
            assert source['role_receipt_sha256'] == sha(H/'evaluation-panels-v1'/name/'complete.json')
            overlap = bound(path.parent, 'original-truth-overlap.f64.npy', source)
            assert abs(overlap.mean()-source['mean_original_truth_shared_mass']) < 2e-13
            geometries.append(geometry(name, arm, source))
    for case in summary['cases']:
        guard()
        name, d = case['name'], case['dimension']
        key = f'{name}-{d}d'
        part = root/key
        r = read(part/'complete.json')
        assert case['receipt_sha256'] == sha(part/'complete.json')
        bindings[str(part/'complete.json')] = sha(part/'complete.json')
        base = H/'static-evaluation-v2'/key
        assert r['original_map_receipt_sha256'] == sha(base/'complete.json')
        baseline = bound(base, 'whole250-recall.f64.npy')
        assert r['source_roles_sha256'] == sha(H/'evaluation-panels-v1'/name/'complete.json')
        families = bound(H/'evaluation-panels-v1'/name, 'query-family.npy')
        assert len(np.unique(families)) == len(families) == 2048
        boot = r['bootstrap']
        assert boot['draws'] == 20000 and boot['seed'] == 202610181620 and boot['family_size'] == 8
        assert boot['independent_scalar_max_error'] < 2e-13
        replicas = np.load(part/'original-truth-paired-bootstrap.f64.npy')
        assert replicas.shape == (20000, 8) and np.isfinite(replicas).all()
        ci = intervals(replicas, 8)
        bindings[str(part/'original-truth-paired-bootstrap.f64.npy')] = sha(part/'original-truth-paired-bootstrap.f64.npy')
        deltas = []
        for arm in arms:
            a = r['arms'][arm]
            dest, source, fit = part/arm, H/'metric-source-v1'/name/arm, H/'metric-maps-v1'/key/arm
            ar = read(dest/'complete.json')
            for field, value in a.items():
                assert ar[field] == value
            assert a['source_receipt_sha256'] == sha(source/'complete.json')
            assert a['fit_receipt_sha256'] == sha(fit/'complete.json')
            fr = read(fit/'complete.json')
            assert fr['source_receipt_sha256'] == sha(source/'complete.json')
            assert fr['row_epochs'] == 65536*250 and fr['heldout_used'] is False
            for filename, digest in a['files'].items():
                assert sha(dest/filename) == digest
            assert a['actual_eight_query_serial_parallel_batch_exact'] and a['public_single_query_exact']
            walk_witnesses(a['checks'])
            for label in ['new_map_original_truth', 'new_map_transformed_truth', 'original_map_transformed_truth']:
                values = bound(dest, f'{label}-recall.f64.npy', ar)
                assert values.shape == (2048, 4) and np.isfinite(values).all()
                np.testing.assert_allclose(values.mean(0), a['means'][label], rtol=0, atol=2e-13)
                for j, b in enumerate(BUDGETS):
                    task_rows.append({'representation': name, 'dimension': d, 'arm': arm, 'map_and_truth': label,
                                      'map_budget': b, 'recall': float(values[:, j].mean()),
                                      'original_map_original_truth_recall': float(baseline[:, j].mean()),
                                      'diagnostic_only_if_transformed_truth': label != 'new_map_original_truth'})
                if label == 'new_map_original_truth':
                    deltas.append(values-baseline)
            costs.append({'representation': name, 'dimension': d, 'arm': arm,
                          'fit_seconds': fr['seconds'], 'projection_seconds': a['projection_seconds'],
                          'source_stage_seconds_shared_between_2D_3D': read(source/'complete.json')['seconds'],
                          'row_epochs': fr['row_epochs'], 'scope': 'Measured under shared-host contention; not isolated deployment benchmark.'})
        delta = np.concatenate(deltas, axis=1)
        assert delta.shape == (2048, 8)
        cs = r['original_truth_primary_contrasts']
        assert len(cs) == 8
        for j, c in enumerate(cs):
            assert c['arm'] == arms[j//4] and c['budget'] == BUDGETS[j%4]
            assert abs(c['delta']-delta[:, j].mean()) < 2e-13
            np.testing.assert_array_equal(c['conditional_family_adjusted95_interval'], ci[j])
            lo, hi = ci[j]
            sign = 'positive' if lo > 2e-13 else 'negative' if hi < -2e-13 else 'crosses_zero'
            row = {'representation': name, 'dimension': d, 'arm': c['arm'], 'budget': c['budget'],
                   'delta_pp': 100*c['delta'], 'CI_low_pp': 100*lo, 'CI_high_pp': 100*hi,
                   'family_size': 8, 'interval_sign': sign}
            rows.append(row)
            groups[(c['arm'], c['budget'])].append(row)
        records[key] = r
    assert len(records) == 16 and len(rows) == 128 and len(geometries) == 24
    for filename, values in [('original-truth-contrasts.csv', rows), ('task-cross-scores.csv', task_rows),
                             ('training-geometry.csv', geometries), ('measured-costs.csv', costs)]:
        export(out/filename, values)
    plt.rcParams.update({'font.size': 9, 'axes.spines.top': False, 'axes.spines.right': False})
    fig, axes = plt.subplots(2, 4, figsize=(18, 10), sharey=True)
    for i, arm in enumerate(arms):
        for j, b in enumerate(BUDGETS):
            ax = axes[i, j]
            for d, offset, color, marker in [(2, -.13, '#2271b2', 'o'), (3, .13, '#d55e00', 's')]:
                values = [next(c for c in records[f'{n}-{d}d']['original_truth_primary_contrasts'] if c['arm'] == arm and c['budget'] == b) for n in panels]
                means = np.array([c['delta'] for c in values])*100
                bounds = np.array([c['conditional_family_adjusted95_interval'] for c in values])*100
                ax.errorbar(means, np.arange(8)+offset, xerr=np.array([means-bounds[:, 0], bounds[:, 1]-means]),
                            fmt=marker, color=color, capsize=3, markersize=4, label=f'{d}D')
            ax.axvline(0, color='#888888', lw=1)
            ax.set_title(f'{"Center + renormalize" if i == 0 else "Partial whiten + renormalize"}\nB{b:,}')
            ax.set_yticks(np.arange(8), LABELS)
            ax.grid(axis='x', alpha=.2)
            ax.set_xlabel('Original-source recall change (pp)')
    axes[0, 0].invert_yaxis()
    axes[0, 3].legend(frameon=False)
    fig.suptitle('Changing embedding geometry: fidelity to original cosine neighbors', fontsize=15)
    fig.text(.01, .012, '65,536 training points; 262,144 references; 2,048 unique query families. Same 100 + 150 epoch fit schedule.\n'
             '20,000 paired resamples; eight-contrast family separately per representation/dimension. Fixed maps and development roles.\n'
             'Eight representations span five corpus families. Zero-crossing intervals do not establish equivalence.', fontsize=8)
    fig.tight_layout(rect=(0, .075, 1, .95))
    fig.savefig(out/'original-truth-contrasts.png', dpi=160)
    fig.savefig(out/'original-truth-contrasts.svg')
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(10, 6))
    for arm, offset, color, label in zip(arms, [-.18, .18], ['#2271b2', '#d55e00'], ['Center + renormalize', 'Partial whiten + renormalize']):
        values = [next(g['original_source15_mass_retained'] for g in geometries if g['representation'] == n and g['arm'] == arm) for n in panels]
        ax.barh(np.arange(8)+offset, np.array(values)*100, height=.32, color=color, label=label)
    ax.set_yticks(np.arange(8), LABELS)
    ax.invert_yaxis()
    ax.set_xlim(0, 100)
    ax.set_xlabel('Original source15 neighbor mass retained (%)')
    ax.set_title('Metric interventions also change the neighbor task')
    ax.legend(frameon=False, loc='upper center', bbox_to_anchor=(.5, -.12), ncol=2)
    fig.text(.01, .012, 'Same query/reference identities; complete cutoff-tie mass. Geometry transformations fit on training points only.\n'
             'This is source-neighbor agreement, not map quality or semantic relevance.', fontsize=8)
    fig.tight_layout(rect=(0, .12, 1, 1))
    fig.savefig(out/'source-task-retention.png', dpi=160)
    fig.savefig(out/'source-task-retention.svg')
    plt.close(fig)
    summary_groups = []
    for (arm, budget), values in groups.items():
        summary_groups.append({'arm': arm, 'budget': budget, 'cases': len(values),
            'interval_sign_counts': dict(collections.Counter(v['interval_sign'] for v in values)),
            'delta_pp_range': [min(v['delta_pp'] for v in values), max(v['delta_pp'] for v in values)], 'case_results': values})
    write(out/'summary.json', {'status': 'complete', 'utc': now(), 'seconds': time.monotonic()-tick,
          'case_count': len(records), 'contrast_count': len(rows), 'groups': summary_groups,
          'geometry': geometries, 'bindings': bindings,
          'files': {p.name: sha(p) for p in out.iterdir() if p.suffix in ['.csv', '.png', '.svg']},
          'scope': intent['interpretation'], 'no_new_inference': True,
          'cohort_results_retained_in_bound_original_receipts': True})


if __name__ == '__main__':
    with threadpool_limits(limits=2):
        run()
