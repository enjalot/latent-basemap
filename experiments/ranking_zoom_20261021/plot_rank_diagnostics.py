"""Describe common 2M development ranks, density and training-support proxies."""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import spearmanr

from .bootstrap import OLD, ROOT, sha, write
from .compare_ranking import bound_array
from .evidence import old_arrays


DATASETS = [('jina-fineweb-en', 'FineWeb'), ('jina-multilingual', 'Jina multilingual'),
            ('minilm-mix', 'MiniLM mix'), ('minilm-wikipedia-en', 'MiniLM Wikipedia'),
            ('monet-clip', 'CLIP'), ('monet-dino-full', 'DINO full'),
            ('monet-dino-pca768', 'DINO PCA'), ('openalex-denseon', 'OpenAlex, corrected')]
METHODS = [('N2', 'Neural', '#245b91'), ('U2-d', 'UMAP default', '#248269'),
           ('U2-n60', 'UMAP rate 60', '#bc641d')]
NAMES = ('recall', 'budget_labels', 'actual_budget', 'coverage', 'eligible_reference_count',
         'rank_strictly_closer', 'rank_tie_count', 'truth_offsets', 'truth_weights')


def bind(path):
    return dict(path=str(path), sha256=sha(path))


def read_bound(record):
    assert sha(record['path']) == record['sha256']
    return json.loads(Path(record['path']).read_text())


def cutoff(summary):
    path = Path(summary['truth_dir']) / 'source-cutoff.f32.npy'
    record = dict(path=str(path), sha256=summary['identity']['truth_artifact_sha256'][str(path)])
    values = bound_array(record)
    assert values.shape == (4096,) and np.isfinite(values).all()
    return values, record


def quintiles(radius):
    labels = np.empty(len(radius), dtype=np.int8)
    for i, positions in enumerate(np.array_split(np.argsort(radius, kind='stable'), 5)):
        labels[positions] = i
    return labels


def make_plots(folder, rows):
    table = {(r['dataset'], r['method']): r for r in rows}
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 9,
                        'svg.fonttype': 'none', 'axes.spines.top': False,
                        'axes.spines.right': False})
    outputs = []
    for kind in ('ranks', 'density', 'support'):
        fig, axes = plt.subplots(2, 4, figsize=(12, 7.3), sharex=True, sharey=True)
        for ax, (dataset, label) in zip(axes.flat, DATASETS):
            neural = table[dataset, 'N2']
            ax.set_title(label, loc='left', fontweight='bold')
            if kind == 'ranks':
                for method, title, color in METHODS:
                    row = table[dataset, method]
                    ax.plot(row['curve_budgets'], 100*np.asarray(row['curve_mean_recall']),
                            color=color, label=title, linewidth=1.8)
            elif kind == 'density':
                colors = plt.get_cmap('viridis')(np.linspace(.1, .85, 5))
                for i, (cohort, color) in enumerate(zip(neural['reference_radius_quintiles'], colors)):
                    title = f'Q{i+1}' + (' (smaller radius)' if i == 0 else ' (larger radius)' if i == 4 else '')
                    ax.plot(neural['curve_budgets'], 100*np.asarray(cohort['curve_mean_recall']),
                            color=color, label=title, linewidth=1.5)
            else:
                for field, title, color, marker in (
                    ('reference_radius_quintiles', 'Radius in 1M unseen references', '#245b91', 'o'),
                    ('training_support_radius_quintiles', 'Radius in 2M training support', '#a04e79', 's')):
                    values = [100*q['mean_recall']['B250'] for q in neural[field]]
                    ax.plot(range(1, 6), values, color=color, marker=marker, label=title, linewidth=1.6)
                ax.set_xticks(range(1, 6))
                ax.set_xlim(.8, 5.2)
            if kind != 'support':
                ax.set_xscale('log')
                ax.set_xlim(10, 1000000)
                ax.set_xticks([15, 250, 2000, 1000000], ['15', '250', '2k', '1M'])
                for value in (15, 250, 2000):
                    ax.axvline(value, color='#d1d5db', linestyle=':', linewidth=.7, zorder=0)
            ax.set_ylim(0, 102)
            ax.set_yticks([0, 25, 50, 75, 100])
            ax.grid(axis='y', color='#e5e7eb', linewidth=.7)
        titles = dict(ranks='Where true source neighbors rank in the map',
                      density='Neural-map recovery by local source density',
                      support='Neural B250 recovery by source-radius quintile')
        subtitles = dict(ranks='Common 2M models · 4,096 development queries · fixed 1M unseen references',
                         density='Same common 2M neural models and fixed 1M reference population · five equal-size query groups',
                         support='Separate partitions of the same queries using the 15th-neighbor distance in each source population')
        footers = dict(ranks='Exact saved rank intervals with expected credit at map-distance ties; descriptive means, no intervals or new test result.',
                       density='Quintiles use the source k15 radius in the unseen reference set. Larger radii mean sparser neighborhoods; no causal claim.',
                       support='Training k15 radius is a support-distance proxy, not nearest-neighbor distance. Association does not identify the cause of errors.')
        fig.suptitle(titles[kind], x=.06, ha='left', fontsize=16, fontweight='bold', y=.98)
        fig.text(.06, .93, subtitles[kind], fontsize=10)
        fig.supylabel('True source neighbors recovered (%)', x=.012, fontsize=10)
        fig.supxlabel('Source-radius quintile, smaller → larger' if kind == 'support' else 'Map retrieval budget B (log scale)',
                      y=.12, fontsize=10)
        handles, labels = axes.flat[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc='lower center', bbox_to_anchor=(.52, .052),
                   ncol=5 if kind == 'density' else 3, frameon=False, fontsize=9)
        fig.text(.06, .015, footers[kind], fontsize=8.5, color='#4b5563')
        fig.subplots_adjust(left=.065, right=.985, top=.855, bottom=.205, hspace=.42, wspace=.16)
        path = folder / f'common-2m-{kind}.svg'
        fig.savefig(path, bbox_inches='tight', metadata={'Date': None})
        plt.close(fig)
        outputs.append(bind(path))
    return outputs


def main():
    snapshot_path = ROOT / 'reports/common-2m-development-baseline-v1.json'
    snapshot = json.loads(snapshot_path.read_text())
    assert snapshot['status'] == 'passed' and snapshot['conditions'] == 8 and snapshot['cells'] == 24
    inventory_path = OLD / 'reports/accepted-results/2m-2d-final-v1/export-v8/evidence-inventory.json'
    inventory = json.loads(inventory_path.read_text())
    old_index = {p['summary']['path']: p for p in inventory['panels']
                 if p['panel_kind'] == 'public' and p['training_rows'] == 2000000
                 and p['method'] in ('N2', 'U2-d', 'U2-n60')}
    corrected_review_path = ROOT / 'reports/score-reviews/oa-2000000-N2-common-v3/review.json'
    corrected_review = json.loads(corrected_review_path.read_text())
    assert corrected_review['status'] == 'passed' and not corrected_review['failures']
    corrected_index = {p['summary']['path']: p for p in corrected_review['panels']}
    selected = [p for p in snapshot['panels'] if p['query_role'] == 'dev_queries'
                and p['reference_panel'] == 'ref_heldout_1000000']
    assert len(selected) == 24
    rows = []
    for panel in selected:
        summary = read_bound(panel['summary'])
        ci = summary['comparison_identity']
        assert ci['query_role'] == 'dev_queries' and ci['reference_count'] == 1000000
        assert ci['training_rows'] == 2000000 and ci['map_dimensions'] == 2
        sp = Path(panel['summary']['path'])
        if panel['dataset'] == 'openalex-denseon' and panel['method'] == 'N2':
            witness = corrected_index[str(sp)]
            assert witness['summary'] == panel['summary']
            arrays = {name: bound_array(witness['score_array_files'][name]) for name in NAMES}
        else:
            arrays = old_arrays(old_index[str(sp)], sp, names=NAMES)
        labels, recall = arrays['budget_labels'].tolist(), arrays['recall']
        ranks, ties, offsets, weights = [arrays[name] for name in
                                        ('rank_strictly_closer', 'rank_tie_count', 'truth_offsets', 'truth_weights')]
        assert recall.shape == (4096, len(labels)) and np.all(arrays['coverage'] == 1)
        assert np.all(arrays['eligible_reference_count'] == 1000000)
        assert offsets.shape == (4097,) and offsets[0] == 0 and offsets[-1] == len(weights)
        assert np.all(np.diff(offsets) > 0) and np.all(ties >= 1) and np.all(ranks >= 0)
        np.testing.assert_allclose(np.add.reduceat(weights, offsets[:-1]), 15, rtol=0, atol=1e-10)
        actual = arrays['actual_budget']
        assert np.all(actual == actual[0])
        budgets = np.unique(np.concatenate((np.geomspace(1, 1000000, 81).round().astype(int), actual[0].astype(int))))
        curve = np.empty((4096, len(budgets)), dtype=np.float64)
        for j, budget in enumerate(budgets):
            credit = np.clip((budget-ranks)/ties, 0, 1)
            curve[:, j] = np.add.reduceat(weights*credit, offsets[:-1])/15
        assert np.all(np.diff(curve, axis=1) >= -1e-12)
        np.testing.assert_allclose(curve[:, -1], 1, rtol=0, atol=1e-10)
        max_error = 0.
        for j, label in enumerate(labels):
            k = int(np.flatnonzero(budgets == actual[0, j])[0])
            error = float(np.max(np.abs(curve[:, k]-recall[:, j])))
            assert error < 1e-12
            max_error = max(max_error, error)
            assert abs(float(recall[:, j].mean())-panel['metrics'][label]['mean']) < 1e-12
        radius, radius_record = cutoff(summary)
        train = [p for p in snapshot['panels'] if p['dataset'] == panel['dataset']
                 and p['method'] == panel['method'] and p['query_role'] == 'dev_queries'
                 and 'train' in p['reference_panel'] and 'union' not in p['reference_panel']]
        assert len(train) == 1
        train_summary = read_bound(train[0]['summary'])
        assert train_summary['comparison_identity']['query_ids_sha256'] == ci['query_ids_sha256']
        assert train_summary['comparison_identity']['reference_count'] == 2000000
        support, support_record = cutoff(train_summary)
        cohort_rows = {}
        for name, values in [('reference_radius', radius), ('training_support_radius', support)]:
            strata = quintiles(values)
            cohort_rows[f'{name}_quintiles'] = [dict(quintile=i+1, queries=int((strata == i).sum()),
                radius_min=float(values[strata == i].min()), radius_max=float(values[strata == i].max()),
                mean_recall={b: float(recall[strata == i, j].mean()) for j, b in enumerate(labels)},
                curve_mean_recall=curve[strata == i].mean(axis=0).tolist()) for i in range(5)]
            cohort_rows[f'{name}_recall_spearman'] = {
                b: float(spearmanr(values, recall[:, j]).statistic) for j, b in enumerate(labels)}
        tie_mass = np.add.reduceat(weights*(ties > 1), offsets[:-1])/15
        tied = tie_mass > 0
        tie_cohorts = []
        for name, mask in [('truth_has_map_distance_ties', tied), ('truth_has_no_map_distance_ties', ~tied)]:
            n = int(mask.sum())
            tie_cohorts.append(dict(name=name, queries=n, status='descriptive' if n >= 30 else 'unsupported',
                mean_recall={b: float(recall[mask, j].mean()) for j, b in enumerate(labels)} if n >= 30 else None))
        rows.append(dict(dataset=panel['dataset'], method=panel['method'], summary=panel['summary'],
            source_array_files={name: bind(sp.parent/summary['arrays'][name]) for name in NAMES},
            query_ids_sha256=ci['query_ids_sha256'], reference_ids_set_sha256=ci['reference_ids_set_sha256'],
            truth_identity_sha256=ci['truth_identity_sha256'], queries=4096, reference_count=1000000,
            source_radius=radius_record, training_source_radius=support_record, training_summary=train[0]['summary'],
            curve_budgets=budgets.tolist(), curve_mean_recall=curve.mean(axis=0).tolist(),
            all_saved_budget_per_query_replay_max_error=max_error, **cohort_rows,
            truth_mass_in_map_distance_ties=float(tie_mass.mean()), map_distance_tie_cohorts=tie_cohorts))
    assert {(r['dataset'], r['method']) for r in rows} == {(d, m) for d, _ in DATASETS for m, *_ in METHODS}
    for dataset, _ in DATASETS:
        same = [r for r in rows if r['dataset'] == dataset]
        for field in ('query_ids_sha256', 'reference_ids_set_sha256', 'truth_identity_sha256'):
            assert len({r[field] for r in same}) == 1
        for field in ('source_radius', 'training_source_radius'):
            assert len({r[field]['sha256'] for r in same}) == 1
    folder = ROOT / 'reports/common-2m-rank-diagnostics-v1'
    folder.mkdir(exist_ok=False)
    figures = make_plots(folder, rows)
    write(folder/'data.json', dict(schema='common-2m-rank-density-support-diagnosis-v1', status='passed',
        created_utc=datetime.now(timezone.utc).isoformat(), source_code=bind(Path(__file__)),
        baseline=bind(snapshot_path), accepted_inventory=bind(inventory_path), corrected_review=bind(corrected_review_path),
        figures=figures, panels=rows, conditions=8, cells=24,
        scope='Posthoc descriptive visualization of the frozen common 2M development baseline; no candidate selection or new fit.',
        rank_curve='Expected source-k15 recovery from exact saved map-rank intervals, with fractional map-tie credit and source-truth weights. Replays every query at all six saved budgets.',
        radius_definition='Cosine distance to the 15th source neighbor; increasing radius is a sparser neighborhood. Training support uses the 2M training population; local density uses the fixed unseen 1M reference population.',
        quintiles='Five equal-size query groups, stable query-order tie break; 820/819/819/819/819 queries.',
        tie_cohort_limit='Map-distance ties are not identical-coordinate collapse or semantic identity. Source-distinct coordinate-collapse counts remain in the baseline diagnostic reports.',
        uncertainty='Descriptive point estimates only; no causal, seed-robustness or fresh-test inference.',
        source_vectors_read=False, sealed_test_opened=False, new_gpu_training=False))
    print(json.dumps(dict(status='passed', cells=24, figures=[v['path'] for v in figures], output=str(folder/'data.json'))))


if __name__ == '__main__':
    main()
