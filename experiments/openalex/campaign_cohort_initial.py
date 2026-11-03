"""Describe which cohorts gain from the first fixed t-SNE placement controls."""
from datetime import datetime, timezone
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from common import ROOT, sha256, write_json
from score_validation import query_metadata
from local_placement_probe import BUDGETS

CAMPAIGN = ROOT / 'research/fidelity-20261017'


def run():
    out = CAMPAIGN / 'cohort-initial-v1'
    out.mkdir(exist_ok=False)
    metadata = query_metadata(ROOT)
    labels = {field: np.array([row[field] or 'unknown' for row in metadata]) for field in ['field', 'decade', 'type']}
    contracts = {}
    values = {}
    original = ROOT / 'research/local-fidelity-v1/placement'
    receipt = json.loads((original / 'complete.json').read_text())
    path = original / 'provider-direct-recall.f64.npy'
    if sha256(path) != receipt['results']['provider-direct']['recall_sha256']:
        raise ValueError('Changed external comparison')
    values['provider'] = np.load(path)
    contracts['provider'] = {'score_receipt_sha256': sha256(original / 'complete.json'),
        'recall_sha256': sha256(path), 'fit_membership': 'unknown; descriptive external comparison'}
    for dimension in [2, 3]:
        jobs = [(f'native-{dimension}d-100k', CAMPAIGN / f'dose/constant-{dimension}d/u0100000')]
        jobs += [(f'tsne-p{p}-{dimension}d-750-mode', CAMPAIGN / f'tsne/p{p}-{dimension}d-s0/i00750/mode30_tau005_nojitter') for p in [30, 100]]
        for name, folder in jobs:
            receipt = json.loads((folder / 'score.json').read_text())
            if receipt['status'] != 'complete' or receipt['final_test_queries_used'] or receipt['budgets'] != BUDGETS:
                raise ValueError('Unqualified cohort input')
            path = folder / 'recall.f64.npy'
            if sha256(path) != receipt['recall_sha256']:
                raise ValueError('Changed per-query recall')
            values[name] = np.load(path)
            contracts[name] = {'score_receipt_sha256': sha256(folder / 'score.json'),
                'recall_sha256': sha256(path), 'path': str(folder)}
            for field, label in labels.items():
                means = [values[name][label == group].mean(axis=0) for group in np.unique(label)
                         if np.count_nonzero(label == group) >= 20]
                np.testing.assert_allclose(np.mean(means, axis=0), receipt['cohort_macro'][field], atol=1e-14, rtol=0)
    for name, data in values.items():
        if data.shape != (5000, 8) or not np.isfinite(data).all():
            raise ValueError('Unexpected query metric shape')
    contract = {'status': 'registered', 'created_utc': datetime.now(timezone.utc).isoformat(),
        'purpose': 'Post-hoc development cohort diagnostic; assess concentration of gains, not choose a peak checkpoint',
        'endpoints': contracts, 'checkpoint_rule': 'earliest750 total t-SNE iterations in both dimensions/scales; fixed100K native context',
        'source_k': 15, 'references': 250000, 'queries': 5000, 'budgets': BUDGETS,
        'cohort_threshold': 20, 'cohort_intervals': 'none; group signs/counts are descriptive',
        'controlled_contrasts': 'p100 minus p30 at750;2dimensions x3budgets; fixed6contrast family',
        'metadata_sha256': sha256(ROOT / 'validation/query-metadata.json'),
        'code_sha256': sha256(Path(__file__)), 'final_test_queries_used': False}
    write_json(out / 'contract.json', contract)
    cohorts = {}
    for field, label in labels.items():
        cohorts[field] = {}
        for group in np.unique(label):
            mask = label == group
            means = {name: array[mask].mean(axis=0).tolist() for name, array in values.items()}
            cohorts[field][group] = {'queries': int(mask.sum()), 'included_in_macro': int(mask.sum()) >= 20, 'recall': means}
    comparisons = {}
    for dimension in [2, 3]:
        name = f'tsne-p100-{dimension}d-750-mode'
        comparisons[name] = {}
        for baseline in ['provider', f'native-{dimension}d-100k', f'tsne-p30-{dimension}d-750-mode']:
            by_field = {}
            for field, groups in cohorts.items():
                usable = [row for row in groups.values() if row['included_in_macro']]
                delta = np.array([np.array(row['recall'][name]) - row['recall'][baseline] for row in usable])
                by_field[field] = {'cohorts': len(usable), 'covered_queries': sum(row['queries'] for row in usable),
                    'positive_point_differences': np.sum(delta > 0, axis=0).tolist(),
                    'negative_point_differences': np.sum(delta < 0, axis=0).tolist(),
                    'macro_difference': delta.mean(axis=0).tolist(), 'smallest_group_difference': delta.min(axis=0).tolist()}
            comparisons[name][baseline] = by_field
    indices = [0, 4, 7]
    delta = np.stack([values[f'tsne-p100-{d}d-750-mode'][:, indices] - values[f'tsne-p30-{d}d-750-mode'][:, indices] for d in [2, 3]], axis=1)
    rng = np.random.default_rng(2026101708)
    boot = np.empty((10000, 2, 3))
    for start in range(0, len(boot), 100):
        draw = rng.integers(0, 5000, size=(100, 5000))
        boot[start:start + 100] = delta[draw].mean(axis=1)
    intervals = []
    for di, dimension in enumerate([2, 3]):
        for bi, budget in enumerate([15, 250, 2000]):
            intervals.append({'dimension': dimension, 'budget': budget, 'difference': float(delta[:, di, bi].mean()),
                'family95_ci': np.quantile(boot[:, di, bi], [.025 / 6, 1 - .025 / 6]).tolist()})
    np.save(out / 'perplexity-differences.f64.npy', delta)
    result = {**contract, 'status': 'complete', 'cohorts': cohorts, 'comparisons': comparisons,
        'global_recall': {name: data.mean(axis=0).tolist() for name, data in values.items()},
        'controlled_perplexity_contrasts': intervals,
        'uncertainty': '10K paired-query bootstrap; family6; conditional on fixed anchors/seed0 and reused development queries',
        'group_warning': 'Small cohorts are noisy. Positive group counts are not significance tests or training-seed uncertainty.',
        'differences_sha256': sha256(out / 'perplexity-differences.f64.npy')}
    write_json(out / 'complete.json', result)
    names = sorted([name for name, row in cohorts['field'].items() if row['included_in_macro']],
        key=lambda name: cohorts['field'][name]['queries'], reverse=True)
    fig, axes = plt.subplots(1, 2, figsize=(14, 10), sharey=True, layout='constrained')
    y = np.arange(len(names))
    for dimension, ax in zip([2, 3], axes):
        candidate = f'tsne-p100-{dimension}d-750-mode'
        for index, color, label, offset in [(0, '#007b7f', 'Within15', -.14), (7, '#7550ab', 'Within2,000', .14)]:
            difference = [100 * (cohorts['field'][name]['recall'][candidate][index] - cohorts['field'][name]['recall']['provider'][index]) for name in names]
            ax.scatter(difference, y + offset, color=color, s=24, label=label)
        ax.axvline(0, color='#777777', linewidth=1)
        ax.set_title(f'{dimension}D p100/750 mode versus supplied2D atlas')
        ax.set_xlabel('Recall difference, percentage points')
        ax.set_yticks(y, [f"{name} (n={cohorts['field'][name]['queries']})" for name in names], fontsize=8)
        ax.grid(axis='x', alpha=.2); ax.spines[['top', 'right']].set_visible(False)
        ax.legend(frameon=False, loc='lower right')
    axes[0].invert_yaxis()
    fig.suptitle('OpenAlex: where the initial broader t-SNE gains occur')
    fig.supxlabel('Descriptive field estimates · groups with ≥20 queries · seed0 only · provider fitting membership unknown', fontsize=10)
    for suffix in ['png', 'svg']:
        fig.savefig(out / f'field-differences.{suffix}', dpi=160)
    plt.close(fig)
    print(json.dumps({'controlled_perplexity_contrasts': intervals,
        'provider_field_comparisons': {name: rows['provider']['field'] for name, rows in comparisons.items()},
        'output': str(out)}), flush=True)


if __name__ == '__main__':
    run()
