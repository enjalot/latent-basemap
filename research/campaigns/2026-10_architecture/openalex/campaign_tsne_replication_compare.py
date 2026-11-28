"""Report fixed-dose t-SNE seed sensitivity and paired perplexity contrasts."""
from datetime import datetime, timezone
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
from common import ROOT, sha256, write_json
from local_placement_probe import BUDGETS

CAMPAIGN = ROOT / 'research/fidelity-20261017'


def run():
    plan = json.loads((CAMPAIGN / 'tsne-replication-contract.json').read_text())
    out = CAMPAIGN / 'tsne-replication'
    out.mkdir(exist_ok=True)
    arrays, results, receipts = {}, {}, {}
    for dim in [2, 3]:
        for perplexity in [30, 100]:
            name = f'p{perplexity}-{dim}d'
            values, scores = [], []
            for seed in [0, 1, 2]:
                directory = CAMPAIGN / f'tsne/{name}-s{seed}/i00750/mode30_tau005_nojitter'
                score = json.loads((directory / 'score.json').read_text())
                if score['status'] != 'complete' or score['final_test_queries_used'] or score['budgets'] != BUDGETS:
                    raise ValueError('Unqualified replication score')
                if sha256(directory / 'recall.f64.npy') != score['recall_sha256']:
                    raise ValueError('Changed replication recall')
                fit = json.loads((directory.parent / 'complete.json').read_text())
                if fit['graph_sha256'] != plan['graph_sha256'] or fit['completed_iterations'] != 750:
                    raise ValueError('Changed fixed-dose graph or checkpoint')
                values.append(np.load(directory / 'recall.f64.npy')); scores.append(score)
                receipts[f'{name}-s{seed}'] = sha256(directory / 'score.json')
            arrays[name] = np.stack(values, axis=1)
            if arrays[name].shape != (5000, 3, 8):
                raise ValueError('Changed query/seed roles')
            seed_means = arrays[name].mean(axis=0)
            results[name] = {'dimension': dim, 'perplexity': perplexity, 'seeds': [0, 1, 2],
                'recall_by_seed': seed_means.tolist(), 'mean_recall': seed_means.mean(axis=0).tolist(),
                'seed_standard_deviation': seed_means.std(axis=0, ddof=1).tolist(),
                'seed_minimum': seed_means.min(axis=0).tolist(), 'seed_maximum': seed_means.max(axis=0).tolist(),
                'cohort_macro_seed_mean': {field: np.mean([score['cohort_macro'][field] for score in scores], axis=0).tolist()
                    for field in ['field', 'decade', 'type']}}
    indices = [0, 4, 7]
    differences = np.stack([arrays[f'p100-{dim}d'][:, :, indices] - arrays[f'p30-{dim}d'][:, :, indices] for dim in [2, 3]], axis=2)
    # Resample query identities jointly across all fitted seeds, without pretending this estimates seed uncertainty.
    query_mean = differences.mean(axis=1)
    rng = np.random.default_rng(plan['bootstrap_seed'])
    boot = np.empty((10000, 2, 3))
    for start in range(0, len(boot), 100):
        draw = rng.integers(0, 5000, size=(100, 5000))
        boot[start:start + 100] = query_mean[draw].mean(axis=1)
    contrasts = []
    for di, dim in enumerate([2, 3]):
        seed_delta = differences[:, :, di].mean(axis=0)
        for bi, budget in enumerate([15, 250, 2000]):
            contrasts.append({'dimension': dim, 'budget': budget, 'p100_minus_p30_by_seed': seed_delta[:, bi].tolist(),
                'mean_difference': float(seed_delta[:, bi].mean()),
                'conditional_query_family95_ci': np.quantile(boot[:, di, bi], [.025 / 6, 1 - .025 / 6]).tolist(),
                'seed_difference_range': [float(seed_delta[:, bi].min()), float(seed_delta[:, bi].max())]})
    np.savez(out / 'query-seed-differences.npz', differences=differences)
    result = {'status': 'complete', 'created_utc': datetime.now(timezone.utc).isoformat(),
        'results': results, 'contrasts': contrasts, 'budgets': BUDGETS, 'seeds': [0, 1, 2],
        'fit_iterations': 750, 'queries': 5000, 'references': 250000,
        'uncertainty': 'Report3seed ranges separately; family6 query intervals condition on these3fits and do not estimate seed/support-sampling uncertainty',
        'scope': 'Same qualified anchors and graph; only PCA initialization seed changes within each perplexity/dimension',
        'contract_sha256': sha256(CAMPAIGN / 'tsne-replication-contract.json'),
        'score_receipt_sha256': receipts, 'code_sha256': sha256(Path(__file__)),
        'differences_sha256': sha256(out / 'query-seed-differences.npz'), 'final_test_queries_used': False}
    write_json(out / 'comparison.json', result)
    fig, axes = plt.subplots(2, 2, figsize=(11, 7), layout='constrained')
    for row, dim in enumerate([2, 3]):
        for column, budget in enumerate([15, 2000]):
            ax = axes[row, column]; index = BUDGETS.index(budget)
            for p, color in [(30, '#b06f19'), (100, '#7550ab')]:
                values = np.array(results[f'p{p}-{dim}d']['recall_by_seed'])[:, index]
                ax.plot([0, 1, 2], values, 'o-', color=color, label=f'Perplexity {p}')
            ax.set_title(f'{dim}D: within {budget:,} map points')
            ax.set_xticks([0, 1, 2]); ax.set_xlabel('PCA initialization seed')
            ax.set_ylabel('Source top-15 recovered'); ax.yaxis.set_major_formatter(PercentFormatter(1))
            ax.grid(alpha=.2); ax.spines[['top', 'right']].set_visible(False); ax.legend(frameon=False)
    fig.suptitle('OpenAlex: t-SNE initialization sensitivity at 750 iterations')
    fig.supxlabel('Same291,556 anchors · 5K reused development queries · 250K references · final test sealed', fontsize=10)
    for ext in ['png', 'svg']:
        fig.savefig(out / f'seed-sensitivity.{ext}', dpi=160)
    plt.close(fig)


if __name__ == '__main__':
    run()
