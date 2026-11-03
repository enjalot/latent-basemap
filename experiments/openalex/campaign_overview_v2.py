"""Refresh development-only tradeoff plots without changing any fit or score."""
import argparse
from datetime import datetime, timezone
import json
import time
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np
from common import ROOT, sha256, write_json

CAMPAIGN = ROOT / 'research/fidelity-20261017'


def refresh():
    dose = json.loads((CAMPAIGN / 'dose-curves.json').read_text())
    records = []
    for path in sorted((CAMPAIGN / 'tsne').glob('*/i*/mode30_tau005_nojitter/score.json')):
        result = json.loads(path.read_text())
        if result['status'] != 'complete' or result['final_test_queries_used']:
            raise ValueError('Unqualified overview score')
        binding = result['binding']
        records.append({'dimension': binding['dimension'], 'perplexity': binding['perplexity'],
            'seed': binding['seed'], 'iterations': binding['iterations'], 'recall': result['recall'],
            'budgets': result['budgets'], 'score': str(path), 'score_sha256': sha256(path)})
    original = json.loads((ROOT / 'validation/local-fidelity-closeout-20261017/complete.json').read_text())
    data = {'status': 'development_tracking', 'updated_utc': datetime.now(timezone.utc).isoformat(),
        'dose': dose, 'tsne_mode': records, 'final_test_queries_used': False,
        'scope': 'Same5K development queries and250K references; JSON retains every available t-SNE seed; plots show seed0 t-SNE and one preserved native trajectory per dimension; no selected-peak or full125M claim',
        'tsne_plot_seed': 0, 'tsne_available_seeds': sorted({row['seed'] for row in records}),
        'code_sha256': sha256(__file__)}
    write_json(CAMPAIGN / 'overview.json', data)
    for wider in [250, 2000]:
        fig, axes = plt.subplots(1, 2, figsize=(12, 6), layout='constrained')
        for dimension, ax in zip([2, 3], axes):
            b = dose['budgets'].index(wider)
            rows = dose['dimensions'][str(dimension)]
            values = np.array([row['recall'] for row in rows])
            ax.plot(values[:, 0], values[:, b], 'o-', color='#007b7f', label='2M neural: training updates', markersize=5)
            ax.annotate(f"{rows[-1]['total_updates'] // 1000}K updates", values[-1, [0, b]], xytext=(5, 5), textcoords='offset points', fontsize=8)
            old = original['results'][f'uniform-12000000-{dimension}d']['recall']
            ax.scatter(old[0], old[b], marker='x', s=55, color='#777777', label='12M neural / 90K updates')
            ax.scatter(dose['provider'][0], dose['provider'][b], marker='*', s=180, color='#333333', label='Supplied 2D atlas', zorder=5)
            for perplexity, color, marker, label in [(30, '#b06f19', 'o', 't-SNE p30'),
                    (100, '#7550ab', '^', 't-SNE p100'), ([30, 100], '#b74060', 's', 't-SNE equal p30 + p100')]:
                chosen = sorted([row for row in records if row['dimension'] == dimension and row['perplexity'] == perplexity and row['seed'] == 0], key=lambda row: row['iterations'])
                if not chosen:
                    continue
                x = [row['recall'][row['budgets'].index(15)] for row in chosen]
                y = [row['recall'][row['budgets'].index(wider)] for row in chosen]
                ax.plot(x, y, marker=marker, color=color, markersize=5, label=label + ' + mode')
                ax.annotate(str(chosen[-1]['iterations']), (x[-1], y[-1]), xytext=(5, -10), textcoords='offset points', fontsize=8)
            ax.set_title(f'{dimension}D candidates')
            ax.set_xlabel('Source top-15 recovered within 15 map points')
            ax.set_ylabel(f'Source top-15 recovered within {wider:,} map points')
            ax.set_xlim(0, .25)
            ax.set_ylim((.25, .60) if wider == 250 else (.50, .75))
            ax.xaxis.set_major_formatter(PercentFormatter(1)); ax.yaxis.set_major_formatter(PercentFormatter(1))
            ax.grid(alpha=.2); ax.spines[['top', 'right']].set_visible(False)
            ax.legend(frameon=False, fontsize=8, loc='lower left')
        fig.suptitle('OpenAlex: tight versus wider neighbor recovery')
        fig.supxlabel('5K reused development queries · 250K references · t-SNE shown: seed0 · native: one trajectory/dimension · final test sealed', fontsize=10)
        for extension in ['png', 'svg']:
            path = CAMPAIGN / f'tradeoff-{wider}.tmp.{extension}'
            fig.savefig(path, dpi=160)
            path.replace(CAMPAIGN / f'tradeoff-{wider}.{extension}')
        plt.close(fig)
    print(json.dumps({'updated_utc': data['updated_utc'], 'tsne_snapshots': len(records)}), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--watch', action='store_true')
    args = parser.parse_args()
    deadline = datetime.fromisoformat(json.loads((CAMPAIGN / 'contract.json').read_text())['deadline_utc'].replace('Z', '+00:00')).timestamp()
    while True:
        refresh()
        if not args.watch or time.time() >= deadline:
            break
        time.sleep(min(60, max(0, deadline - time.time())))
