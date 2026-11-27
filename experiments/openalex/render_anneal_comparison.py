"""Render the completed schedule comparison and separate continuity supplement."""
from datetime import datetime, timezone
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from common import ROOT, sha256, write_json


def main():
    campaign = ROOT / 'research/fidelity-20261017'
    recall_path = campaign / 'anneal/comparison.json'
    continuity_path = campaign / 'anneal-continuity-v1/summary.json'
    recall = json.loads(recall_path.read_text())
    continuity = json.loads(continuity_path.read_text())
    if recall['status'] != 'complete' or continuity['status'] != 'complete':
        raise ValueError('Both comparisons must be complete before rendering')
    if len(recall['contrasts']) != 4 or len(continuity['contrasts']) != 4:
        raise ValueError('Incomplete checkpoint family')
    points = {}
    for record in recall['contrasts']:
        key = (record['dimension'], record['total_updates'])
        points[key] = {'means': [record['delta'][i] for i in [0, 4, 7]],
                       'intervals': record['B15_B250_B2000_family95_ci']}
    for record in continuity['contrasts']:
        row = points[record['dimension'], record['total_updates']]
        row['means'].append(record['mean_difference'])
        row['intervals'].append(record['family95_interval'])
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 8), layout='constrained')
    titles = ['Recovery within 15 map points', 'Recovery within 250 map points',
              'Recovery within 2,000 map points', 'Continuity (supplementary)']
    for metric, ax in enumerate(axes.flat):
        ax.axhline(0, color='#777777', linewidth=1, linestyle='--')
        for dimension, color in [(2, '#007b7f'), (3, '#9a5613')]:
            rows = [points[dimension, updates] for updates in [150000, 200000]]
            means = np.array([row['means'][metric] for row in rows]) * 100
            intervals = np.array([row['intervals'][metric] for row in rows]) * 100
            ax.errorbar([150000, 200000], means, yerr=np.stack([means-intervals[:, 0], intervals[:, 1]-means]),
                        color=color, marker='o' if dimension==2 else 's', capsize=4, linewidth=1.6,
                        label=f'{dimension}D')
        if metric == 0:
            ax.axhline(1, color='#999999', linewidth=1, linestyle=':')
            ax.text(140800, 1.015, 'Registered practical gain', color='#666666', fontsize=8)
        ax.set_title(titles[metric])
        ax.set_xlim(140000, 210000)
        ax.set_xticks([150000, 200000], ['150K', '200K'])
        ax.set_xlabel('Total successful updates')
        ax.grid(axis='y', alpha=.2)
        ax.spines[['top', 'right']].set_visible(False)
    axes[0, 0].legend(frameon=False)
    fig.suptitle('OpenAlex 2M: cosine learning rate minus constant learning rate', fontsize=15)
    fig.supylabel('Difference (percentage points)')
    fig.supxlabel('5K development queries · 250K references · conditional paired intervals\n'
                  'Family 12 for recall; family 4 for continuity · final test sealed', fontsize=10)
    for extension in ['png', 'svg']:
        path = campaign / f'anneal/schedule-comparison.{extension}'
        if path.exists():
            raise FileExistsError('Completed figure already exists')
        fig.savefig(path, dpi=170)
    plt.close(fig)
    write_json(campaign / 'anneal/schedule-figure.json', {'status': 'complete',
        'created_utc': datetime.now(timezone.utc).isoformat(), 'recall_comparison_sha256': sha256(recall_path),
        'continuity_summary_sha256': sha256(continuity_path), 'code_sha256': sha256(Path(__file__)),
        'figures': {ext:sha256(campaign / f'anneal/schedule-comparison.{ext}') for ext in ['png','svg']},
        'final_test_queries_used': False})


if __name__ == '__main__':
    main()
