"""Plot audited reference-density results without changing scientific outputs."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np

from common import ROOT, sha256, write_json


def run(audit_path, output):
    audit = json.loads(audit_path.read_text())
    if audit['status'] != 'passed' or audit['final_test_queries_used']:
        raise ValueError('Unqualified input audit')
    output.mkdir(exist_ok=False)
    selection = [
        ('provider', 'Supplied atlas (2D)', '#353535', '-'),
        ('2m-constant-2d-300000', 'Native 2D · 300K updates', '#d55e00', '-'),
        ('2m-constant-3d-300000', 'Native 3D · 300K updates', '#0072b2', '-'),
        ('tsne-p30-2d-s0-i750-mode', 't-SNE 2D · p30', '#cc79a7', '-'),
        ('tsne-p100-2d-s0-i750-mode', 't-SNE 2D · p100', '#cc79a7', '--'),
        ('tsne-p30-3d-s0-i750-mode', 't-SNE 3D · p30', '#009e73', '-'),
        ('tsne-p100-3d-s0-i750-mode', 't-SNE 3D · p100', '#009e73', '--'),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(12, 6.4), sharey=True)
    fig.subplots_adjust(left=.075, right=.98, top=.83, bottom=.31, wspace=.12)
    score_bindings = {}
    table = {}
    for key, label, color, style in selection:
        record = audit['endpoints'][key]
        path = Path(record['score_path'])
        if sha256(path) != record['score_sha256']:
            raise ValueError('Score changed after audit')
        score = json.loads(path.read_text())
        original = score['original_250k_prefix']
        for axis, budgets, recall in [
            (axes[0], original['budgets'], original['recall']),
            (axes[1], score['budgets'], score['recall']),
        ]:
            axis.plot(budgets, recall, label=label, color=color, linestyle=style,
                      marker='o', markersize=4, linewidth=1.7)
        score_bindings[key] = record['score_sha256']
        table[key] = {'old_budgets': original['budgets'], 'old_recall': original['recall'],
                      'dense_budgets': score['budgets'], 'dense_recall': score['recall']}
    for axis, title, ticks in zip(axes, ['250,000 references', '2,000,000 references'],
                                 [[15, 250, 2000], [15, 250, 2000, 16000]]):
        axis.set_xscale('log')
        axis.set_xticks(ticks, [f'{v:,}' for v in ticks])
        axis.set_ylim(0, .82)
        axis.yaxis.set_major_formatter(PercentFormatter(1))
        axis.grid(axis='y', color='#dddddd', linewidth=.6)
        axis.set_axisbelow(True)
        axis.set_title(title, fontsize=12)
        axis.set_xlabel('Number of map candidates searched', labelpad=10)
        axis.spines[['top', 'right']].set_visible(False)
    axes[0].set_ylabel('Mean recovery of the 15 true source neighbors')
    fig.suptitle('OpenAlex reference-density stress test', x=.075, y=.965, ha='left', fontsize=17)
    fig.text(.075, .91, 'Same 5,000 development queries and query placements; source truth recomputed for each panel.', fontsize=10)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='lower left', bbox_to_anchor=(.065, .105), ncol=3,
               frameon=False, fontsize=9, columnspacing=1.5)
    fig.text(.075, .071, 't-SNE: 291,556 training-only anchors, seed 0, 750 iterations, mode placement without jitter. All 12 snapshots are audited.', fontsize=8.5)
    fig.text(.075, .039, 'Equal reference fractions: 250 / 250K = 2,000 / 2M; 2,000 / 250K = 16,000 / 2M. Descriptive; not a new test set.', fontsize=8.5)
    files = {}
    for extension in ['png', 'svg']:
        path = output / f'reference-density.{extension}'
        fig.savefig(path, dpi=170, facecolor='white')
        files[path.name] = sha256(path)
    plt.close(fig)
    write_json(output / 'figure.json', {
        'status': 'complete', 'created_utc': datetime.now(timezone.utc).isoformat(),
        'audit': str(audit_path), 'audit_sha256': sha256(audit_path),
        'renderer_sha256': sha256(Path(__file__)), 'score_sha256': score_bindings,
        'selection': 'Show the earliest common saved t-SNE iteration for both perplexities and dimensions; no best-checkpoint selection',
        'values': table, 'files': files, 'final_test_queries_used': False,
    })


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--audit', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    run(args.audit, args.output)
