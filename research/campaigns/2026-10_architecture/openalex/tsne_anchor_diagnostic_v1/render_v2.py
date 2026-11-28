"""Clarify that only the unseen-query curves use affine or mode placement."""
import sys
from pathlib import Path
sys.path.insert(0, '/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/tsne-anchor-diagnostic-code-v1')
from diagnostic_common import *
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def run():
    outputs = [STUDY / f'anchor-unseen-recovery-v2.{ext}' for ext in ['png', 'svg']]
    assert not any(p.exists() for p in outputs)
    records = read(STUDY / 'summary.json')['records']
    assert read(STUDY / 'result-audit.json')['summary_sha256'] == sha(STUDY / 'summary.json')
    colors = {'native': '#666666', 'refined': '#137a8b', 'pca-tsne': '#c56b24'}
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), sharex=True, sharey=True)
    for dimension in [2, 3]:
        for column, group in enumerate(['training', 'unseen']):
            ax = axes[dimension - 2, column]
            steps = 50 if dimension == 2 else 200
            labels = {'native': 'Native 300K',
                      'refined': f'Short t-SNE ({steps})' + (' + affine' if column else ' · actual anchors'),
                      'pca-tsne': 'PCA t-SNE 2250' + (' + mode' if column else ' · actual anchors')}
            for kind in ['native', 'refined', 'pca-tsne']:
                row = records[f'{kind}-{dimension}d']
                ax.plot(BUDGETS, np.asarray(row[f'{group}_recall']) * 100,
                        'o-', color=colors[kind], label=labels[kind], markersize=4)
            ax.set(xscale='log', ylim=(0, 100), title=f'{dimension}D · {group} queries (512)',
                   xlabel='Map neighbors inspected', ylabel='Source top-15 recovered (%)')
            ax.set_xticks([15, 250, 2000, 16000], ['15', '250', '2,000', '16,000'])
            ax.grid(alpha=.2)
            ax.legend(fontsize=8, loc='upper left')
    fig.suptitle('Fixed layouts on the same 1,999,488 training references')
    fig.text(.5, .018, 'Training queries participated in fitting. Different query groups; descriptive comparison, not a causal transfer-loss estimate.',
             ha='center', fontsize=9)
    fig.tight_layout(rect=(0, .045, 1, .96))
    for path in outputs:
        fig.savefig(path, dpi=160)
    plt.close(fig)
    write(STUDY / 'figure-v2-receipt.json', {'status': 'complete', 'created_utc': now(),
          'summary_sha256': sha(STUDY / 'summary.json'), 'audit_sha256': sha(STUDY / 'result-audit.json'),
          'renderer_sha256': sha(Path(__file__)), 'figures_sha256': {p.name: sha(p) for p in outputs},
          'change': 'Clarify actual-anchor versus unseen-placement legend labels; all data unchanged.'})


if __name__ == '__main__':
    run()
