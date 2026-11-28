"""Render the frozen common 2M development baseline, without new scoring."""
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from .bootstrap import ROOT, sha, write


def run():
    snapshot = ROOT/'reports/common-2m-development-baseline-v1.json'
    data = json.loads(snapshot.read_text())
    assert data['status'] == 'passed' and data['conditions'] == 8
    rows = [p for p in data['panels'] if p['query_role'] == 'dev_queries'
            and p['reference_panel'] == 'ref_heldout_1000000']
    assert len(rows) == 24 and all(p['training_rows'] == 2000000 for p in rows)
    datasets = [
        ('jina-fineweb-en', 'FineWeb'),
        ('jina-multilingual', 'Jina multilingual'),
        ('minilm-mix', 'MiniLM mix'),
        ('minilm-wikipedia-en', 'MiniLM Wikipedia'),
        ('monet-clip', 'CLIP'),
        ('monet-dino-full', 'DINO full'),
        ('monet-dino-pca768', 'DINO PCA'),
        ('openalex-denseon', 'OpenAlex, corrected'),
    ]
    methods = [('N2', 'Neural', '#245b91', 'o'),
               ('U2-d', 'UMAP default', '#248269', 's'),
               ('U2-n60', 'UMAP rate 60', '#bc641d', '^')]
    budgets = ('B15', 'B250', 'B2000')
    table = {}
    for p in rows:
        source = p['summary']
        assert sha(source['path']) == source['sha256']
        summary = json.loads(Path(source['path']).read_text())
        ci = summary['comparison_identity']
        assert ci['query_role'] == 'dev_queries' and ci['reference_count'] == 1000000
        assert ci['query_ids_sha256'] == p['query_ids_sha256']
        for b in budgets:
            assert p['metrics'][b]['mean'] == summary['score']['budgets'][b]['mean_recall']
        key = p['dataset'], p['method']
        assert key not in table
        table[key] = p
    assert set(table) == {(d, m) for d, _ in datasets for m, *_ in methods}
    folder = ROOT/'reports/common-2m-overview-v1'
    folder.mkdir(exist_ok=False)
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10,
                         'svg.fonttype': 'none', 'axes.spines.top': False,
                         'axes.spines.right': False, 'axes.spines.left': False})
    fig, axes = plt.subplots(1, 3, figsize=(12, 5.7), sharey=True)
    for j, (ax, budget) in enumerate(zip(axes, budgets)):
        for i, (method, label, color, marker) in enumerate(methods):
            values = [100*table[ds, method]['metrics'][budget]['mean'] for ds, _ in datasets]
            ax.scatter(values, np.arange(8)+(i-1)*.19, label=label, c=color,
                       marker=marker, s=35, zorder=3)
        ax.set_title(f'{budget} recall', loc='left', fontweight='bold')
        ax.set_xlim(0, (15, 70, 100)[j])
        ax.set_xticks(([0, 5, 10, 15], [0, 20, 40, 60], [0, 25, 50, 75, 100])[j])
        ax.set_xlabel('Source neighbors recovered (%)')
        ax.set_ylim(7.6, -.6)
        ax.set_yticks(range(8), [label for _, label in datasets])
        ax.tick_params(axis='y', length=0, pad=8)
        ax.grid(axis='x', color='#e5e7eb', linewidth=.8)
        for y in np.arange(.5, 7.5, 1):
            ax.axhline(y, color='#f0f1f3', linewidth=.7, zorder=0)
    fig.suptitle('Common-recipe 2M baselines on unseen points', x=.015, ha='left',
                 fontsize=15, fontweight='bold', y=.98)
    fig.text(.015, .915, '4,096 development queries · fixed 1M unseen references · 2D maps', fontsize=11)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='lower center', bbox_to_anchor=(.56, .025),
               ncol=3, frameon=False)
    fig.text(.015, .005, 'Point means from one fitted model per cell; no intervals or fresh test results shown.',
             fontsize=9, color='#4b5563')
    fig.subplots_adjust(left=.185, right=.98, top=.825, bottom=.19, wspace=.13)
    path = folder/'common-2m-development.svg'
    fig.savefig(path, bbox_inches='tight', metadata={'Date': None})
    plt.close(fig)
    write(folder/'data.json', dict(schema='common-2m-development-overview-v1', status='complete',
          snapshot=dict(path=str(snapshot), sha256=sha(snapshot)),
          figure=dict(path=str(path), sha256=sha(path)), query_role='dev_queries',
          reference_panel='ref_heldout_1000000', budgets=list(budgets), panels=rows,
          interpretation='Descriptive point means on the frozen common baseline; no significance or new sealed-test claim.',
          sealed_test_opened=False))
    print(json.dumps(dict(status='complete', panels=len(rows), figure=str(path))))


if __name__ == '__main__':
    run()
