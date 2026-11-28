"""Readable labels for the completed window diagnostic; preserve v1 figures."""
import hashlib
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

S = Path('/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/hierarchical-preflight-v1')


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run():
    assert not (S / 'window-coverage-v2.png').exists()
    assert json.loads((S / 'independent-audit.json').read_text())['status'] == 'passed'
    data = json.loads((S / 'training-coverage.json').read_text())
    assert sha(S / 'training-coverage.json') == json.loads((S / 'terminal.json').read_text())['training_coverage_sha256']
    labels, coverage, segments = [], [], []
    for d in [2, 3]:
        for size in [6000, 47059]:
            r = data['dimensions'][str(d)]['windows'][str(size)]
            labels.append(f'{d}D\nM={size:,}')
            coverage.append(r['all_training_anchor_coverage'] * 100)
            v = r['source_mass_means']
            segments.append([v['same_owner'], v['inside_owner_but_different_owner'],
                             v['any_shared_window'] - v['inside_query_owner_window'],
                             1 - v['any_shared_window']])
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.7))
    x = np.arange(4)
    axes[0].bar(x, coverage, color=['#96c4d9', '#267fa5', '#a3cbb1', '#3b8758'])
    for i, value in enumerate(coverage):
        axes[0].text(i, value + 1.8, f'{value:.2f}%', ha='center', fontsize=10)
    axes[0].set_title('Training anchors in at least one window', fontsize=11)
    axes[0].set_ylabel('Share of all 2M training anchors (%)')
    values = np.asarray(segments) * 100
    bottom = np.zeros(4)
    for i, (label, color) in enumerate([
        ('Same chosen window', '#267fa5'), ('Inside query window; different assignment', '#df9b48'),
        ('Another window shared', '#89b8a0'), ('No shared window', '#d6d6d6')]):
        axes[1].bar(x, values[:, i], bottom=bottom, label=label, color=color)
        bottom += values[:, i]
    axes[1].set_title('Where sampled source top-15 neighbors fall', fontsize=11)
    axes[1].set_ylabel('Source-neighbor mass, 512 training queries (%)')
    axes[1].legend(loc='upper center', bbox_to_anchor=(.5, -.24), frameon=False, fontsize=8.5)
    for axis in axes:
        axis.set_xticks(x, labels, fontsize=9)
        axis.set_xlabel('Points per window (M)', fontsize=9)
        axis.set_ylim(0, 110)
        axis.spines[['top', 'right']].set_visible(False)
        axis.grid(axis='y', alpha=.18)
        axis.set_axisbelow(True)
    fig.suptitle('Window coverage before refinement: 128 centers fitted on training anchors', fontsize=13)
    fig.text(.015, .015, 'Descriptive diagnostic. No new layout fitted or development-quality selection. Shared-window mass is not final-map recall.', fontsize=8.5)
    fig.subplots_adjust(bottom=.33, top=.86, wspace=.27)
    for suffix in ['png', 'svg']:
        fig.savefig(S / f'window-coverage-v2.{suffix}', dpi=180)
    plt.close(fig)
    (S / 'figure-v2-receipt.json').write_text(json.dumps({
        'reason': 'v1 tick labels overlapped; shorter labels and an explicit axis title',
        'data_sha256': sha(S / 'training-coverage.json'),
        'audit_sha256': sha(S / 'independent-audit.json'), 'renderer_sha256': sha(Path(__file__)),
        'figures': {s: sha(S / f'window-coverage-v2.{s}') for s in ['png', 'svg']},
        'previous_figures_and_scientific_results_preserved': True}, indent=2) + '\n')


if __name__ == '__main__':
    run()
