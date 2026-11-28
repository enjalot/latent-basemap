"""Render audited recall changes for the fixed-anchor displacement caps."""
from pathlib import Path
import hashlib
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

STUDY = Path('/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/native-local-cap-v1')


def read(path):
    return json.loads(path.read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run():
    result, audit = read(STUDY / 'summary.json'), read(STUDY / 'result-audit.json')
    assert audit['status'] == 'passed' and audit['summary_sha256'] == sha(STUDY / 'summary.json')
    out = STUDY / 'figures-v2'
    out.mkdir(exist_ok=False)
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10,
                         'axes.spines.top': False, 'axes.spines.right': False})
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 7.2), sharey=True)
    fig.subplots_adjust(left=.09, right=.98, bottom=.25, top=.80, hspace=.35, wspace=.12)
    fig.suptitle('Local movement caps improve 3D recall with broader recovery retained',
                 x=.09, y=.975, ha='left', fontsize=15)
    fig.text(.09, .915, 'Same 300K models · 2M fixed training anchors · 5K development queries', fontsize=10)
    colors = {.5: '#7c8794', 1.: '#327a9a', 2.: '#d58122'}
    handles = []
    for row, dimension in enumerate([2, 3]):
        for column, panel in enumerate(['original250k', 'density2m']):
            ax = axes[row, column]
            control = read(STUDY / f'control-{dimension}d' / panel / 'score.json')
            for candidate in [r for r in result['candidates'] if r['dimension'] == dimension]:
                score_path = STUDY / candidate['candidate'] / panel / 'score.json'
                assert sha(score_path) == candidate['score_sha256'][panel]
                score = read(score_path)
                y = 100*(np.array(score['recall'])-control['recall'])
                line, = ax.plot(score['budgets'], y, '-o', color=colors[candidate['multiplier']],
                    markersize=3.5, label=f"Cap {candidate['multiplier']:g} × local radius")
                if row == 0 and column == 0:
                    handles.append(line)
                ci = 100*np.array(candidate['family95_intervals'][0 if column == 0 else 4])
                ax.errorbar([15], [y[0]], yerr=np.array([[y[0]-ci[0]], [ci[1]-y[0]]]),
                    color=colors[candidate['multiplier']], capsize=3, linewidth=1)
            ax.axhline(0, color='#555555', linewidth=.8)
            ax.axhline(-.5, color='#b66c70', linestyle='--', linewidth=.9)
            ax.set_xscale('log')
            ticks = [15, 250, 2000] if column == 0 else [15, 250, 2000, 16000]
            ax.set_xticks(ticks, ['15', '250', '2K'] if column == 0 else ['15', '250', '2K', '16K'])
            ax.set_ylim(-.65, 4.1)
            ax.set_yticks([0, 1, 2, 3, 4])
            ax.grid(axis='y', alpha=.18)
            ax.set_title(f"{dimension}D · {'250K' if column == 0 else '2M'} references", fontsize=11)
            if row == 1:
                ax.set_xlabel('Map candidates inspected')
    fig.text(.035, .525, 'Recall change (percentage points)', rotation=90, va='center', ha='center')
    fig.legend(handles=handles, loc='upper center', bbox_to_anchor=(.55, .89), ncol=3, frameon=False)
    fig.text(.09, .145, '3D caps 1× and 2× pass the registered development screen. 2D tight gains remain below the 1-point minimum.', fontsize=9)
    fig.text(.09, .105, 'Bars at 15: joint family-adjusted 95% intervals. Dashed line: maximum allowed broader-recall loss (−0.5 points).', fontsize=9)
    fig.text(.09, .055, 'Adaptive development result; final queries remain sealed. Additional CPU study: 2.23 min; reuses earlier mode placements.',
             fontsize=9, color='#555555')
    for extension in ['png', 'svg']:
        fig.savefig(out / f'local-cap-recall.{extension}', dpi=160, facecolor='white')
    plt.close(fig)
    (out / 'complete.json').write_text(json.dumps({'status': 'complete', 'summary_sha256': sha(STUDY / 'summary.json'),
        'audit_sha256': sha(STUDY / 'result-audit.json'), 'code_sha256': sha(Path(__file__)),
        'output_sha256': {p.name: sha(p) for p in out.glob('local-cap-recall.*')}}, indent=2)+'\n')
    print(out)


if __name__ == '__main__':
    run()
