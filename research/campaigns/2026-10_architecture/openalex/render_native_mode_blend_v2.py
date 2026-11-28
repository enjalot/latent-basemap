"""Plot all registered native placement strengths and audited endpoint controls."""
from datetime import datetime, timezone
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

from common import ROOT, sha256, write_json

C = ROOT / 'research/fidelity-20261017'
STUDY = C / 'native-mode-blend-v1'


def read(path):
    return json.loads(path.read_text())


def run():
    destination = STUDY / 'figure-v2'
    destination.mkdir(exist_ok=False)
    summary = read(STUDY / 'summary.json')
    audit = read(STUDY / 'result-audit.json')
    placement = C / 'native-anchor-placement-2m-v1'
    if audit['status'] != 'passed' or audit['summary_sha256'] != sha256(STUDY / 'summary.json'):
        raise ValueError('Changed or unaudited blend result')
    if read(placement / 'result-audit.json')['summary_sha256'] != sha256(placement / 'summary.json'):
        raise ValueError('Changed full placement result')
    fig, axes = plt.subplots(2, 2, figsize=(11, 8.4))
    fig.subplots_adjust(left=.085, right=.98, top=.84, bottom=.24, hspace=.42, wspace=.25)
    values = {}
    for dimension, color in [(2, '#d55e00'), (3, '#0072b2')]:
        for column, panel in enumerate(['original250k', 'density2m']):
            baseline_folder = (C / f'dose/constant-{dimension}d/u0300000' if panel == 'original250k'
                               else C / f'density-300k-v1/maps/2m-constant-{dimension}d-300000')
            base = read(baseline_folder / 'score.json')
            full = read(placement / f'{dimension}d' / panel / 'score.json')
            for row, budget in [(0, 15), (1, 2000 if panel == 'original250k' else 16000)]:
                means = [base['recall'][base['budgets'].index(budget)]]
                for alpha in [.25, .5, .75]:
                    key = f'{dimension}d-a{round(alpha * 100):03d}'
                    record = next(x for x in summary['contrasts'] if x['candidate'] == key
                                  and x['panel'] == panel and x['metric'] == f'recall{budget}')
                    means.append(record['blended'])
                means.append(full['recall'][full['budgets'].index(budget)])
                axes[row, column].plot([0, .25, .5, .75, 1], means, marker='o', color=color,
                                       linewidth=2, label=f'{dimension}D')
                if row == 1:
                    axes[row, column].axhline(means[0] - .005, color=color, linestyle=':', alpha=.65)
                values[f'{dimension}d/{panel}/recall{budget}'] = means
    for column, title in enumerate(['250,000 references', '2,000,000 references']):
        axes[0, column].set_title(title, fontsize=12)
        for row in [0, 1]:
            axis = axes[row, column]
            axis.set_xticks([0, .25, .5, .75, 1], ['Direct', '25%', '50%', '75%', 'Full mode'])
            axis.yaxis.set_major_formatter(PercentFormatter(1, decimals=1))
            axis.grid(axis='y', color='#dedede', linewidth=.6)
            axis.set_axisbelow(True)
            axis.spines[['top', 'right']].set_visible(False)
            axis.set_xlabel('Movement toward placed coordinates')
    axes[0, 0].set_ylabel('Recovery within 15 map candidates')
    axes[0, 1].set_ylabel('Recovery within 15 map candidates')
    axes[1, 0].set_ylabel('Recovery within 2,000 map candidates')
    axes[1, 1].set_ylabel('Recovery within 16,000 map candidates')
    fig.suptitle('Partial mode placement still loses wider recovery', x=.085, y=.97, ha='left', fontsize=16)
    fig.text(.085, .922, 'Fixed 300K native models and 2M-anchor lookup · all six intermediate settings fail the declared screen.', fontsize=10)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='lower left', bbox_to_anchor=(.08, .085), ncol=2, frameon=False)
    fig.text(.28, .11, 'Dotted lines: direct recovery minus the allowed 0.5 percentage-point broad loss.', fontsize=9)
    fig.text(.085, .038, 'Same 5,000 development queries. Recomputed source truth per panel. Means shown; paired intervals and continuity are saved separately.', fontsize=8.5)
    files = {}
    for extension in ['png', 'svg']:
        path = destination / f'placement-strength.{extension}'
        fig.savefig(path, dpi=170, facecolor='white')
        files[path.name] = sha256(path)
    plt.close(fig)
    write_json(destination / 'figure.json', {
        'status': 'complete', 'created_utc': datetime.now(timezone.utc).isoformat(),
        'summary_sha256': sha256(STUDY / 'summary.json'), 'audit_sha256': sha256(STUDY / 'result-audit.json'),
        'full_placement_summary_sha256': sha256(placement / 'summary.json'),
        'renderer_sha256': sha256(Path(__file__)), 'alphas': [0, .25, .5, .75, 1],
        'means': values, 'files': files, 'final_test_queries_used': False,
    })


if __name__ == '__main__':
    run()
