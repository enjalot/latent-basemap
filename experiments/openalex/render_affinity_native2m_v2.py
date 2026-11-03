"""Visualize the audited attraction-distribution diagnostic."""
from datetime import datetime, timezone
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np

C = Path('/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017')
sys.path.insert(0, str(C / 'affinity-native2m-code-v1'))
from common import sha256, write_json


def run():
    study = C / 'affinity-native2m-v1'
    result = json.loads((study / 'summary.json').read_text())
    audit = json.loads((study / 'result-audit.json').read_text())
    if audit['status'] != 'passed' or sha256(study / 'summary.json') != audit['summary_sha256']:
        raise ValueError('Unqualified summary')
    out = study / 'figure-v2'
    out.mkdir(exist_ok=False)
    fig, axes = plt.subplots(1, 2, figsize=(11.8, 6.1))
    fig.subplots_adjust(left=.08, right=.98, top=.78, bottom=.27, wspace=.44)
    curve = np.asarray(result['cumulative_rank_mass'])
    axes[0].plot(np.arange(1, 301), curve, color='#0072b2', linewidth=2.5)
    axes[0].axvline(15, color='#777777', linestyle=':', linewidth=1)
    axes[0].scatter([15], [curve[14]], color='#0072b2', zorder=3)
    axes[0].annotate(f'First 15: {curve[14]:.1%}', (15, curve[14]), xytext=(28, .35),
                     arrowprops={'arrowstyle': '-', 'color': '#666666'}, fontsize=10)
    axes[0].set_xscale('log')
    axes[0].set_xticks([1, 5, 15, 50, 150, 300], ['1', '5', '15', '50', '150', '300'])
    axes[0].set_xlim(1, 300)
    axes[0].set_ylim(0, 1.03)
    axes[0].yaxis.set_major_formatter(PercentFormatter(1))
    axes[0].set_title('Conditional t-SNE probability by neighbor rank', fontsize=11)
    axes[0].set_ylabel('Mean cumulative attraction probability')
    axes[0].set_xlabel('Stored neighbor rank', labelpad=9)
    inside = result['columns']['mass_in_native_symmetric15']['mean']
    axes[1].barh([1, 0], [1, inside], color='#0072b2', height=.52, label='Inside native graph')
    axes[1].barh([1, 0], [0, 1-inside], left=[1, inside], color='#e69f00', height=.52,
                 label='Outside native graph')
    axes[1].set_yticks([1, 0], ['Native k15', 't-SNE p100'])
    axes[1].set_xlim(0, 1)
    axes[1].set_ylim(-.6, 1.6)
    axes[1].xaxis.set_major_formatter(PercentFormatter(1))
    axes[1].set_title('Joint probability on the actual native graph', fontsize=11)
    axes[1].set_xlabel('Total attraction probability', labelpad=9)
    axes[1].text(.5, 1, '100%', color='white', ha='center', va='center', fontsize=11)
    axes[1].text(inside/2, 0, f'{inside:.1%}', color='white', ha='center', va='center', fontsize=11)
    axes[1].text((1+inside)/2, 0, f'{1-inside:.1%}', ha='center', va='center', fontsize=11)
    axes[1].legend(loc='upper center', bbox_to_anchor=(.5, -.22), ncol=2, frameon=False, fontsize=8.5)
    for ax in axes:
        ax.spines[['top', 'right']].set_visible(False)
        ax.grid(axis='x' if ax is axes[1] else 'y', color='#dddddd', linewidth=.6)
        ax.set_axisbelow(True)
    fig.suptitle('Half of t-SNE attraction lies outside the native 15-neighbor graph',
                 x=.08, y=.96, ha='left', fontsize=15)
    fig.text(.08, .90, 'Same 2M training papers · p100 weights on the fitted 300-neighbor graph · no evaluation queries', fontsize=10)
    fig.text(.08, .105, 'Symmetric support includes either native edge direction. The 300-neighbor graph covers 99.9973% of native directed edges.', fontsize=9)
    fig.text(.08, .064, 'Training-distribution diagnostic; this does not establish that broader or weighted attraction improves map quality.', fontsize=9)
    files = {}
    for extension in ['png', 'svg']:
        path = out / f'attraction-support.{extension}'
        fig.savefig(path, dpi=170, facecolor='white')
        files[path.name] = sha256(path)
    plt.close(fig)
    write_json(out / 'figure.json', {'status': 'complete', 'created_utc': datetime.now(timezone.utc).isoformat(),
        'summary_sha256': sha256(study / 'summary.json'), 'audit_sha256': sha256(study / 'result-audit.json'),
        'renderer_sha256': sha256(Path(__file__)), 'files': files, 'final_test_queries_used': False})


if __name__ == '__main__':
    run()
