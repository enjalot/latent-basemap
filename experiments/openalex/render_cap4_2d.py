"""Observed 2D movement-dose curves; no fitted or extrapolated response."""
import hashlib
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

C = Path('/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017')
STUDY = C/'2d-cap4-v1'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run():
    summary = json.loads((STUDY/'summary.json').read_text())
    audit = json.loads((STUDY/'result-audit.json').read_text())
    assert audit['status'] == 'passed' and audit['summary_sha256'] == sha(STUDY/'summary.json')
    folder = STUDY/'figures-v1'; folder.mkdir()
    means = summary['means']
    fig, axes = plt.subplots(2, 2, figsize=(10.8, 7.4), sharex=True)
    titles = [(0, '250K references · tight recall', '15 map candidates'),
              (4, '2M references · tight recall', '15 map candidates'),
              (2, '250K references · wider recovery', '2,000 map candidates'),
              (7, '2M references · wider recovery', '16,000 map candidates')]
    lines = []
    for ax, (metric, title, subtitle) in zip(axes.flat, titles):
        for branch, label, color, marker in [('original', 'Original training', '#2369a8', 'o'),
                                            ('learned', 'Learned-logit branch', '#c56a16', 's')]:
            y = [means[branch+str(level)][metric] for level in [0, 2, 4]]
            line, = ax.plot([0, 2, 4], y, marker=marker, color=color, lw=1.8, ms=6, label=label)
            if metric == 0:
                lines.append(line)
            for x, value in [(4, y[-1])]:
                offset = 8 if branch == 'original' else -15
                ax.annotate(f'{100*value:.2f}%', (x, value), xytext=(0, offset),
                            textcoords='offset points', ha='center', fontsize=8, color=color)
        ax.set_title(title+'\n'+subtitle, fontsize=11, loc='left')
        ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=1))
        ax.set_xticks([0, 2, 4], ['Direct', '2× radius', '4× radius'])
        ax.set_xlim(-.35, 4.35); ax.margins(y=.34)
        ax.grid(axis='y', alpha=.2); ax.spines[['top', 'right']].set_visible(False)
    fig.suptitle('A larger 2D placement allowance helps only some neighborhood scales', x=.07,
                 ha='left', fontsize=15, y=.98)
    fig.legend(handles=lines, loc='upper center', bbox_to_anchor=(.5, .925), ncol=2, frameon=False)
    fig.text(.07, .025, '5,000 reused development queries; fixed 300K models. Lines connect observed settings.\n'
             'Both 4× candidates fail the registered screen. The full 63-contrast intervals and retention checks are in the report.', fontsize=9)
    fig.tight_layout(rect=[.03, .09, .99, .87], h_pad=2.3, w_pad=2.5)
    outputs = {}
    for extension in ['png', 'svg']:
        path = folder/f'movement-dose.{extension}'; fig.savefig(path, dpi=160, facecolor='white')
        outputs[path.name] = sha(path)
    plt.close(fig)
    receipt = {'status': 'rendered_pending_visual_review', 'source_summary_sha256': sha(STUDY/'summary.json'),
        'source_audit_sha256': sha(STUDY/'result-audit.json'), 'worker_sha256': sha(Path(__file__)),
        'metrics': [0, 4, 2, 7], 'observed_multipliers': [0, 2, 4], 'files': outputs,
        'final_test_queries_used': False}
    (folder/'complete.json').write_text(json.dumps(receipt, indent=2)+'\n')
    print({'figure': str(folder/'movement-dose.png')})


if __name__ == '__main__':
    run()
