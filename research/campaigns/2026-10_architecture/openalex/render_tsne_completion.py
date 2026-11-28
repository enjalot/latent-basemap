"""Audited recall curves for completed and prior3D maps."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter, ScalarFormatter
from tsne_completion_common import *


def run():
    summary, audit = read(STUDY/'summary.json'), read(STUDY/'result-audit.json')
    assert audit['status'] == 'passed'
    checked(STUDY/'summary.json', audit['summary_sha256'])
    folder = STUDY/'figures-v1'; folder.mkdir()
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 5.3), sharey=True)
    names = [('native300K', 'Native 300K', '#777777', ':'),
             ('learned_cap2', 'Learned branch + cap2', '#c47121', '-.'),
             ('previous1250', 't-SNE 1,250', '#2979b3', '--'),
             ('completed2250', 't-SNE 2,250 (continued)', '#22845a', '-')]
    for ax, panel, title in zip(axes, ['original250k', 'density2m'], ['250K references', '2M references']):
        for key, label, color, style in names:
            record = read(STUDY/'scores'/key/panel/'score.json')
            ax.plot(record['budgets'], record['recall'], color=color, ls=style,
                    marker='o', ms=4, lw=1.9, label=label)
        ax.set_xscale('log'); ax.set_xticks([15, 250, 2000] if panel == 'original250k' else [15, 250, 2000, 16000])
        ax.xaxis.set_major_formatter(ScalarFormatter())
        ax.set_title(title, loc='left'); ax.set_xlabel('Map candidates inspected')
        ax.set_ylim(0, .85); ax.yaxis.set_major_formatter(PercentFormatter(1))
        ax.grid(alpha=.2); ax.spines[['top', 'right']].set_visible(False)
    axes[0].set_ylabel('Source top-15 neighbor recovery')
    fig.suptitle('Completing the same 2M-anchor 3D t-SNE trajectory', x=.075, ha='left', fontsize=15)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, ncol=2, frameon=False, loc='upper center', bbox_to_anchor=(.53, .92))
    fit = read(STUDY/'fit/complete.json')
    fig.text(.075, .025, f"5,000 reused development queries. Continuation adds {fit['additional_actual_updates']:,} actual updates.\n"
             'Original time limit preserved; later run and its cost reported separately. Paired intervals and retention checks are in the report.', fontsize=9)
    fig.tight_layout(rect=[.025, .13, .99, .78])
    outputs = {}
    for extension in ['png', 'svg']:
        path = folder/f'continued-3d-recall.{extension}'; fig.savefig(path, dpi=160, facecolor='white')
        outputs[path.name] = sha256(path)
    plt.close(fig)
    write_json(folder/'complete.json', {'status': 'rendered_pending_visual_review',
        'source_summary_sha256': sha256(STUDY/'summary.json'), 'source_audit_sha256': sha256(STUDY/'result-audit.json'),
        'worker_sha256': sha256(Path(__file__)), 'files': outputs, 'final_test_queries_used': False})


if __name__ == '__main__':
    run()
