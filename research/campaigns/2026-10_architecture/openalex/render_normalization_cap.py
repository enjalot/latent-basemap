"""Export both-panel recall curves after the fixed combination audit passes."""
from pathlib import Path
import json
import hashlib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np

C = Path('/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017')
STUDY = C/'normalization-local-cap-v1'


def read(path):
    return json.loads(path.read_text())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run():
    summary, audit = read(STUDY/'summary.json'), read(STUDY/'result-audit.json')
    assert audit['status'] == 'passed' and audit['summary_sha256'] == digest(STUDY/'summary.json')
    assert not summary['final_test_queries_used']
    output = STUDY/'figures-v1'; output.mkdir(exist_ok=False)
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10,
        'axes.spines.top': False, 'axes.spines.right': False, 'svg.fonttype': 'none'})
    fig, axes = plt.subplots(2, 2, figsize=(12.8, 9.4), sharey=True)
    styles = [('original-direct', 'Original direct', '#68717a', '--'),
              ('original-cap2', 'Original + cap2', '#2475b6', '-'),
              ('learned-direct', 'Learned-logit direct', '#bd7623', '--'),
              ('learned-cap2', 'Learned-logit + cap2', '#b83b55', '-')]
    inputs = {str(STUDY/'summary.json'): digest(STUDY/'summary.json'),
              str(STUDY/'result-audit.json'): digest(STUDY/'result-audit.json')}
    for i, d in enumerate([2, 3]):
        for j, panel in enumerate(['original250k', 'density2m']):
            ax = axes[i, j]
            for name, label, color, linestyle in styles:
                if name == 'original-direct':
                    folder = C/f'native-local-cap-v1/control-{d}d'
                elif name == 'original-cap2':
                    folder = C/f'native-local-cap-v1/{d}d-cap200'
                else:
                    folder = STUDY/f'{d}d-{name}'
                path = folder/panel/'score.json'; record = read(path)
                values = np.load(folder/panel/'recall.f64.npy')
                assert digest(folder/panel/'recall.f64.npy') == record['recall_sha256']
                np.testing.assert_allclose(values.mean(axis=0), record['recall'], atol=1e-14, rtol=0)
                inputs[str(path)] = digest(path)
                ax.plot(record['budgets'], np.asarray(record['recall'])*100,
                    color=color, linestyle=linestyle, marker='o', markersize=4, linewidth=1.7, label=label)
            ax.set_xscale('log')
            ticks = [15, 50, 250, 1000, 2000] if panel == 'original250k' else [15, 250, 2000, 16000]
            ax.set_xticks(ticks, [f'{k:,}' for k in ticks])
            ax.minorticks_off(); ax.set_ylim(0, 82)
            ax.yaxis.set_major_formatter(PercentFormatter(100, decimals=0))
            ax.grid(axis='y', alpha=.2); ax.set_axisbelow(True)
            ax.set_title(f'{d}D · '+('250,000 references' if panel == 'original250k' else '2,000,000 references'), loc='left')
            ax.set_xlabel('Map candidates inspected (log scale)')
            if j == 0:
                ax.set_ylabel('Source-neighbor recall (k = 15)')
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='upper center', bbox_to_anchor=(.5, .935), ncol=4, frameon=False)
    fig.suptitle('Learned-logit training and bounded neighbor placement', fontsize=17, x=.08, ha='left', y=.988)
    fig.text(.08, .951, 'OpenAlex · same 2M training anchors · 300K updates · 5,000 reused development queries', color='#50565b')
    decisions = ', '.join(f'{d}D '+('passes' if summary['candidate_passed'][str(d)] else 'does not pass') for d in [2, 3])
    fig.text(.08, .06, 'Registered combined screen: '+decisions+'. No held-out confirmation or automatic promotion.', fontsize=10)
    fig.text(.08, .033, 'Cap2 limits movement toward mode placement by local anchor spacing. The training comparison changes the whole objective branch.', fontsize=9, color='#50565b')
    fig.subplots_adjust(left=.08, right=.98, bottom=.15, top=.87, hspace=.34, wspace=.18)
    for extension in ['png', 'svg']:
        fig.savefig(output/f'combination-recall.{extension}', dpi=170, facecolor='white')
    plt.close(fig)
    record = {'status': 'rendered', 'input_sha256': inputs, 'renderer_sha256': digest(Path(__file__)),
        'files': {p.name: digest(p) for p in output.iterdir() if p.is_file()},
        'final_test_queries_used': False, 'visual_review_pending': True}
    (output/'render.json').write_text(json.dumps(record, indent=2)+'\n')
    print(str(output/'combination-recall.png'))


if __name__ == '__main__':
    run()
