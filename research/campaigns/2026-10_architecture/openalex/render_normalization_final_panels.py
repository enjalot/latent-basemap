"""Render both independently audited normalization comparison panels."""
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

C = Path('/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017')
OUT = C/'normalization-v1/figures/final-both-panels-v1'


def read(path):
    return json.loads(path.read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run():
    bindings = {}
    for study, audit_name in [('normalization-v1', 'comparison-audit.json'),
                              ('normalization-density-v1', 'result-audit.json')]:
        folder = C/study
        audit = read(folder/audit_name)
        assert audit['status'] == 'passed'
        assert audit['comparison_sha256'] == sha(folder/'comparison.json')
        for name in [audit_name, 'comparison.json']:
            bindings[str(folder/name)] = sha(folder/name)
    comparison = read(C/'normalization-density-v1/comparison.json')
    arms = [('original_constant_300k', 'Original recipe', '#303a45'),
            ('plain_bce', 'Plain BCE', '#5585ae'),
            ('fixed_logit', 'Fixed normalization', '#c47c33'),
            ('learned_logit', 'Learned normalization', '#258873')]
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10,
                         'axes.spines.top': False, 'axes.spines.right': False})
    fig, axes = plt.subplots(2, 3, figsize=(15, 8.5),
                             gridspec_kw={'width_ratios': [1.2, 1.2, 1]})
    fig.subplots_adjust(left=.06, right=.97, top=.83, bottom=.16,
                        wspace=.42, hspace=.45)
    fig.suptitle('Learned normalization misses the practical improvement threshold',
                 x=.06, y=.975, ha='left', fontsize=17)
    fig.text(.06, .92, '2M training rows · 300K successful updates · same 5K development queries', fontsize=11)
    fig.text(.06, .885, 'Both reference panels and comparison families independently audited. Broader-recovery guards pass.', fontsize=10)
    for row, dimension in enumerate([2, 3]):
        for arm, label, color in arms:
            original = (C/f'normalization-v1/controls/constant-{dimension}d-300k'
                        if arm == 'original_constant_300k'
                        else C/f'normalization-v1/fits/{arm}-{dimension}d/u0300000')
            dense = C/f'normalization-density-v1/scores/{arm}-{dimension}d'
            for col, folder in enumerate([original, dense]):
                record = read(folder/'score.json')
                assert record['status'] == 'complete' and not record['final_test_queries_used']
                assert sha(folder/'recall.f64.npy') == record['recall_sha256']
                values = np.load(folder/'recall.f64.npy').mean(axis=0)
                np.testing.assert_allclose(values, record['recall'], atol=1e-14, rtol=0)
                bindings[str(folder/'score.json')] = sha(folder/'score.json')
                axes[row, col].plot(record['budgets'], values*100, '-o', color=color,
                                    label=label, markersize=3, linewidth=1.7)
        for col, title in enumerate(['250K references', '2M references']):
            ax = axes[row, col]
            ax.set_title(f'{dimension}D · {title}', loc='left', fontsize=11)
            ax.set_xscale('log')
            ticks = [15, 250, 2000] if col == 0 else [15, 250, 2000, 16000]
            ax.set_xticks(ticks, [f'{v:,}' for v in ticks])
            ax.set_ylim(0, 83)
            ax.grid(axis='y', alpha=.2)
            ax.set_xlabel('Map candidates inspected')
            if col == 0:
                ax.set_ylabel('Source-neighbor recall (%)')
        delta = comparison['results'][str(dimension)]['controls']['original_constant_300k']
        ax = axes[row, 2]
        ax.axvline(0, color='#555', linewidth=.8)
        ax.axvline(1, color='#999', linestyle='--', linewidth=1)
        for y, index in enumerate([0, 4]):
            mean = delta['difference'][index]*100
            lower, upper = np.array(delta['family95_ci'][index])*100
            ax.errorbar(mean, y, xerr=[[mean-lower], [upper-mean]], fmt='o',
                        color='#258873', capsize=4, linewidth=1.8)
            ax.annotate(f'{mean:+.3f}', (mean, y), xytext=(0, 14),
                        textcoords='offset points', ha='center', fontsize=10)
        ax.set_yticks([0, 1], ['250K refs', '2M refs'])
        ax.set_ylim(1.6, -.65)
        ax.set_xlim(-.65, 1.15)
        ax.set_xticks([-.5, 0, .5, 1])
        ax.set_title(f'{dimension}D · learned minus original', loc='left', fontsize=11)
        ax.set_xlabel('Tight-recall change (percentage points)')
        ax.grid(axis='x', alpha=.15)
        ax.annotate('Required +1 pp', (1, 1.5), ha='right', fontsize=8, color='#555')
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='lower left', bbox_to_anchor=(.055, .065),
               frameon=False, ncols=4, fontsize=10)
    fig.text(.06, .045, 'Intervals: 50K paired-query draws, Bonferroni family of 54. Reference density changes source-neighbor truth.', fontsize=9)
    fig.text(.06, .021, 'Adaptive development evidence. The original recipe also differs in noise, capping and geometry weights. Final test queries remain sealed.', fontsize=9)
    OUT.mkdir(parents=True, exist_ok=False)
    for extension in ['png', 'svg']:
        fig.savefig(OUT/f'normalization-final-panels.{extension}', dpi=160, facecolor='white')
    plt.close(fig)
    result = {'status': 'complete', 'created_utc': datetime.now(timezone.utc).isoformat(),
              'input_sha256': bindings, 'worker_sha256': sha(Path(__file__)),
              'output_sha256': {p.name: sha(p) for p in OUT.glob('normalization-final-panels.*')},
              'final_test_queries_used': False}
    (OUT/'complete.json').write_text(json.dumps(result, indent=2)+'\n')
    print(OUT/'normalization-final-panels.png')


if __name__ == '__main__':
    run()
