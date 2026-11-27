"""Render the audited, matched 2D250K objective comparison."""
from pathlib import Path
import hashlib
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

BASE = Path('/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/normalization-v1')


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run():
    arms = [('plain_bce', 'Plain BCE', '#607382'), ('fixed_logit', 'Fixed normalization', '#c67a34'),
            ('learned_logit', 'Learned normalization', '#267b68')]
    records, bindings = {}, {}
    for arm, _, _ in arms:
        audit_path = BASE / f'audits/{arm}-2d-u0250000.json'
        audit = json.loads(audit_path.read_text())
        folder = BASE / f'fits/{arm}-2d/u0250000'
        assert audit['status'] == 'passed'
        for name, key in [('score.json', 'score_sha256'), ('continuity.json', 'continuity_sha256'),
                          ('complete.json', 'fit_receipt_sha256')]:
            assert sha(folder/name) == audit[key]
        records[arm] = audit
        bindings[str(audit_path)] = sha(audit_path)
    out = BASE / 'figures/interim2d250k-v2'
    out.mkdir(parents=True, exist_ok=False)
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10, 'axes.spines.top': False,
                         'axes.spines.right': False})
    fig, axes = plt.subplots(1, 2, figsize=(11, 5.2), gridspec_kw={'width_ratios': [1.5, 1]})
    fig.subplots_adjust(left=.075, right=.975, top=.78, bottom=.23, wspace=.30)
    fig.suptitle('Learned normalization improves interim 2D recall', x=.075, ha='left', y=.97, fontsize=15)
    fig.text(.075, .88, '2M training rows · 250K successful updates · 5K development queries / 250K references', fontsize=10)
    for arm, label, color in arms:
        row = records[arm]
        axes[0].plot(row['budgets'], 100*np.array(row['recall']), '-o', color=color, label=label, markersize=4)
    axes[0].set_xscale('log')
    axes[0].set_xticks([15, 50, 250, 1000, 2000], ['15', '50', '250', '1,000', '2,000'])
    axes[0].set_xlabel('Map candidates inspected')
    axes[0].set_ylabel('Source-neighbor recall (%)')
    axes[0].set_ylim(0, 75)
    axes[0].grid(axis='y', alpha=.2)
    axes[0].legend(loc='upper left', frameon=False, fontsize=9)
    for arm, label, color in arms:
        short = {'plain_bce': 'Plain BCE', 'fixed_logit': 'Fixed β', 'learned_logit': 'Learned β'}[arm]
        axes[1].scatter(records[arm]['continuity'], short, color=color, s=60)
        axes[1].annotate(f"{records[arm]['continuity']:.6f}",
                         (records[arm]['continuity'], short), xytext=(0, 10),
                         textcoords='offset points', ha='center', fontsize=9)
    axes[1].set_xlim(.9448, .9484)
    axes[1].set_xticks([.945, .946, .947, .948])
    axes[1].margins(y=.30)
    axes[1].set_xlabel('Source-k continuity (higher is better)')
    axes[1].grid(axis='x', alpha=.2)
    axes[1].tick_params(axis='y', length=0)
    fig.text(.075, .07, 'Interim point estimates; final selection is at 300K. No confidence claim or full-corpus evaluation.\n'
             'Tight recall: learned 5.7960% · plain 5.2853% · fixed 4.4693%.', fontsize=9, color='#444444')
    for extension in ['png', 'svg']:
        fig.savefig(out / f'normalization-interim.{extension}', dpi=160, facecolor='white')
    plt.close(fig)
    (out / 'complete.json').write_text(json.dumps({'status':'complete', 'audits_sha256':bindings,
        'code_sha256':sha(Path(__file__)), 'outputs_sha256':{p.name:sha(p) for p in out.glob('normalization-interim.*')},
        'final_test_queries_used':False}, indent=2)+'\n')
    print(out)


if __name__ == '__main__':
    run()
