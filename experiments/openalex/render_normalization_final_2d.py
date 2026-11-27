"""Render audited 300K 2D endpoints; the full normalization family is pending."""
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

C = Path('/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017')
BASE = C / 'normalization-v1'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_text())


def run():
    bindings, records = {}, {}
    for arm in ['plain_bce', 'fixed_logit', 'learned_logit']:
        path = BASE / f'audits/{arm}-2d-u0300000.json'
        audit = read(path)
        assert audit['status'] == 'passed' and audit['updates'] == 300000
        assert audit['dimension'] == 2 and not audit['final_test_queries_used']
        folder = BASE / f'fits/{arm}-2d/u0300000'
        for name, key in [('score.json', 'score_sha256'), ('continuity.json', 'continuity_sha256'),
                          ('complete.json', 'fit_receipt_sha256')]:
            assert sha(folder / name) == audit[key]
        records[arm] = audit
        bindings[str(path)] = sha(path)
    path = C / 'priority-v1/matched300k-audit.json'
    audit = read(path)
    assert audit['status'] == 'passed' and not audit['final_test_queries_used']
    bindings[str(path)] = sha(path)
    folder = BASE / 'controls/constant-2d-300k'
    score, continuity, receipt = [read(folder / n) for n in ['score.json', 'continuity.json', 'complete.json']]
    assert sha(folder / 'score.json') == audit['results']['2']['score_sha256'] == receipt['parent_score_sha256']
    for name, digest in [('recall.f64.npy', score['recall_sha256']),
                         ('continuity.f64.npy', continuity['values_sha256'])]:
        assert sha(folder / name) == digest
    np.testing.assert_allclose(np.load(folder / 'recall.f64.npy').mean(axis=0), score['recall'], atol=1e-14, rtol=0)
    np.testing.assert_allclose(continuity['mean'], audit['results']['2']['continuity'], atol=1e-14, rtol=0)
    np.testing.assert_allclose(np.load(folder / 'continuity.f64.npy').mean(), continuity['mean'], atol=1e-14, rtol=0)
    records['native'] = dict(budgets=score['budgets'], recall=score['recall'], continuity=continuity['mean'])
    for name in ['score.json', 'continuity.json', 'complete.json']:
        bindings[str(folder / name)] = sha(folder / name)
    arms = [('native', 'Original recipe', '#303a45'), ('plain_bce', 'Plain BCE', '#5585ae'),
            ('fixed_logit', 'Fixed normalization', '#c47c33'), ('learned_logit', 'Learned normalization', '#258873')]
    out = BASE / 'figures/final2d300k-v1'
    out.mkdir(parents=True, exist_ok=False)
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10,
                         'axes.spines.top': False, 'axes.spines.right': False})
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.8), gridspec_kw={'width_ratios': [1.65, 1]})
    fig.subplots_adjust(left=.075, right=.97, top=.78, bottom=.23, wspace=.50)
    fig.suptitle('Learned normalization stays below the original 2D tight recall',
                 x=.075, y=.97, ha='left', fontsize=15)
    fig.text(.075, .88, '2M training rows · 300K successful updates · 5K development queries / 250K references', fontsize=10)
    for row_index, (arm, label, color) in enumerate(arms):
        record = records[arm]
        axes[0].plot(record['budgets'], 100*np.array(record['recall']), '-o', color=color,
                     label=label, markersize=4, linewidth=1.7)
        tight = 100*record['recall'][0]
        axes[1].scatter(tight, row_index, color=color, s=65, zorder=3)
        axes[1].annotate(f'{tight:.4f}%', (tight, row_index), xytext=(8, 0),
                         textcoords='offset points', va='center', fontsize=10)
    axes[0].set_xscale('log')
    axes[0].set_xticks([15, 50, 250, 1000, 2000], ['15', '50', '250', '1,000', '2,000'])
    axes[0].set_xlabel('Map candidates inspected')
    axes[0].set_ylabel('Source-neighbor recall (%)')
    axes[0].set_ylim(0, 75)
    axes[0].grid(axis='y', alpha=.2)
    axes[0].legend(frameon=False, loc='upper left', fontsize=9)
    axes[1].set_yticks(range(4), ['Original', 'Plain BCE', 'Fixed β', 'Learned β'])
    axes[1].set_ylim(3.6, -.6)
    axes[1].set_xlim(3.8, 7.15)
    axes[1].set_xticks([4, 5, 6, 7])
    axes[1].set_xlabel('Recall within 15 candidates (%)')
    axes[1].grid(axis='x', alpha=.2)
    axes[1].tick_params(axis='y', length=0)
    fig.text(.075, .095, 'Audited point estimates. Final 3D endpoints and the joint family comparison remain pending.\n'
             'The original recipe also differs in loss capping, geometry weights and noise policy. Final test queries remain sealed.',
             fontsize=9, color='#444444', linespacing=1.5)
    for extension in ['png', 'svg']:
        fig.savefig(out / f'normalization-final-2d.{extension}', dpi=160, facecolor='white')
    plt.close(fig)
    learned = records['learned_logit']
    deltas = {}
    for arm in ['native', 'plain_bce', 'fixed_logit']:
        control = records[arm]
        deltas[arm] = {'recall_pp_B15_B250_B2000': [100*(learned['recall'][i]-control['recall'][i]) for i in [0,4,7]],
                       'continuity': learned['continuity']-control['continuity']}
    result = {'status': 'complete', 'created_utc': datetime.now(timezone.utc).isoformat(),
              'input_sha256': bindings, 'code_sha256': sha(Path(__file__)),
              'learned_minus_controls': deltas,
              'scope': 'Audited 2D point estimates only; full registered family and dense supplement pending.',
              'outputs_sha256': {p.name: sha(p) for p in out.glob('normalization-final-2d.*')},
              'final_test_queries_used': False}
    (out / 'complete.json').write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps({'figure': str(out / 'normalization-final-2d.png'), 'deltas': deltas}, indent=2))


if __name__ == '__main__':
    run()
