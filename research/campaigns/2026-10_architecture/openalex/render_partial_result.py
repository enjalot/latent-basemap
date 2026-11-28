"""Render the completed fixed-anchor refinement and its unchanged controls."""
from datetime import datetime, timezone
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
from common import ROOT, sha256, write_json

CAMPAIGN = ROOT / 'research/fidelity-20261017'


def run():
    comparison = CAMPAIGN / 'partial-tsne/comparison.json'
    if json.loads(comparison.read_text())['status'] != 'complete':
        raise ValueError('Placement comparison is not complete')
    bindings = {}
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), layout='constrained', sharey=True)
    for dimension, ax in zip([2, 3], axes):
        folders = [
            ('Mode initialization', CAMPAIGN / f'tsne/p100-{dimension}d-s0/i00750/mode30_tau005_nojitter', '#3843a3', '-'),
            ('Fixed-anchor: 50 steps', CAMPAIGN / f'partial-tsne/p100-{dimension}d-s0-i00750/i00050', '#00928a', '-'),
            ('Fixed-anchor: 250 steps', CAMPAIGN / f'partial-tsne/p100-{dimension}d-s0-i00750/i00250', '#cb721b', '-'),
            ('Neural2M at200K updates', CAMPAIGN / f'dose/constant-{dimension}d/u0200000', '#535353', '--')]
        for label, folder, color, style in folders:
            score = json.loads((folder / 'score.json').read_text())
            if score['status'] != 'complete' or score['final_test_queries_used']:
                raise ValueError('Unqualified curve')
            if sha256(folder / 'recall.f64.npy') != score['recall_sha256']:
                raise ValueError('Changed per-query values')
            values = np.load(folder / 'recall.f64.npy')
            np.testing.assert_allclose(values.mean(axis=0), score['recall'], atol=1e-14, rtol=0)
            ax.plot(score['budgets'], score['recall'], marker='o', markersize=4, color=color, linestyle=style, label=label)
            bindings[str(folder / 'score.json')] = sha256(folder / 'score.json')
        ax.set_xscale('log')
        ax.set_xticks([15, 50, 250, 2000], ['15', '50', '250', '2,000'])
        ax.set_xlabel('Nearest map points inspected')
        ax.set_title(f'{dimension}D')
        ax.set_ylim(0, .75)
        ax.yaxis.set_major_formatter(PercentFormatter(1))
        ax.grid(alpha=.2)
        ax.spines[['top', 'right']].set_visible(False)
    axes[0].set_ylabel('Source top-15 recovered')
    axes[1].legend(frameon=False, loc='upper left', fontsize=8)
    fig.suptitle('Fixed-anchor refinement: small wider gains, lower tight recall')
    fig.supxlabel('5K development queries · 250K references · p100 / seed0 / 750-iteration anchors · final test sealed', fontsize=9)
    out = CAMPAIGN / 'partial-tsne'
    for suffix in ['png', 'svg']:
        fig.savefig(out / f'curves.{suffix}', dpi=160)
    plt.close(fig)
    write_json(out / 'figure.json', {'status': 'complete', 'created_utc': datetime.now(timezone.utc).isoformat(),
        'comparison_sha256': sha256(comparison), 'scores_sha256': bindings,
        'code_sha256': sha256(Path(__file__)), 'final_test_queries_used': False,
        'files': {name: sha256(out / name) for name in ['curves.png', 'curves.svg']}})


if __name__ == '__main__':
    run()
