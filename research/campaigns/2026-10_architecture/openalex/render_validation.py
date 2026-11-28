"""Static preview and measured neighborhood recall for the initial 2M maps."""
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
from matplotlib.ticker import PercentFormatter
import numpy as np

from common import ROOT
from score_validation import load_endpoint


def render(root=ROOT):
    endpoints = ['provider', 'uniform-2000000-2d', 'uniform-2000000-3d']
    labels = ['Supplied 2D atlas', 'Our 2D · trained on 2M', 'Our 3D · trained on 2M']
    comparison = json.loads((root / 'validation/comparisons/baseline-2m.json').read_text())
    fig = plt.figure(figsize=(14, 8), facecolor='white', layout='constrained')
    gs = fig.add_gridspec(2, 3, height_ratios=[1.4, 1])
    fig.suptitle('OpenAlex DenseOn — first map comparison', fontsize=19, fontweight='bold')
    for i, endpoint in enumerate(endpoints):
        points, _ = load_endpoint(root, endpoint)
        ref = points[:250000]
        ax = fig.add_subplot(gs[0, i], projection='3d' if i == 2 else None)
        if i < 2:
            ax.hist2d(ref[:, 0], ref[:, 1], bins=400, norm=LogNorm(), cmap='magma')
            ax.set_aspect('equal')
            ax.set_xticks([])
            ax.set_yticks([])
            ax.set_xlabel('250,000 reference points; log-density')
        else:
            selected = np.random.default_rng(20261015).choice(len(ref), 25000, replace=False)
            ax.scatter(*ref[selected].T, s=.35, alpha=.18, c='#5636a3', rasterized=True)
            ax.set_box_aspect(np.ptp(ref, axis=0))
            ax.set_xticks([])
            ax.set_yticks([])
            ax.set_zticks([])
            ax.set_xlabel('25,000-point visual subsample')
        ax.set_title(labels[i], fontsize=13)
    ax = fig.add_subplot(gs[1, :])
    colors = ['#d48428', '#238c7e', '#7454bb']
    x = np.arange(2)
    for i, endpoint in enumerate(endpoints):
        bars = ax.bar(x + (i - 1) * .23, comparison['scores'][endpoint], width=.22, color=colors[i], label=labels[i])
        ax.bar_label(bars, labels=[f'{v:.1%}' for v in comparison['scores'][endpoint]], padding=4)
    ax.set_xticks(x, ['250 nearest map points', '2,000 nearest map points'])
    ax.set_ylim(0, .82)
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.set_ylabel('Source top-15 neighbors recovered')
    ax.legend(loc='upper left', frameon=False, ncol=3)
    ax.spines[['top', 'right']].set_visible(False)
    ax.set_title('5,000 fixed validation queries · 250,000 common references · float32 coordinates', fontsize=12)
    fig.supxlabel('Provider fitting membership is unknown. This is not full-125M retrieval or a final test result.', fontsize=10)
    output = root / 'validation/baseline-2m.png'
    fig.savefig(output, dpi=160)
    plt.close(fig)
    print(output)


if __name__ == '__main__':
    render()
