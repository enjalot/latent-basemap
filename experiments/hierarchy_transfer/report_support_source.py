"""Render all fixed source-support descriptors without map-quality selection."""
import os
from pathlib import Path
import time
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from threadpoolctl import threadpool_limits
from common import H, read, write, sha, now
from report_metric import LABELS


def run():
    start = time.monotonic()
    out = Path(os.environ['TRANSFER_OUT'])
    intent = read(H/'support-bridge-intent-v1.json')
    write(out/'intent.json', intent)
    root = H/'support-bridge-source-v1'
    terminal = read(root/'terminal.json')
    assert terminal['status'] == 'complete' and terminal['summary_sha256'] == sha(root/'summary.json')
    source = read(root/'summary.json')
    expected = {r['name']: r['receipt_sha256'] for r in source['cases']}
    assert set(expected) == set(intent['panels']) and len(expected) == 8
    arrays = {n: [] for n in [65536, 262144]}
    bindings = {str(root/'terminal.json'): sha(root/'terminal.json')}
    for name in intent['panels']:
        p = root/name
        assert sha(p/'complete.json') == expected[name]
        r = read(p/'complete.json')
        for size in [65536, 262144]:
            path = p/str(size)/'complete.json'
            assert sha(path) == r['support_receipts'][str(size)]
            v = read(path)
            arrays[size].append([sum(v['radius_bin_means'][:2]), sum(v['category_means'][:2])])
            bindings[str(path)] = sha(path)
    arrays = {size: np.array(values)*100 for size, values in arrays.items()}
    plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False})
    fig, axes = plt.subplots(1, 2, figsize=(14, 7), sharey=True)
    for j, ax in enumerate(axes):
        for i in range(8):
            ax.annotate('', (arrays[262144][i, j], i), (arrays[65536][i, j], i),
                        arrowprops={'arrowstyle': '->', 'color': '#999999', 'lw': 1.5, 'shrinkA': 5, 'shrinkB': 5})
        ax.plot(arrays[65536][:, j], np.arange(8), 'o', color='#2271b2', label='65,536 training points')
        ax.plot(arrays[262144][:, j], np.arange(8), 's', color='#d55e00', label='262,144 training points')
        ax.set_yticks(np.arange(8), LABELS)
        ax.grid(axis='x', alpha=.2)
        ax.set_xlim(55, 100)
        ax.set_xlabel('Source15 truth mass (%)')
    axes[0].invert_yaxis()
    axes[0].set_title('Both nearest training points closer\nthan the true query–reference pair')
    axes[1].set_title('Query and true reference share\nat least one top-15 training neighbor')
    axes[1].legend(loc='lower left', frameon=False)
    fig.suptitle('Denser training improves distance coverage while shared-neighbor overlap falls', fontsize=14)
    fig.text(.01, .015, 'Same 2,048 query families and 262,144 references at both support sizes; original cosine source15 truth with complete tie mass.\n'
             'Left: max(query/support distance, reference/support distance) < query/reference distance. Right: fixed stored top-15 support lists.\n'
             'All eight representations shown; five corpus families. These are source-space descriptors, not map-recall bounds or causal architecture effects.', fontsize=8)
    fig.tight_layout(rect=(0, .10, 1, .94))
    fig.savefig(out/'source-support-coverage-vs-overlap.png', dpi=160)
    fig.savefig(out/'source-support-coverage-vs-overlap.svg')
    plt.close(fig)
    write(out/'summary.json', {'status': 'complete', 'utc': now(), 'seconds': time.monotonic()-start,
          'panels': intent['panels'], 'column_labels': ['both_support_radii_below_source_edge', 'any_top15_support_overlap'],
          'source_mass_percent': {str(k): v.tolist() for k, v in arrays.items()}, 'bindings': bindings,
          'files': {p.name: sha(p) for p in out.iterdir() if p.suffix in ['.png', '.svg']},
          'no_new_inference_or_map_quality': True, 'scope': 'All predefined source descriptors, visualized after their complete sweep.'})


if __name__ == '__main__':
    with threadpool_limits(limits=2):
        run()
