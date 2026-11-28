"""Clarify that training panels use actual fitted coordinates, without affine transfer."""
from pathlib import Path
import hashlib
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

S = Path('/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/window-anchor-diagnostic-v2')
OUT = S / 'figures-v2'
assert not OUT.exists()
OUT.mkdir()
raw = (S / 'summary.json').read_bytes()
summary = json.loads(raw)
records = summary['records']
budgets = [15, 30, 50, 100, 250, 500, 1000, 2000, 16000]
colors = {'native': '#666666', 'refined': '#137a8b', 'window': '#c56b24'}
fig, axes = plt.subplots(2, 2, figsize=(12, 8), sharex=True, sharey=True)
for d in [2, 3]:
    for col, group in enumerate(['training', 'unseen']):
        labels = ({'native': 'Direct native300K', 'refined': 'Actual short t-SNE anchors', 'window': 'Actual stitched window anchors'}
                  if group == 'training' else
                  {'native': 'Direct native300K', 'refined': 'Short t-SNE + affine placement', 'window': 'Window + affine placement'})
        ax = axes[d - 2, col]
        for kind, label in labels.items():
            values = np.asarray(records[f'{kind}-{d}d'][group + '_recall'])
            assert values.shape == (len(budgets),)
            ax.plot(budgets, values * 100, 'o-', color=colors[kind], label=label, markersize=4)
        ax.set(xscale='log', ylim=(0, 100), title=f'{d}D · {group} queries (512)',
               xlabel='Map candidates inspected', ylabel='Source top-15 recovered (%)')
        ax.set_xticks([15, 250, 2000, 16000], ['15', '250', '2,000', '16,000'])
        ax.grid(alpha=.2)
        ax.legend(fontsize=8, loc='upper left')
fig.suptitle('Existing layouts on the same 1,999,488 training references')
fig.text(.5, .02, 'Training queries participated in fitting; query groups differ. Descriptive, not independent test evidence.',
         ha='center', fontsize=9)
fig.tight_layout(rect=(0, .05, 1, .96))
for ext in ['png', 'svg']:
    fig.savefig(OUT / f'anchor-unseen-recovery.{ext}', dpi=160)
plt.close(fig)
assert (S / 'summary.json').read_bytes() == raw
(OUT / 'provenance.json').write_text(json.dumps({'status': 'complete',
    'summary_sha256': hashlib.sha256(raw).hexdigest(),
    'renderer_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    'change': 'Training legend names actual anchor coordinates; affine placement labels apply only to unseen panels.',
    'data_changed': False}, indent=2) + '\n')
