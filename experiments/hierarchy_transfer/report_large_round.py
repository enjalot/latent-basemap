"""Audited export of the completed larger-support comparison."""
import csv
import os
from pathlib import Path
import time
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from threadpoolctl import threadpool_limits
from common import H, read, write, sha, now


def run():
    tick = time.monotonic()
    out = Path(os.environ['TRANSFER_OUT'])
    root = H/'large-inference-v1'
    terminal = read(root/'terminal.json')
    assert terminal['status'] == 'complete' and sha(root/'summary.json') == terminal['summary_sha256']
    panels = read(H/'large-evaluation-intent-v1.json')['panels']
    labels = ['MONET / CLIP', 'MONET / DINO', 'OpenAlex / DenseOn', 'Fineweb / Jina',
              'Pile / Jina', 'Wikipedia / MiniLM', 'Paired Fineweb / Jina', 'Paired Fineweb / Qwen']
    records, rows, bindings = {}, [], {}
    for item in read(root/'summary.json')['cases']:
        name, d = item['name'], item['dimension']
        key = f'{name}-{d}d'
        path = root/key/'complete.json'
        assert sha(path) == item['receipt_sha256']
        r = read(path)
        assert r['inference']['draws'] == 20000 and r['inference']['metrics_in_family'] == 36
        assert r['inference']['independent_scalar_max_error'] < 2e-13
        for filename, digest in r['files'].items():
            assert sha(path.parent/filename) == digest
        for filename, digest in r['score_bindings'].items():
            assert sha(Path(filename)) == digest
        ev = H/'large-evaluation-v1'/key/'complete.json'
        assert sha(ev) == r['case_receipt_sha256']
        er = read(ev)
        assert max(x['independent_distance_witnesses']['max_recall_difference'] for x in er['maps'].values()) <= 1e-13
        assert er['three_level_training_row_epochs'] == 262.5*262144
        assert er['flat_control_row_epochs'] == 263*262144
        records[key] = r['contrasts']
        bindings[str(path)] = sha(path)
        for c in r['contrasts']:
            lo, hi = c['conditional_family_adjusted95_percentile_interval']
            rows.append([name, d, c['candidate'], c['control'], c['budget'], 100*c['candidate_mean'],
                         100*c['control_mean'], 100*c['delta'], 100*lo, 100*hi])
    assert len(records) == 16
    with (out/'large-fixed-policies.csv').open('w') as f:
        writer = csv.writer(f)
        writer.writerow(['representation', 'dimension', 'candidate', 'control', 'map_budget',
                         'candidate_percent', 'control_percent', 'delta_pp', 'CI_low_pp', 'CI_high_pp'])
        writer.writerows(rows)
    selected = [('fine_coarse', 15, 'B15: fine views trained from 65K support'),
                ('three_levels', 250, 'B250: middle map trained on 65K support'),
                ('fine_coarse', 250, 'B250: use the 262K coarse map'),
                ('fine_coarse', 2000, 'B2,000: use the 262K coarse map')]
    summaries = []
    with threadpool_limits(limits=2):
        plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False})
        fig, axes = plt.subplots(2, 2, figsize=(14, 10), sharey=True)
        for ax, (candidate, budget, title) in zip(axes.ravel(), selected):
            contrasts = []
            for d, offset, color, marker in [(2, -.13, '#2271b2', 'o'), (3, .13, '#d55e00', 's')]:
                xs, lows, highs = [], [], []
                for name in panels:
                    c = next(c for c in records[f'{name}-{d}d'] if c['candidate'] == candidate and c['control'] == 'flat263-long' and c['budget'] == budget)
                    lo, hi = c['conditional_family_adjusted95_percentile_interval']
                    xs.append(100*c['delta']); lows.append(100*(c['delta']-lo)); highs.append(100*(hi-c['delta']))
                    contrasts.append(c)
                ax.errorbar(xs, np.arange(8)+offset, xerr=np.asarray([lows, highs]), fmt=marker,
                            color=color, capsize=3, markersize=5, label=f'{d}D')
            ax.axvline(0, color='#888888', linewidth=1)
            ax.set_title(title)
            ax.set_xlabel('Hierarchy minus continuous flat263 (percentage points)')
            ax.grid(axis='x', alpha=.2)
            ax.set_yticks(np.arange(8), labels)
            summaries.append({'candidate': candidate, 'control': 'flat263-long', 'budget': budget,
                              'negative_mean_cases': sum(c['delta'] < -2e-13 for c in contrasts),
                              'negative_upper_interval_cases': sum(c['conditional_family_adjusted95_percentile_interval'][1] < -2e-13 for c in contrasts),
                              'positive_lower_interval_cases': sum(c['conditional_family_adjusted95_percentile_interval'][0] > 2e-13 for c in contrasts), 'cases': 16})
        axes[0, 0].invert_yaxis()
        axes[1, 1].legend(loc='lower left', frameon=False)
        fig.suptitle('Hierarchy versus a 262K flat map at matched total row-epochs', fontsize=15)
        fig.text(.01, .014, 'Hierarchy: 65K fine/middle support + 262K coarse support, 262.5N total; flat: 262K support, 263N continuous training (N=262,144).\n'
                 'Top-15 source recall; 2,048 query families, 262,144 references. 20,000 paired resamples; 36-contrast family per representation/dimension.\n'
                 'Fixed maps and reference panel; development evidence. Paired models share corpus identities. Intervals crossing zero do not establish equivalence.', fontsize=8)
        fig.tight_layout(rect=(0, .075, 1, .95))
        fig.savefig(out/'large-fixed-policies.png', dpi=160)
        fig.savefig(out/'large-fixed-policies.svg')
        plt.close(fig)
    write(out/'summary.json', {'status': 'complete', 'utc': now(), 'seconds': time.monotonic()-tick,
                              'figure_panels': summaries, 'bindings': bindings, 'source_terminal_sha256': sha(root/'terminal.json'),
                              'files': {p.name: sha(p) for p in out.iterdir() if p.suffix in ['.csv', '.png', '.svg']},
                              'scope': 'Export of fixed comparisons; no new policy selection or campaign-wide inference.'})


if __name__ == '__main__':
    run()
