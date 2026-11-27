"""Export the completed, fixed zoom contrasts without selecting a new policy."""
import csv
import os
from pathlib import Path
import time
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from threadpoolctl import threadpool_limits
from common import H, guard, read, write, sha, now


def run():
    tick = time.monotonic()
    out = Path(os.environ['TRANSFER_OUT'])
    root = H/'zoom-inference-v1'
    terminal = read(root/'terminal.json')
    assert terminal['status'] == 'complete'
    assert sha(root/'summary.json') == terminal['summary_sha256']
    summary = read(root/'summary.json')
    panels = read(H/'zoom-evaluation-intent-v1.json')['panels']
    labels = ['MONET / CLIP', 'MONET / DINO', 'OpenAlex / DenseOn', 'Fineweb / Jina',
              'Pile / Jina', 'Wikipedia / MiniLM', 'Paired Fineweb / Jina', 'Paired Fineweb / Qwen']
    records, rows, bindings = {}, [], {}
    for item in summary['cases']:
        guard()
        name, d = item['name'], item['dimension']
        key = f'{name}-{d}d'
        path = root/key/'complete.json'
        assert sha(path) == item['receipt_sha256']
        r = read(path)
        assert r['inference']['draws'] == 20000 and r['inference']['metrics_in_family'] == 16
        assert r['inference']['independent_scalar_max_error'] < 2e-13
        for filename, digest in r['files'].items():
            assert sha(path.parent/filename) == digest
        for filename, digest in r['score_bindings'].items():
            assert sha(Path(filename)) == digest
        assert sha(H/'zoom-evaluation-v1'/key/'complete.json') == r['case_receipt_sha256']
        zr = read(H/'zoom-evaluation-v1'/key/'complete.json')
        assert max(w['map_witness'].get('max_recall_difference', 0) for w in zr['windows']) <= 1e-13
        selected = [x for x in r['contrasts'] if x['candidate'] == 'fine15' and x['control'] == 'whole250']
        assert [x['budget'] for x in selected] == [15, 250, 2000, 16000]
        boundary = r['cohorts']['boundary']['groups']
        records[key] = {'name': name, 'dimension': d, 'contrasts': selected,
                        'route_coverage': zr['mean_source_route_coverage'],
                        'boundary_B15_delta': {k: {'queries': v['queries'], 'delta': v['delta_means'][0]}
                                               for k, v in boundary.items()},
                        'unassessable_cohorts': {k: v['unassessable_groups'] for k, v in r['cohorts'].items()},
                        'source_geometry_associations': r['descriptor_associations']}
        bindings[str(path)] = sha(path)
        for x in selected:
            lo, hi = x['conditional_family_adjusted95_percentile_interval']
            rows.append([name, d, x['budget'], 100*x['candidate_mean'], 100*x['control_mean'],
                         100*x['delta'], 100*lo, 100*hi])
    assert len(records) == 16
    with (out/'zoom-fixed-policy.csv').open('w') as f:
        writer = csv.writer(f)
        writer.writerow(['representation', 'dimension', 'budget', 'candidate_percent', 'control_percent', 'delta_pp', 'CI_low_pp', 'CI_high_pp'])
        writer.writerows(rows)
    paired = H/'paired-spaces-v1'
    pt = read(paired/'terminal.json')
    assert pt['status'] == 'complete' and sha(paired/'summary.json') == pt['summary_sha256']
    pairs = read(paired/'summary.json')['pairs']
    with threadpool_limits(limits=2):
        plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False})
        fig, axes = plt.subplots(1, 2, figsize=(12, 6.2), sharey=True)
        for axis, budget in zip(axes, [15, 2000]):
            for d, offset, color, marker in [(2, -.13, '#2271b2', 'o'), (3, .13, '#d55e00', 's')]:
                xs, low, high = [], [], []
                for name in panels:
                    x = next(x for x in records[f'{name}-{d}d']['contrasts'] if x['budget'] == budget)
                    a, b = x['conditional_family_adjusted95_percentile_interval']
                    xs.append(100*x['delta']); low.append(100*(x['delta']-a)); high.append(100*(b-x['delta']))
                axis.errorbar(xs, np.arange(8)+offset, xerr=np.asarray([low, high]),
                              fmt=marker, color=color, capsize=3, markersize=5, label=f'{d}D')
            axis.axvline(0, color='#888888', linewidth=1)
            axis.set_title(f'Top-15 source recall within {budget:,} map candidates')
            axis.set_xlabel('Fine-view / parent policy minus flat map (percentage points)')
            axis.grid(axis='x', alpha=.2)
        axes[0].set_yticks(np.arange(8), labels)
        axes[0].invert_yaxis()
        axes[1].legend(loc='lower left', frameon=False)
        fig.suptitle('Local zoom gains transfer; the parent level loses broader fidelity', fontsize=14)
        fig.text(.01, .018, '65,536 training rows; equal 250N row-epoch budgets. 2,048 query families, 262,144 references.\n'
                 'Intervals: 20,000 paired resamples; 16-contrast family per representation/dimension. Fixed maps and reference panel; development evidence.', fontsize=8)
        fig.tight_layout(rect=(0, .07, 1, .94))
        fig.savefig(out/'zoom-fixed-policy.png', dpi=170)
        fig.savefig(out/'zoom-fixed-policy.svg')
        plt.close(fig)
    signs = {}
    for budget in [15, 250, 2000, 16000]:
        selected = [next(x for x in r['contrasts'] if x['budget'] == budget) for r in records.values()]
        signs[str(budget)] = {'positive_lower_bound': sum(x['conditional_family_adjusted95_percentile_interval'][0] > 0 for x in selected),
                             'negative_upper_bound': sum(x['conditional_family_adjusted95_percentile_interval'][1] < 0 for x in selected),
                             'case_count': 16}
    write(out/'summary.json', {'status': 'complete', 'utc': now(), 'seconds': time.monotonic()-tick,
          'cases': records, 'descriptive_interval_sign_counts': signs,
          'paired_model_source_overlap': [{'representations': p['representations'], 'query_truth': p['query_truth'], 'graphs': p['graphs']} for p in pairs],
          'bindings': bindings, 'source_terminal_sha256': sha(root/'terminal.json'),
          'paired_summary_sha256': sha(paired/'summary.json'),
          'files': {p.name: sha(p) for p in out.iterdir() if p.suffix in ['.csv', '.png', '.svg']},
          'scope': 'Registered policy only. Model pairs share corpus identities and are not independent datasets. Sign counts have no campaign-wide simultaneous inference. Original final roles remain sealed.'})


if __name__ == '__main__':
    run()
