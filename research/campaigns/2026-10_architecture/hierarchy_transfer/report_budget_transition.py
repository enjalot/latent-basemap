"""Export budget tradeoffs, exact context accounting, and transition diagnostics."""
import csv
import os
from pathlib import Path
import time
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from threadpoolctl import threadpool_limits
from common import H, read, write, sha, now, guard


def run():
    tick = time.monotonic()
    out = Path(os.environ['TRANSFER_OUT'])
    intent = read(H/'budget-transition-report-intent-v1.json')
    write(out/'intent.json', intent)
    panels = read(H/'context-budget-decomposition-intent-v1.json')['panels']
    labels = ['MONET / CLIP', 'MONET / DINO', 'OpenAlex / DenseOn', 'Fineweb / Jina',
              'Pile / Jina', 'Wikipedia / MiniLM', 'Paired Fineweb / Jina', 'Paired Fineweb / Qwen']
    records, bindings, contrasts, accounting, transitions = {}, {}, [], [], []
    sizes = {'context-budget-decomposition-v1': 48, 'zoom-transitions-v1': 24}
    for stage in intent['sources']:
        guard()
        root = H/stage
        terminal = read(root/'terminal.json')
        assert terminal['status'] == 'complete' and sha(root/'summary.json') == terminal['summary_sha256']
        bindings[str(root/'terminal.json')] = sha(root/'terminal.json')
        summary = read(root/'summary.json')
        assert len(summary['cases']) == 16
        for item in summary['cases']:
            key = f"{item['name']}-{item['dimension']}d"
            path = root/key/'complete.json'
            assert sha(path) == item['receipt_sha256']
            r = read(path)
            for filename, digest in r['files'].items():
                assert sha(path.parent/filename) == digest
            for filename, digest in r.get('bindings', r.get('input_receipts', {})).items():
                assert sha(Path(filename)) == digest
            inf = r['inference']
            assert inf['bootstrap']['draws'] == 20000 and inf['bootstrap']['family_size'] == sizes[stage]
            assert inf['bootstrap']['independent_scalar_max_error'] < 2e-13
            records[(stage, key)] = r
            bindings[str(path)] = sha(path)
            for c in inf['contrasts']:
                lo, hi = c['conditional_family_adjusted95_interval']
                contrasts.append([stage, r['name'], r['dimension'], c.get('candidate', c.get('pair')), c.get('alpha', ''),
                                  c['control'], c['budget'], 100*c['delta'], 100*lo, 100*hi, sizes[stage]])
            if stage.startswith('context'):
                assert r['all_old_fine_B15_B250_bitexact'] and r['max_decomposition_identity_error'] <= 2e-13
                for label, values in r['decomposition'].items():
                    for bi, b in enumerate(r['budgets']):
                        accounting.append([r['name'], r['dimension'], label, b, 100*values['gained'][bi],
                                           100*values['displaced'][bi], 100*values['extra_budget_share'][bi]])
            else:
                for pair, values in r['pairs'].items():
                    for sample in values['alphas']:
                        for bi, b in enumerate(r['budgets']):
                            transitions.append([r['name'], r['dimension'], pair, sample['alpha'], b,
                                                100*sample['means'][bi], 100*sample['fraction_below_both_endpoints'][bi],
                                                100*sample['mean_negative_part'][bi]])
    exports = [('budget-transition-contrasts.csv', ['study', 'representation', 'dimension', 'candidate_or_pair', 'alpha',
                'control', 'budget', 'delta_pp', 'CI_low_pp', 'CI_high_pp', 'conditional_family_size'], contrasts),
               ('context-gained-displaced.csv', ['representation', 'dimension', 'arm', 'budget', 'gained_truth_pp',
                'displaced_truth_pp', 'extra_share_of_retrieved_budget_percent'], accounting),
               ('transition-samples.csv', ['representation', 'dimension', 'pair', 'alpha', 'budget', 'recall_percent',
                'queries_below_both_endpoints_percent', 'mean_negative_part_pp'], transitions)]
    for filename, header, rows in exports:
        with (out/filename).open('w') as stream:
            writer = csv.writer(stream); writer.writerow(header); writer.writerows(rows)
    with threadpool_limits(limits=2):
        plt.rcParams.update({'font.size': 9, 'axes.spines.top': False, 'axes.spines.right': False})
        for candidate, control in intent['context_panels']:
            fig, axes = plt.subplots(2, 4, figsize=(16, 7), sharex=True, sharey=True)
            for ax, name, label in zip(axes.ravel(), panels, labels):
                for d, color, marker in [(2, '#2271b2', 'o'), (3, '#d55e00', 's')]:
                    r = records[('context-budget-decomposition-v1', f'{name}-{d}d')]
                    cs = [c for c in r['inference']['contrasts'] if c['candidate'] == candidate and c['control'] == control]
                    assert [c['budget'] for c in cs] == r['budgets']
                    means = 100*np.asarray([c['delta'] for c in cs])
                    intervals = 100*np.asarray([c['conditional_family_adjusted95_interval'] for c in cs])
                    ax.plot(r['budgets'], means, color=color, marker=marker, markersize=4, label=f'{d}D')
                    ax.fill_between(r['budgets'], intervals[:, 0], intervals[:, 1], color=color, alpha=.13)
                ax.axhline(0, color='#888888', linewidth=1)
                ax.set_xscale('log', base=2); ax.set_xticks([15, 60, 250, 1000, 2000], ['15', '60', '250', '1K', '2K'])
                ax.set_title(label); ax.grid(alpha=.15)
            axes[0, 0].legend(frameon=False)
            for ax in axes[:, 0]: ax.set_ylabel('Recall change (percentage points)')
            for ax in axes[1]: ax.set_xlabel('Map candidate budget')
            title = 'Targeted extra context versus exclusive local views' if control == 'exclusive' else 'Targeted local views versus the flat250 map'
            fig.suptitle(title, fontsize=15)
            fig.text(.01, .015, 'Fixed budgets; lines connect measured points, not a tested continuous threshold. 20,000 paired resamples; 48-contrast family per representation/dimension.\n'
                     '2,048 query families, 262,144 references; global omitted truth counts as misses. Outcome-informed development analysis, conditional on fixed maps and roles.', fontsize=8)
            fig.tight_layout(rect=(0, .075, 1, .95))
            for suffix in ['png', 'svg']: fig.savefig(out/f'context-target-vs-{control}.{suffix}', dpi=160)
            plt.close(fig)
        fig, axes = plt.subplots(2, 4, figsize=(16, 7), sharex=True, sharey=True)
        for ax, name, label in zip(axes.ravel(), panels, labels):
            for d, color in [(2, '#2271b2'), (3, '#d55e00')]:
                r = records[('context-budget-decomposition-v1', f'{name}-{d}d')]
                values = r['decomposition']['target']
                for metric, style in [('gained', '-'), ('displaced', '--')]:
                    ax.plot(r['budgets'], 100*np.asarray(values[metric]), color=color, linestyle=style, label=f'{d}D {metric}')
            ax.set_xscale('log', base=2); ax.set_xticks([15, 60, 250, 1000, 2000], ['15', '60', '250', '1K', '2K'])
            ax.set_title(label); ax.grid(alpha=.15)
        axes[0, 0].legend(frameon=False, fontsize=8)
        for ax in axes[:, 0]: ax.set_ylabel('Source-neighbor recall (percentage points)')
        for ax in axes[1]: ax.set_xlabel('Map candidate budget')
        fig.suptitle('Extra context recovers new truth and displaces existing truth', fontsize=15)
        fig.text(.01, .015, 'Exact per-query accounting: new recall − exclusive recall = gained extra truth − displaced primary truth. Descriptive means; no extra inferential claims.\n'
                 'Primary reference/query coordinates stay fixed; extra-point placement and competition both contribute. Fractional cutoff ties and global source-15 denominator retained.', fontsize=8)
        fig.tight_layout(rect=(0, .075, 1, .95))
        for suffix in ['png', 'svg']: fig.savefig(out/f'context-gained-displaced.{suffix}', dpi=160)
        plt.close(fig)
        fig, axes = plt.subplots(2, 2, figsize=(13, 9), sharey=True)
        for ai, pair in enumerate(['fine_global_to_medium', 'medium_to_coarse']):
            for bj, budget in enumerate([15, 250]):
                ax = axes[ai, bj]
                for d, offset, color, marker in [(2, -.13, '#2271b2', 'o'), (3, .13, '#d55e00', 's')]:
                    values = []
                    for name in panels:
                        r = records[('zoom-transitions-v1', f'{name}-{d}d')]
                        sample = next(a for a in r['pairs'][pair]['alphas'] if a['alpha'] == .5)
                        values.append(100*sample['fraction_below_both_endpoints'][r['budgets'].index(budget)])
                    ax.scatter(values, np.arange(8)+offset, color=color, marker=marker, label=f'{d}D')
                ax.set_yticks(np.arange(8), labels)
                ax.set_title(f"{'Fine global → medium' if ai == 0 else 'Medium → coarse'}: B{budget}")
                ax.set_xlabel('Queries with midpoint recall below both endpoints (%)')
                ax.grid(axis='x', alpha=.2); ax.set_xlim(left=0)
        axes[0, 0].invert_yaxis(); axes[0, 1].legend(frameon=False)
        fig.suptitle('Average transition scores can hide losses for individual queries', fontsize=15)
        fig.text(.01, .012, 'Descriptive midpoint fractions on 2,048 query families; all tested alpha values and budgets exported in CSV. Training-only similarity aligns the endpoint frames.\n'
                 'The per-query endpoint minimum is a diagnostic oracle, not a deployable policy. This tests global coordinate interpolation, not camera filtering or every alpha.', fontsize=8)
        fig.tight_layout(rect=(0, .075, 1, .95))
        for suffix in ['png', 'svg']: fig.savefig(out/f'transition-midpoint-loss-fractions.{suffix}', dpi=160)
        plt.close(fig)
    write(out/'summary.json', {'status': 'complete', 'utc': now(), 'seconds': time.monotonic()-tick,
                              'case_count': len(records), 'contrast_count': len(contrasts), 'bindings': bindings,
                              'files': {p.name: sha(p) for p in out.iterdir() if p.suffix in ['.csv', '.png', '.svg']},
                              'scope': intent['scope']})


if __name__ == '__main__':
    run()
