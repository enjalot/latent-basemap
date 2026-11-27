"""Reviewed report inputs for the complete, audited MONET feedback family."""
import itertools
import time
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from threadpoolctl import threadpool_limits
from hierarchy_common import H, now, read, sha, write
import report_figures_hierarchy_followups as plotting

OUT = H/'report-figures-feedback-sweeps-v1'
STUDY = H/'monet-feedback-sweeps-v1'
CASES = ['graph_two_sweeps', 'whole_two_sweeps', 'graph_block', 'full_unit', 'whole200k']
LABELS = ['Graph cores · 2 × 50', 'Whole 1M · 2 × 50', 'Graph cores · 100', 'Whole 1M · 100', 'Whole control · 200K']
COLORS = ['#793d91', '#24749e', '#b07736', '#4b9b8b', '#8a959e']
EFFECTS = [
    ('coordinated_blocks_vs_restarted_whole', 'Two-sweep cores − restarted whole'),
    ('block_schedule_effect', 'Two-sweep cores − one-sweep cores'),
    ('whole_schedule_effect', 'Restarted whole − one-call whole'),
    ('schedule_by_block_interaction', 'Difference of schedule effects'),
    ('coordinated_blocks_vs_200k', 'Two-sweep cores − 200K whole'),
]


def run():
    tick = time.monotonic(); plotting.OUT = OUT
    intent = read(H/'report-figures-feedback-sweeps-intent-v1.json'); write(OUT/'contract.json', intent)
    for path, digest in intent['input_sha256'].items(): plotting.bind(path, digest)
    # Neither partial regions nor unaudited final scores are used for a figure.
    audited = plotting.wait(H/'monet-feedback-sweeps-audit-v1')
    assert audited['all120metrics_and256regional_draws_reproduced'] and audited['all_gates_reproduced']
    summary = plotting.wait(STUDY); assert summary['family_size'] == 120
    values = {d: {} for d in [2, 3]}
    for d in [2, 3]:
        for w in plotting.WINDOWS:
            values[d][w] = {m: {p: {} for p in plotting.PANELS} for m in plotting.MODES}
            for mode in plotting.MODES:
                for panel in plotting.PANELS:
                    for case in CASES:
                        values[d][w][mode][panel][case] = plotting.array(STUDY/f'{d}d-w{w:02d}'/f'{case}-{mode}-{panel}-recall.f64.npy')
        for mode in plotting.MODES:
            for panel in plotting.PANELS:
                for case in CASES:
                    np.testing.assert_allclose(np.concatenate([values[d][w][mode][panel][case] for w in plotting.WINDOWS]).mean(0), summary['means'][str(d)][mode][panel][case], atol=5e-14, rtol=0)
    deltas = []
    for item in summary['comparisons']:
        deltas.append(np.stack([sum(c*values[item['dimension']][w][item['mode']][item['panel']][name] for name, c in item['coefficients'].items()).mean(0) for w in plotting.WINDOWS]))
    delta = np.concatenate(deltas, axis=1); assert delta.shape == (4, 120)
    np.testing.assert_array_equal(delta, plotting.array(STUDY/'regional-differences.f64.npy'))
    draws = np.array(list(itertools.product(range(4), repeat=4)), np.uint8)
    np.testing.assert_array_equal(draws, plotting.array(STUDY/'bootstrap-draws.u8.npy'))
    boot = delta[draws].mean(1); np.testing.assert_array_equal(boot, plotting.array(STUDY/'bootstrap-exact-regional.f64.npy'))
    intervals = np.quantile(boot, [.025/120, 1-.025/120], axis=0).T
    for i, item in enumerate(summary['comparisons']):
        np.testing.assert_allclose(deltas[i].mean(0), item['difference'], atol=5e-14, rtol=0)
        np.testing.assert_allclose(intervals[3*i:3*i+3], item['family95_intervals'], atol=5e-14, rtol=0)
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10, 'svg.fonttype': 'none'})
    for panel, title in [('regional1m', 'regional 1M source truth'), ('global', 'global source truth')]:
        fig, axes = plt.subplots(2, 2, figsize=(12.3, 8.4), sharex=True, sharey=True)
        for i, mode in enumerate(plotting.MODES):
            for j, d in enumerate([2, 3]):
                ax = axes[i, j]
                for k, (case, label, color) in enumerate(zip(CASES, LABELS, COLORS)):
                    ax.plot([15, 250, 2000], 100*np.asarray(summary['means'][str(d)][mode][panel][case]), 'o', color=color, label=label, linewidth=1.8, linestyle='--' if k in [2, 3] else '-')
                ax.set(xscale='log', xticks=[15, 250, 2000], xticklabels=['15', '250', '2,000'], ylim=(0, 85), title=f"{d}D · {'free' if mode == 'free' else 'references + queries capped'}")
                plotting.style(ax)
                if j == 0: ax.set_ylabel('Source top-15 recovered (%)')
                if i == 1: ax.set_xlabel('Map-neighbor budget B')
        handles, labels = axes[0, 0].get_legend_handles_labels()
        fig.legend(handles, labels, loc='upper center', bbox_to_anchor=(.5, .95), ncol=3, frameon=False, fontsize=9)
        fig.suptitle('MONET feedback sweeps: '+title, y=.995, fontsize=15)
        fig.subplots_adjust(top=.80, bottom=.18, left=.085, right=.98, wspace=.15, hspace=.35)
        fig.text(.085, .04, 'Four fixed 1M regions per dimension; same old development queries, 200N total row-epochs and 100-update insertion.\nBoth two-call arms reset annealing and use the 50-epoch pruning rule; changes do not isolate communication alone.\nDescriptive means; all 120 registered metrics determine screens. Regional views, not one full 103M map. Missing source neighbors earn zero.', fontsize=9, color='#48545c')
        plotting.save(fig, f'monet-feedback-{panel}-recovery')
    fig, axes = plt.subplots(2, 2, figsize=(14, 8.7), sharey=True)
    for i, panel in enumerate(plotting.PANELS):
        for j, d in enumerate([2, 3]):
            ax = axes[i, j]
            for k, (mode, marker, color, label) in enumerate([('free', 'o', '#24749e', 'Free'), ('bothcap', 's', '#793d91', 'References + queries capped')]):
                selected = [next(x for x in summary['comparisons'] if x['dimension'] == d and x['mode'] == mode and x['panel'] == panel and x['effect'] == effect) for effect, _ in EFFECTS]
                means = 100*np.array([x['difference'][0] for x in selected]); ci = 100*np.array([x['family95_intervals'][0] for x in selected])
                ax.errorbar(means, np.arange(5)+(k-.5)*.20, xerr=np.stack([means-ci[:,0], ci[:,1]-means]), fmt=marker, capsize=3, color=color, label=label)
            ax.axvline(0, color='#48545c', linewidth=1)
            ax.set(yticks=np.arange(5), yticklabels=[label for _, label in EFFECTS], ylim=(4.5, -.5), title=f"{d}D · {'1M regional truth' if panel == 'regional1m' else 'global source truth'}", xlabel='Change in B15 (percentage points)')
            plotting.style(ax)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='upper center', bbox_to_anchor=(.62, .94), ncol=2, frameon=False)
    fig.suptitle('MONET: matched sweep and whole-map restart effects', y=.99, fontsize=15)
    fig.subplots_adjust(top=.82, bottom=.20, left=.28, right=.98, wspace=.20, hspace=.40)
    fig.text(.08, .04, 'All 256 resamples of four fixed regions; intervals adjusted across the complete 120-metric family, including broader budgets.\nThe difference of schedule effects is an interaction diagnostic, with no selection gate. Other screens also require at least +1 B15 point,\nbroader/cohort retention and nonnegative B15 in at least three regions. Exposed development only; no protected confirmation is opened.', fontsize=9, color='#48545c')
    plotting.save(fig, 'monet-feedback-paired-effects')
    write(OUT/'figure-data.json', {'study': summary, 'audit': audited})
    write(OUT/'bindings.json', plotting.BINDINGS)
    write(OUT/'summary.json', {'status': 'complete', 'utc': now(), 'seconds_including_queue': time.monotonic()-tick,
          'all_plotted_means_intervals_and256_draws_replayed': True, 'family_size': 120, 'figures': 3,
          'bound_artifacts': len(plotting.BINDINGS), 'bindings_sha256': sha(OUT/'bindings.json'),
          'files': {p.name: sha(p) for p in OUT.iterdir() if p.suffix in ['.png', '.svg'] or p.name == 'figure-data.json'},
          'visual_review': 'pending', 'new_quality_computation_or_confirmation': False, 'production_promotion': False})


if __name__ == '__main__':
    with threadpool_limits(limits=2): run()
