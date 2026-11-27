"""Render fixed MONET scale/context comparisons only after independent audits."""
import os
import time
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from threadpoolctl import threadpool_limits
from hierarchy_common import H, checked, guard, now, read, sha, write

OUT = H / 'report-figures-monet-v2'
SCALE = H / 'monet-scale-scores1m-v1'
HALO = H / 'monet-halo-scores-v2'
WINDOWS = [0, 4, 8, 12]
BUDGETS = [15, 250, 2000]
BINDINGS = {}


def check():
    guard(float(os.environ['HIERARCHY_STUDY_DEADLINE']))


def bound_summary(folder):
    terminal = read(folder / 'terminal.json')
    assert terminal['status'] == 'complete'
    checked(folder / 'summary.json', terminal['summary_sha256'])
    BINDINGS[str(folder / 'summary.json')] = terminal['summary_sha256']
    return read(folder / 'summary.json')


def load_scores(folder, receipt, name):
    path = folder / name
    checked(path, receipt['files'][name])
    BINDINGS[str(path)] = receipt['files'][name]
    return np.load(path)


def style(ax):
    ax.spines[['top', 'right']].set_visible(False)
    ax.grid(axis='y', alpha=.18)
    ax.set_axisbelow(True)


def save(fig, name):
    fig.savefig(OUT / f'{name}.png', dpi=150, facecolor='white')
    fig.savefig(OUT / f'{name}.svg', facecolor='white')
    plt.close(fig)


def run():
    queued = time.monotonic()
    plan = read(H / 'report-figures-monet-intent-v2.json')
    write(OUT / 'contract.json', plan)
    for name in ['monet-scale-score1m-audit-v1', 'monet-halo-score-audit-v2']:
        folder = H / name
        while not (folder / 'terminal.json').exists():
            check()
            time.sleep(5)
        bound_summary(folder)
    active = time.monotonic()
    for path, digest in plan['input_sha256'].items():
        checked(path, digest)
        BINDINGS[path] = digest
    scale = bound_summary(SCALE)
    halo = bound_summary(HALO)
    assert scale['family_size'] == 396 and halo['comparison_metrics'] == 96
    means, coverage = {}, {}
    # Recreate every plotted scale mean from all four saved query-score blocks.
    for dimension in ['2', '3']:
        d = int(dimension)
        receipts = {w: read(SCALE / f'{d}d-w{w:02d}/complete.json') for w in WINDOWS}
        for w, receipt in receipts.items():
            expected = next(x for x in scale['regions'] if x['dimension'] == d and x['window'] == w)
            assert receipt == expected
        means[dimension] = {}
        coverage[dimension] = {}
        for population in ['48k', '200k', '1m']:
            arrays = [load_scores(SCALE / f'{d}d-w{w:02d}', receipts[w], f'{population}-global-source-coverage.f64.npy') for w in WINDOWS]
            assert all(x.shape == (16,) for x in arrays)
            coverage[dimension][population] = float(np.concatenate(arrays).mean())
        for mode, panels in scale['means'][dimension].items():
            means[dimension][mode] = {}
            for panel, cases in panels.items():
                means[dimension][mode][panel] = {}
                for case, expected in cases.items():
                    arrays = [load_scores(SCALE / f'{d}d-w{w:02d}', receipts[w], f'{case}-{mode}-{panel}-recall.f64.npy') for w in WINDOWS]
                    assert all(x.shape == (128 if panel == 'regional1m' else 16, 3) for x in arrays)
                    mean = np.concatenate(arrays).mean(0)
                    np.testing.assert_allclose(mean, expected, atol=1e-14, rtol=0)
                    means[dimension][mode][panel][case] = mean.tolist()
    halo_means = {}
    for region in halo['regions']:
        d = region['dimension']
        folder = HALO / f'{d}d-w00'
        assert read(folder / 'complete.json') == region
        halo_means[str(d)] = {}
        for mode, panels in region['means'].items():
            halo_means[str(d)][mode] = {}
            for panel, cases in panels.items():
                halo_means[str(d)][mode][panel] = {}
                for case, expected in cases.items():
                    origin = folder if case in ['geometry', 'sourcegraph', 'fullcontext16'] else SCALE / f'{d}d-w00'
                    receipt = region if origin == folder else read(origin / 'complete.json')
                    values = load_scores(origin, receipt, f'{case}-{mode}-{panel}-recall.f64.npy')
                    assert values.shape == (128 if panel == 'regional1m' else 16, 3)
                    np.testing.assert_allclose(values.mean(0), expected, atol=1e-14, rtol=0)
                    halo_means[str(d)][mode][panel][case] = values.mean(0).tolist()
    plt.rcParams.update({'font.size': 10, 'font.family': 'DejaVu Sans', 'svg.fonttype': 'none'})
    colors = ['#89949d', '#24749e', '#6b3990', '#bd702b']
    cases = ['oldwhole100', 'whole200k', 'full_unit', 'block_full_unit']
    labels = ['48K whole continuation', '200K whole continuation', '1M whole continuation', '1M four-block continuation']
    fig, axes = plt.subplots(2, 2, figsize=(12.4, 10), sharey=True)
    for row, d in enumerate(['2', '3']):
        for col, mode in enumerate(['capped', 'free']):
            ax = axes[row, col]
            for case, label, color in zip(cases, labels, colors):
                ax.plot(BUDGETS, np.asarray(means[d][mode]['global'][case])*100,
                        marker='o', linewidth=2, color=color, label=label)
            ax.axhline(coverage[d]['1m']*100, color='#6b3990', alpha=.5, linestyle=':',
                       label='1M source-neighbor coverage')
            ax.set(xscale='log', xticks=BUDGETS, xticklabels=['15', '250', '2,000'],
                   ylim=(0, 100), xlabel='Map-neighbor budget B',
                   title=f'{d}D · {"radius-5 query cap" if mode == "capped" else "free regional view"}')
            style(ax)
        axes[row, 0].set_ylabel('Global source top-15 recovered (%)')
    fig.suptitle('MONET: context size and matched whole/block updates', y=.985, fontsize=15)
    handles, names = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, names, loc='upper center', bbox_to_anchor=(.5, .945), ncol=3, frameon=False, fontsize=9)
    fig.subplots_adjust(top=.83, bottom=.17, left=.08, right=.98, hspace=.35, wspace=.13)
    fig.text(.08, .05, '64 fixed global-source probes per dimension (16 in each of four regions), against 101,076,700 eligible references.\nMissing source neighbors count as zero; curves are means, not corpus-wide estimates. Context sizes cost different total work.\nThe 1M whole/block pair shares a parent and a 200N updated-row budget. Free views are not one bounded global map.', fontsize=9, color='#48545c')
    save(fig, 'monet-1m-context-and-blocks')

    selected = []
    effect_specs = [('block', 'Block − whole'), ('local_minus_full_range', 'Local − full negative range'),
                    ('corrected_minus_unit_strength', 'Corrected − unit strength'),
                    ('range_strength_interaction', 'Range × strength interaction')]
    fig, axes = plt.subplots(2, 2, figsize=(15.2, 11.2), sharex=True, sharey=True)
    ylabels = [f'{label}: B{budget}' for _, label in effect_specs for budget in BUDGETS]
    for row, d in enumerate([2, 3]):
        for col, mode in enumerate(['capped', 'free']):
            comparisons = []
            for key, label in effect_specs:
                matches = [r for r in scale['comparisons'] if r['dimension'] == d and r['mode'] == mode
                           and r['panel'] == 'global' and
                           ((key == 'block' and r.get('candidate') == 'block_full_unit' and r.get('control') == 'full_unit')
                            or r.get('effect') == key)]
                assert len(matches) == 1
                comparisons.append(matches[0])
            selected.extend(comparisons)
            delta = 100*np.concatenate([np.asarray(r['difference']) for r in comparisons])
            intervals = 100*np.concatenate([np.asarray(r['family95_intervals']) for r in comparisons])
            assert np.all(intervals[:, 0] <= delta) and np.all(delta <= intervals[:, 1])
            ax = axes[row, col]
            ax.errorbar(delta, np.arange(len(delta)), xerr=np.stack([delta-intervals[:,0],intervals[:,1]-delta]),
                        fmt='o', color=colors[2 if d == 3 else 1], capsize=3, markersize=4)
            ax.axvline(0, color='#48545c', linewidth=1)
            for boundary in [2.5, 5.5, 8.5]: ax.axhline(boundary, color='#bbbbbb', linewidth=.6)
            ax.set(yticks=np.arange(12), yticklabels=ylabels, title=f'{d}D · {mode}',
                   xlabel='Change in global recovery (percentage points)')
            style(ax)
    axes[0, 0].invert_yaxis()
    fig.suptitle('MONET 1M: isolate optimizer settings from splitting into children', y=.985, fontsize=15)
    fig.subplots_adjust(top=.91, bottom=.18, left=.285, right=.98, hspace=.3, wspace=.12)
    fig.text(.285, .045, 'Intervals use the registered 396-metric family across both panels and dimensions; all 4⁴ regional resamples are enumerated.\nOnly four fixed regions per dimension: this is a pilot, not a population guarantee. All continuation effects share the same parent.\nEach negative-range/strength main effect averages over the other setting. Interaction is the difference of those differences.', fontsize=9, color='#48545c')
    save(fig, 'monet-1m-optimizer-and-block-effects')

    halo_cases = ['geometry', 'sourcegraph', 'fullcontext16', 'full_unit']
    halo_labels = ['16 cores, geometric halos (200K)', '16 cores, source-graph halos (200K)',
                   '16 cores, full 1M context', 'Whole-region continuation (1M)']
    for mode in ['capped', 'free']:
        fig, axes = plt.subplots(2, 2, figsize=(12.4, 10), sharey=True)
        for row, d in enumerate(['2', '3']):
            for col, panel in enumerate(['regional1m', 'global']):
                ax = axes[row, col]
                for case, label, color in zip(halo_cases, halo_labels, colors):
                    ax.plot(BUDGETS, 100*np.asarray(halo_means[d][mode][panel][case]),
                            marker='o', color=color, linewidth=2, label=label)
                ax.set(xscale='log', xticks=BUDGETS, xticklabels=['15', '250', '2,000'], ylim=(0,100),
                       xlabel='Map-neighbor budget B', title=f'{d}D · {"1M regional truth, 128 queries" if panel == "regional1m" else "global truth, 16 probes"}')
                style(ax)
            axes[row,0].set_ylabel('Source top-15 recovered (%)')
        fig.suptitle(f'MONET graph halos: {"radius-5 query cap" if mode == "capped" else "free regional views"}', y=.985, fontsize=15)
        handles, names = axes[0,0].get_legend_handles_labels()
        fig.legend(handles, names, loc='upper center', bbox_to_anchor=(.5,.945), ncol=2, frameon=False, fontsize=9)
        fig.subplots_adjust(top=.82,bottom=.17,left=.08,right=.98,hspace=.35,wspace=.13)
        fig.text(.08,.04,'One fixed parent per dimension; descriptive means only, with no confidence interval or population claim.\nAll maps use the same full-1M unseen insertion and 200N updated-row budget. The three 16-core arms share their core identities.\nThis isolates fitting context, not query routing. Global truth uses 101,076,700 references. Cohorts below the fixed minimum\nare unassessable; missing cohort retention cannot pass the follow-up gate.',fontsize=9,color='#48545c')
        save(fig, f'monet-halo-context-{mode}')
    write(OUT/'plot-data.json', {'scale_means':means,'global_source_coverage':coverage,
                               'effect_comparisons':selected,'halo_means':halo_means})
    write(OUT/'input-bindings.json',BINDINGS)
    write(OUT/'summary.json',{'status':'complete','utc':now(),'seconds_including_queue':time.monotonic()-queued,
          'active_seconds':time.monotonic()-active,'figures':4,'all_plotted_means_reproduced_from_saved_scores':True,
          'independent_scale_and_halo_audits_required':True,'visual_review_pending':True,
          'plot_data_sha256':sha(OUT/'plot-data.json'),'input_bindings_sha256':sha(OUT/'input-bindings.json'),
          'files':{p.name:sha(p) for pattern in ['*.png','*.svg'] for p in sorted(OUT.glob(pattern))},
          'production_promotion':False,'scope':'Fixed comparisons; no new fit, quality selection or confirmation queries.'})


if __name__ == '__main__':
    with threadpool_limits(limits=2):
        run()
