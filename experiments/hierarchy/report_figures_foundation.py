"""Render already audited OpenAlex confirmation and MONET coverage evidence."""
import os
import time

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from threadpoolctl import threadpool_limits

from hierarchy_common import H, C, checked, guard, now, read, sha, write

OUT = H / 'report-figures-foundation-v1'
OA = H / 'openalex-confirmation-scores-v1'
RADIUS = H / 'monet-global-radius-v1'


def check():
    guard(float(os.environ['HIERARCHY_STUDY_DEADLINE']))


def save(fig, name):
    check()
    for suffix in ['png', 'svg']:
        fig.savefig(OUT / f'{name}.{suffix}', dpi=170, facecolor='white')
    plt.close(fig)


def style(ax):
    ax.spines[['top', 'right']].set_visible(False)
    ax.grid(axis='y', color='#e3e8ec', linewidth=.7)
    ax.set_axisbelow(True)


def run():
    start = time.monotonic()
    plan = read(H / 'report-figures-foundation-intent-v1.json')
    write(OUT / 'contract.json', plan)
    for path, digest in plan['input_sha256'].items():
        check()
        checked(path, digest)
    oa = read(OA / 'summary.json')
    audit = read(H / 'openalex-confirmation-audit-v1/summary.json')
    assert audit['all_gates_reproduced'] and audit['confirmation_screen_passed']
    assert audit['score_summary_sha256'] == sha(OA / 'summary.json')
    values = {}
    bindings = dict(plan['input_sha256'])
    for case in oa['means']:
        folder = OA / 'scores' / case
        receipt = read(folder / 'complete.json')
        checked(folder / 'values.f64.npy', receipt['values_sha256'])
        values[case] = np.load(folder / 'values.f64.npy')
        assert values[case].shape == (5000, 9)
        np.testing.assert_allclose(values[case].mean(0), oa['means'][case], atol=5e-14, rtol=0)
        bindings[str(folder / 'complete.json')] = sha(folder / 'complete.json')
        bindings[str(folder / 'values.f64.npy')] = receipt['values_sha256']
    primary = next(r for r in oa['comparisons'] if r['control'] == 'selected')
    delta = values['selected085'] - values['selected']
    np.testing.assert_allclose(delta.mean(0), primary['difference'], atol=5e-14, rtol=0)
    # Fresh queries have their own native coordinates; do not reuse old dev masks.
    checked(OA / 'maps/native/coordinates.f32.npy', oa['maps']['native']['coordinate_sha256'])
    base = np.load(OA / 'maps/native/coordinates.f32.npy', mmap_mode='r')[-5000:]
    centers_path = C / 'hierarchical-preflight-v1/centers-2d.f64.npy'
    centers = np.load(centers_path)
    dist = np.sort(np.linalg.norm(base.astype(np.float64)[:, None] - centers, axis=2), axis=1)
    seam = dist[:, 0] > .8 * dist[:, 1]
    assert int(seam.sum()) == oa['boundary_counts']['seam'] == 551
    for label, mask in [('seam', seam), ('interior', ~seam)]:
        np.testing.assert_allclose(delta[mask].mean(0), primary['boundary_differences'][label], atol=5e-14, rtol=0)
    bindings[str(centers_path)] = sha(centers_path)
    bindings[str(OA / 'maps/native/coordinates.f32.npy')] = sha(OA / 'maps/native/coordinates.f32.npy')
    plt.rcParams.update({'font.size': 10, 'font.family': 'DejaVu Sans', 'svg.fonttype': 'none'})
    colors = {'native': '#89949d', 'selected': '#24749e', 'selected085': '#6b3990', 'provider': '#bd702b'}
    names = {'native': 'Native neural map', 'selected': 'Incumbent placement',
             'selected085': '85% local + 15% incumbent', 'provider': 'Supplied 2D atlas*'}
    fig, axes = plt.subplots(1, 2, figsize=(11.8, 5.7), sharey=True)
    for ax, title, indices, budgets in zip(axes, ['250K references', '2M references'], [[0, 1, 2], [4, 5, 6, 7]], [[15, 250, 2000], [15, 250, 2000, 16000]]):
        for case in ['native', 'selected', 'selected085', 'provider']:
            ax.plot(budgets, 100 * np.asarray(oa['means'][case])[indices],
                    marker='o', markersize=4.5, color=colors[case],
                    linewidth=2.4 if case == 'selected085' else 1.6,
                    linestyle='--' if case == 'provider' else '-', label=names[case])
        ax.set(xscale='log', xticks=budgets, xticklabels=[f'{x:,}' for x in budgets],
               xlabel='Map-neighbor budget B', ylim=(0, 80), title=title)
        style(ax)
    axes[0].set_ylabel('True source top-15 recovered (%)')
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='upper center', bbox_to_anchor=(.5, .91), ncol=2, frameon=False)
    fig.suptitle('OpenAlex 2D: fixed recipe on 5,000 fresh queries', y=.98, fontsize=15)
    fig.subplots_adjust(top=.73, bottom=.2, left=.08, right=.98, wspace=.16)
    fig.text(.08, .07, '*Provider fitting membership is unknown. All curves use identical queries and reference identities.\nThese are fixed-reference panels, not retrieval against all 125M papers. Curves show means.', fontsize=9, color='#48545c')
    save(fig, 'openalex-2d-confirmation-recovery')

    labels = ['250K: B15', '250K: B250', '250K: B2000', '250K: continuity',
              '2M: B15', '2M: B250', '2M: B2000', '2M: B16000', '2M: continuity']
    y = np.arange(9)
    mean = np.asarray(primary['difference']) * 100
    ci = np.asarray(primary['family95_intervals']) * 100
    fig, axes = plt.subplots(1, 2, figsize=(12.6, 6.9), sharey=True)
    axes[0].errorbar(mean, y, xerr=np.stack([mean-ci[:, 0], ci[:, 1]-mean]), fmt='o',
                     color=colors['selected085'], capsize=3, linewidth=1.4)
    axes[0].axvline(-.5, color='#b85d42', linestyle=':', linewidth=1.3, label='Broad-metric point tolerance: −0.5 pp')
    axes[0].set_title('All fresh queries: paired differences\n95% intervals adjusted for 27 contrasts', fontsize=11)
    axes[0].set_xlim(-1.35, 5.5)
    for label, offset, color, marker in [('seam', -.11, '#b85d42', 's'), ('interior', .11, '#24749e', 'o')]:
        axes[1].plot(100*np.asarray(primary['boundary_differences'][label]), y+offset,
                     linestyle='none', marker=marker, color=color,
                     label=f'{label.capitalize()} ({oa["boundary_counts"][label]:,} queries)')
    axes[1].axvline(-1, color='#b85d42', linestyle=':', linewidth=1.3, label='Boundary point tolerance: −1 pp')
    axes[1].set_title('Fixed native boundary groups\nPoint estimates only', fontsize=11)
    axes[1].set_xlim(-1.35, 5.5)
    for ax in axes:
        ax.axvline(0, color='#48545c', linewidth=1)
        ax.set_xlabel('Change from incumbent (percentage points)')
        ax.set_yticks(y, labels)
        style(ax)
        ax.legend(loc='lower right', frameon=False, fontsize=8)
    axes[0].invert_yaxis()
    fig.suptitle('OpenAlex 2D: tight gains with bounded broader losses', y=.98, fontsize=15)
    fig.subplots_adjust(top=.84, bottom=.2, left=.15, right=.98, wspace=.16)
    fig.text(.15, .065, 'The registered primary screen passes; broader retention uses point estimates, not a noninferiority test.\nContinuity falls slightly. The 250K B2000 interval extends below −0.5 pp. No tuning followed confirmation.', fontsize=9, color='#48545c')
    save(fig, 'openalex-2d-confirmation-change')

    radius = read(RADIUS / 'summary.json')
    source = read(H / 'monet-global-coverage-v1/summary.json')
    assert source['CPU_witness_complete_truth_IDs_agree'] and source['two_full_source_hash_passes_equal']
    sizes = np.asarray(radius['sizes'])
    coverage = {}
    fig, axes = plt.subplots(1, 2, figsize=(11.8, 5.7), sharey=True)
    for ax, d, color in zip(axes, [2, 3], ['#24749e', '#6b3990']):
        record = radius['dimensions'][str(d)]
        assert record['source_truth_receipt_sha256'] == sha(H / 'monet-global-coverage-v1/summary.json')
        coverage[str(d)] = {}
        for mode, linestyle, label in [('regional_center', '-', 'Fixed region center'), ('native_query', '--', 'Native query center')]:
            path = RADIUS / f'{d}d' / f'{mode}-coverage.f64.npy'
            checked(path, record['files'][path.name])
            array = np.load(path)
            assert array.shape == (256, 6)
            np.testing.assert_allclose(array.mean(0), record['modes'][mode]['mean_source15_coverage'], atol=5e-14, rtol=0)
            assert record['modes'][mode]['all16_exhaustive_rank_witnesses_exact']
            coverage[str(d)][mode] = array.mean(0).tolist()
            bindings[str(path)] = sha(path)
            if mode == 'regional_center':
                regional = np.asarray(record['modes'][mode]['regional_means'])
                np.testing.assert_allclose(regional.mean(0), array.mean(0), atol=5e-14, rtol=0)
                ax.plot(sizes, 100*regional.T, color=color, alpha=.13, linewidth=.7)
            ax.plot(sizes, 100*array.mean(0), linestyle=linestyle, marker='o', markersize=4,
                    linewidth=2.2, color=color, label=label)
        ax.set(xscale='log', xticks=sizes, xticklabels=['50K', '200K', '1M', '2M', '4M', '12M'],
               ylim=(0, 102), xlabel='Eligible rows in geometric context', title=f'{d}D native map')
        style(ax)
        ax.legend(loc='lower right', frameon=False, fontsize=9)
    axes[0].set_ylabel('Global true top-15 neighbor mass retained (%)')
    fig.suptitle('MONET: wider contexts recover more source-neighbor mass', y=.98, fontsize=15)
    fig.subplots_adjust(top=.86, bottom=.21, left=.08, right=.98, wspace=.16)
    fig.text(.08, .07, '512 fixed development queries: 16 per region, 16 regions per dimension; 101,076,700 eligible global references.\nThin lines are individual fixed-center regions. Coverage is not fitted-map recall or a corpus probability estimate.', fontsize=9, color='#48545c')
    save(fig, 'monet-global-neighbor-coverage')
    write(OUT / 'plot-data.json', {'OpenAlex_means': oa['means'], 'OpenAlex_metrics': oa['metrics'],
          'OpenAlex_primary_comparison': primary, 'OpenAlex_boundary_counts': oa['boundary_counts'],
          'MONET_context_sizes': sizes.tolist(), 'MONET_mean_source15_coverage': coverage,
          'source_notes': 'Only completed audited evidence. No fit, new score, query selection or hyperparameter change.'})
    write(OUT / 'input-bindings.json', bindings)
    write(OUT / 'summary.json', {'status': 'complete', 'utc': now(), 'seconds': time.monotonic()-start,
          'figures': [p.name for p in sorted(OUT.glob('*.png'))],
          'all_mean_and_boundary_values_replayed': True,
          'input_bindings_sha256': sha(OUT / 'input-bindings.json'),
          'plot_data_sha256': sha(OUT / 'plot-data.json'),
          'files': {p.name: sha(p) for p in sorted(OUT.iterdir()) if p.suffix in ['.png', '.svg']},
          'requires_visual_review': True, 'campaign_final_report': False,
          'scope': 'Three standalone figures for already completed 2Dconfirmation and MONETcoverage. Does not imply completed seed/3D/1M/halo work or production promotion.'})


if __name__ == '__main__':
    with threadpool_limits(limits=1):
        run()
