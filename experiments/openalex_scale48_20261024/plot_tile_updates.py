"""Keep local update quality, density, compute and payload separate."""
from .common import *
import csv
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def run():
    path = ROOT/'reports/round05-tile-update-readout-v2.json'
    report = read(path)
    assert report['status'] == 'complete'
    records = report['records']
    cells = sorted({r['cell'] for r in records})
    index = {(r['cell'], r['arm']): r for r in records}
    styles = [('warm250', 'Warm 250 (CPU)', '#35699a'),
              ('cold1000', 'Cold 1,000 (CPU)', '#23856c'),
              ('restricted512', 'Restricted 512 (GPU)', '#b4732d')]
    plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False,
                         'svg.fonttype': 'none', 'font.family': 'DejaVu Sans'})
    fig, axes = plt.subplots(2, 2, figsize=(12, 8.4))
    x = np.arange(len(cells))
    for offset, (arm, label, color) in zip([-.2, 0, .2], styles):
        data = [index[cell, arm] for cell in cells]
        mean = 100*np.array([r['query_delta_from_frozen_insertion'][0] for r in data])
        ci = 100*np.array([r['query_paired_family_ci95'][0] for r in data])
        axes[0, 0].errorbar(x+offset, mean, yerr=np.array([mean-ci[:, 0], ci[:, 1]-mean]),
            fmt='o', color=color, capsize=3, markersize=4, label=label)
        axes[0, 1].plot(x, [r['local_radius_spearman_sample'] for r in data], 'o-', color=color, label=label)
        axes[1, 0].bar(x+offset, [r['timing']['load_and_compute_seconds'] for r in data], width=.18,
            color=color, hatch='//' if arm == 'restricted512' else None, label=label)
        axes[1, 1].plot(x, [100*r['patch_point_bytes']/r['whole_tile_point_bytes'] for r in data],
            'o-', color=color, label=label)
    frozen = [index[cell, 'frozen_insert'] for cell in cells]
    axes[0, 1].plot(x, [r['local_radius_spearman_sample'] for r in frozen], 'o--', color='.5', label='Frozen insertion')
    axes[1, 1].plot(x, [100*r['patch_point_bytes']/r['whole_tile_point_bytes'] for r in frozen],
        'o--', color='.5', label='Frozen insertion')
    axes[0, 0].axhline(0, color='.5', linewidth=.8)
    axes[0, 0].set_title('Independent-query B15 change')
    axes[0, 0].set_ylabel('Percentage points versus frozen insertion')
    axes[0, 1].set_title('Local density rank agreement')
    axes[0, 1].set_ylabel('Spearman correlation')
    axes[0, 1].set_ylim(0, .7)
    axes[1, 0].set_title('Per-owner load and fitting time')
    axes[1, 0].set_ylabel('Seconds; CPU and GPU are separate hardware')
    axes[1, 0].set_ylim(bottom=0)
    axes[1, 1].set_title('Changed-point payload')
    axes[1, 1].set_ylabel('Percent of a whole-tile point payload')
    axes[1, 1].set_ylim(0, 110)
    for ax in axes.flat:
        ax.set_xticks(x, [str(c) for c in cells])
        ax.set_xlabel('Selected owner ID')
        ax.grid(axis='y', alpha=.15)
        ax.set_axisbelow(True)
    handles, labels = axes[0, 1].get_legend_handles_labels()
    fig.legend(handles, labels, loc='upper center', ncol=4, bbox_to_anchor=(.5, .948), frameon=False, fontsize=9)
    fig.suptitle('A tile refresh improves local quality at a larger update cost', fontsize=15, y=.99)
    fig.text(.075, .035,
        'Six purposively selected owners, 1,468–2,692 existing points each, then 10% arrivals; 128 independent public queries per owner.\n'
        'B15 uses exact local source neighbors, not the global benchmark. Intervals are pointwise paired identity-family bootstrap.\n'
        'Density uses the same sampled old/new anchors. Times exclude shared episode preparation and query placement.\n'
        'All points remain inside their original owner. The CSV also retains broad budgets, displacement and old/new fitted-point diagnostics.',
        fontsize=9, color='.3')
    fig.subplots_adjust(left=.085, right=.98, bottom=.21, top=.87, wspace=.29, hspace=.48)
    out = ROOT/'delivery'
    artifacts = []
    for extension in ['png', 'svg']:
        p = out/('tile-update-tradeoffs.'+extension)
        fig.savefig(p, dpi=170, bbox_inches='tight', pad_inches=.15)
        artifacts.append(bind(p))
    plt.close(fig)
    rows = []
    for r in records:
        row = {k: r[k] for k in ['cell', 'arm', 'old_count', 'incoming_count', 'query_count', 'query_families',
            'hardware', 'changed_old_fraction', 'patch_point_bytes', 'whole_tile_point_bytes', 'local_radius_spearman_sample']}
        for j, label in enumerate(['B15', 'B250', 'B2000', 'local_FFR_0.01pct', 'local_FFR_0.1pct', 'local_FFR_1pct']):
            row[label] = r['queries'][j]
            row[label+'_delta'] = r['query_delta_from_frozen_insertion'][j]
            row[label+'_delta_ci_low'], row[label+'_delta_ci_high'] = r['query_paired_family_ci95'][j]
            row[label+'_fitted_old'] = r['fitted_old'][j]
            row[label+'_fitted_incoming'] = r['fitted_incoming'][j]
            row[label+'_fitted_population_weighted'] = r['fitted_population_weighted'][j]
        for label, value in zip(['min', 'median', 'p95', 'max'], r['old_movement']):
            row['old_movement_over_previous_map15_radius_'+label] = value
        row.update(load_and_compute_seconds=r['timing']['load_and_compute_seconds'],
                   optimization_and_packing_seconds=r['timing']['optimization_and_packing_seconds'], score=r['score']['path'])
        rows.append(row)
    cp = out/'tile-update-tradeoffs.csv'
    with cp.open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    artifacts.append(bind(cp))
    write(ROOT/'reports/tile-update-figure-v1.json', dict(status='complete', input=bind(path),
        exported_conditions=len(rows), artifacts=artifacts, source=bind(Path(__file__)), completed_utc=now()))


if __name__ == '__main__':
    run()
