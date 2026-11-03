"""Same dimension plots with shorter vertical labels; original figures retained."""
from .common import *
from .stage_benchmarks import job
from .scheduler_phase_v3 import validate
import csv
import numpy as np
import sys


METHODS = [('mean1', 'Nearest anchor'), ('micro_source10', 'Source residual'),
           ('world_bce256_f32', 'Iterative BCE')]
SUFFIXES = [('cold1000-s42', 'Cold', '#35699a'),
            ('cold1000-fermi-u65536-s42', 'Occupancy', '#ad5935')]
LABELS = ['B15', 'B250', 'B2000', 'FFR0.01%', 'FFR0.1%', 'FFR1%']


def comparison(suffix, method):
    return ROOT/'reports/support-voxel-comparisons'/(
        'dimension-support2m-N3-metis512extruded-s42-'+suffix+'-'+method+'.json')


def stage():
    deps = []
    for suffix, _, _ in SUFFIXES:
        for method, _ in METHODS:
            deps.append(comparison(suffix, method))
            for base in ['support2m-N2-metis512-s42-', 'support2m-N3-metis512extruded-s42-']:
                for kind in ['scale-density', 'scale-source-excess']:
                    deps.append(ROOT/'reports'/kind/(base+suffix)/method/'heldout-1000000.json')
    identifier = 'voxel2m-dimension-figures-v2'
    job(identifier, [PYTHON, '-m', MODULE+'.plot_voxel_dimension_v2', 'run'], seconds=120,
        threads=1, memory=2, disk=.02, dependencies=deps,
        outputs=[ROOT/'reports/voxel2m-dimension-figures-v2.json'], priority=94)
    validate(read(ROOT/'specs'/(identifier+'.job.json')), read(ROOT/'campaign.json'))


def run():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False,
                         'svg.fonttype': 'none', 'font.family': 'DejaVu Sans'})
    records, inputs = [], []
    for suffix, label, color in SUFFIXES:
        for method, method_label in METHODS:
            path = comparison(suffix, method); report = read(path)
            assert report['status'] == 'complete' and report['all_six_budget_arithmetic_recomputed']
            assert len(report['records']) == 1
            row = report['records'][0]; inputs.append(bind(path))
            control = read(report['control']['path'])
            assert control['reference_count'] == 1000000
            for dimension, base in [(2, 'support2m-N2-metis512-s42-'), (3, 'support2m-N3-metis512extruded-s42-')]:
                name = base+suffix
                dp = ROOT/'reports/scale-density'/name/method/'heldout-1000000.json'
                ep = ROOT/'reports/scale-source-excess'/name/method/'heldout-1000000.json'
                d, e = read(dp), read(ep)
                sp = ROOT/'scale-scores'/name/method/'heldout-1000000/summary.json'; s = read(sp)
                assert e['score'] == bind(sp) and d['dimension'] == dimension
                rec = dict(dimension=dimension, condition=label, method=method, method_label=method_label,
                    training_rows=2000000, reference_count=1000000, owners=512,
                    density_spearman=d['density']['0.001']['spearman'],
                    source_excess_mean=e['summary']['mean'], source_excess_p95=e['summary']['p95'],
                    source_excess_p99=e['summary']['p99'], score=str(sp), comparison=str(path))
                for j, budget in enumerate(LABELS):
                    rec[budget] = s['global_recall'][j]
                    rec[budget+'_dimension_delta'] = row['differences'][j]
                    rec[budget+'_dimension_ci_low'], rec[budget+'_dimension_ci_high'] = row['ci95'][j]
                records.append(rec); inputs.extend([bind(dp), bind(ep)])
    fig, axes = plt.subplots(2, 3, figsize=(12.8, 7.3))
    x = np.arange(len(METHODS))
    for offset, (_, label, color) in zip([-.09, .09], SUFFIXES):
        rows = [next(r for r in records if r['dimension'] == 3 and r['condition'] == label and r['method'] == m) for m, _ in METHODS]
        for j, (ax, budget) in enumerate(zip(axes.flat, LABELS)):
            mean = 100*np.array([r[budget+'_dimension_delta'] for r in rows])
            ci = 100*np.array([[r[budget+'_dimension_ci_low'], r[budget+'_dimension_ci_high']] for r in rows])
            ax.errorbar(x+offset, mean, yerr=[mean-ci[:, 0], ci[:, 1]-mean], fmt='o', color=color,
                        capsize=3, markersize=5, label=label)
            title = budget if j < 3 else budget+' ('+['100', '1,000', '10,000'][j-3]+' candidates)'
            ax.set_title(title)
            ax.set_xticks(x, [v for _, v in METHODS], fontsize=9)
            ax.axhline(0, color='.5', linewidth=.8)
            ax.grid(axis='y', alpha=.14)
            if j % 3 == 0:
                ax.set_ylabel('3D minus 2D recall\n(percentage points)')
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc='upper center', bbox_to_anchor=(.5, .945), ncol=2, frameon=False)
    fig.suptitle('Extra dimension improves tight retrieval, with a small broad-budget cost', fontsize=14, y=.99)
    fig.text(.07, .035, 'Actual 2M training support, identical 512 source owners, 1M independently inserted references, 4,096 independent public queries.\n'
        'Intervals: pointwise paired identity-family bootstrap. Each budget has its own axis scale. Both dimensions use the same teacher recipe.\n'
        '3D also uses the reviewed N3 initializer. Reference-fitted layouts are a separate experiment and are not included here.', fontsize=9, color='.3')
    fig.subplots_adjust(left=.075, right=.98, top=.86, bottom=.20, hspace=.43, wspace=.33)
    artifacts = []
    for ext in ['png', 'svg']:
        p = ROOT/'delivery'/('voxel2m-matched-dimension-v2.'+ext); fig.savefig(p, dpi=170, bbox_inches='tight', pad_inches=.15); artifacts.append(bind(p))
    plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(11, 5.7))
    for dimension, marker in [(2, 'o'), (3, '^')]:
        for suffix, condition, color in SUFFIXES:
            rows = [r for r in records if r['dimension'] == dimension and r['condition'] == condition]
            for ax, key in zip(axes, ['source_excess_mean', 'density_spearman']):
                ax.scatter([r[key] for r in rows], [100*r['B15'] for r in rows], marker=marker,
                           color=color, label=f'{dimension}D {condition}', s=55)
                for r in rows:
                    if r['method'] == 'world_bce256_f32':
                        ax.annotate('BCE', (r[key], 100*r['B15']), xytext=(5, -12 if condition == 'Cold' else 7),
                                    textcoords='offset points', color=color, fontsize=8)
    axes[0].set_xlabel('Mean source-distance excess (lower is better)')
    axes[1].set_xlabel('Density Spearman (higher is better)')
    for ax in axes:
        ax.set_ylabel('B15 recall (%)'); ax.grid(alpha=.15)
    fig.legend(*axes[0].get_legend_handles_labels(), loc='upper center', bbox_to_anchor=(.5, .93), ncol=4, frameon=False, fontsize=9)
    fig.suptitle('Source fidelity and density provide complementary checks', fontsize=14, y=.99)
    fig.text(.07, .035, 'Same 12 conditions as the matched dimension screen; labels identify iterative BCE.\n'
        'Density uses 8,000 shared source-eligible anchors and epsilon 0.001. These plotted density/excess values are descriptive.\n'
        'Mean tile loading is 2,027.85 and source-neighbor coverage is 62.2493% in every condition; ownership is identical.', fontsize=9, color='.3')
    fig.subplots_adjust(left=.08, right=.98, top=.80, bottom=.23, wspace=.32)
    for ext in ['png', 'svg']:
        p = ROOT/'delivery'/('voxel2m-fidelity-context-v2.'+ext); fig.savefig(p, dpi=170, bbox_inches='tight', pad_inches=.15); artifacts.append(bind(p))
    plt.close(fig)
    cp = ROOT/'delivery/voxel2m-matched-dimension-v2.csv'
    with cp.open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(records[0])); writer.writeheader(); writer.writerows(records)
    artifacts.append(bind(cp))
    write(ROOT/'reports/voxel2m-dimension-figures-v2.json', dict(status='complete', inputs=inputs,
        exported_conditions=len(records), artifacts=artifacts, source=bind(Path(__file__)), completed_utc=now()))


if __name__ == '__main__':
    {'stage': stage, 'run': run}[sys.argv[1]]()
