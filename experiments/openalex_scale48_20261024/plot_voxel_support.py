"""Show all registered dimension and support contrasts with FFR and density."""
from .common import *
from .plot_voxel_dimension_v2 import METHODS, SUFFIXES, LABELS
from .stage_benchmarks import job
import csv
import numpy as np
import sys

OUT = ROOT/'reports/voxel-support-figures-v1.json'


def name(support, dimension, suffix):
    return f'support{support}m-N{dimension}-metis512'+('extruded' if dimension == 3 else '')+'-s42-'+suffix


def contrast(support, suffix, method):
    return ROOT/'reports/support-voxel-comparisons'/('dimension-'+name(support, 3, suffix)+'-'+method+'.json')


def stage():
    dependencies = []
    for support in [2, 4]:
        for suffix, _, _ in SUFFIXES:
            for method, _ in METHODS:
                dependencies.append(contrast(support, suffix, method))
                for dimension in [2, 3]:
                    for kind in ['scale-density', 'scale-source-excess']:
                        dependencies.append(ROOT/'reports'/kind/name(support, dimension, suffix)/method/'heldout-1000000.json')
    for suffix, _, _ in SUFFIXES:
        for method, _ in METHODS:
            dependencies.append(ROOT/'reports/support-voxel-comparisons'/f'scale-{suffix}-{method}.json')
    job('voxel-support-figures-v1', [PYTHON, '-m', MODULE+'.plot_voxel_support', 'run'],
        seconds=120, threads=1, memory=3, disk=.025, outputs=[OUT], dependencies=dependencies, priority=94)
    print('Matched2M/4M voxel figure delivery queued', flush=True)


def run():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False, 'svg.fonttype': 'none'})
    records = []; inputs = []; dimension_rows = []; support_rows = []
    for support in [2, 4]:
        for suffix, condition, _ in SUFFIXES:
            for method, method_label in METHODS:
                cp = contrast(support, suffix, method); c = read(cp)
                assert c['status'] == 'complete' and c['all_six_budget_arithmetic_recomputed'] and len(c['records']) == 1
                pair = c['records'][0]; inputs.append(bind(cp))
                dimension_rows.append(dict(support=support, condition=condition, method=method,
                    differences=pair['differences'], intervals=pair['ci95']))
                for dimension in [2, 3]:
                    teacher = name(support, dimension, suffix)
                    sp = ROOT/'scale-scores'/teacher/method/'heldout-1000000/summary.json'; score = read(sp)
                    dp = ROOT/'reports/scale-density'/teacher/method/'heldout-1000000.json'; density = read(dp)
                    ep = ROOT/'reports/scale-source-excess'/teacher/method/'heldout-1000000.json'; excess = read(ep)
                    assert score['status'] == density['status'] == excess['status'] == 'complete'
                    assert score['reference_count'] == density['reference_count'] == 1000000
                    assert density['dimension'] == dimension and excess['score'] == bind(sp)
                    assert (c['control'] if dimension == 2 else pair['score']) == bind(sp)
                    record = dict(source_support_rows=support*1000000, dimension=dimension,
                        reference_count=1000000, condition=condition, method=method, method_label=method_label,
                        density_spearman=density['density']['0.001']['spearman'],
                        source_excess_mean=excess['summary']['mean'], source_excess_p95=excess['summary']['p95'],
                        zero_map_radii=density['zero_map_radius_count'], score=str(sp))
                    record.update(dict(zip(LABELS, score['global_recall'])))
                    records.append(record); inputs.extend([bind(sp), bind(dp), bind(ep)])
    for suffix, condition, _ in SUFFIXES:
        for method, _ in METHODS:
            p = ROOT/'reports/support-voxel-comparisons'/f'scale-{suffix}-{method}.json'; c = read(p)
            assert c['status'] == 'complete' and len(c['records']) == 1
            row = c['records'][0]
            support_rows.append(dict(condition=condition, method=method, differences=row['differences'], intervals=row['ci95']))
            inputs.append(bind(p))
    artifacts = []
    def draw(rows, groups, title, subtitle, ylabel, stem):
        fig, axes = plt.subplots(2, 3, figsize=(13.3, 7.8)); x = np.arange(len(METHODS))
        offsets = np.linspace(-.21, .21, len(groups))
        for offset, (selection, label, color, marker) in zip(offsets, groups):
            selected = [next(r for r in rows if all(r[k] == v for k, v in selection.items()) and r['method'] == method) for method, _ in METHODS]
            for index, (ax, budget) in enumerate(zip(axes.flat, LABELS)):
                mean = 100*np.array([r['differences'][index] for r in selected])
                ci = 100*np.array([r['intervals'][index] for r in selected])
                ax.errorbar(x+offset, mean, yerr=[mean-ci[:, 0], ci[:, 1]-mean], color=color,
                    marker=marker, linestyle='none', capsize=3, markersize=4, label=label)
                ax.set_title(budget); ax.set_xticks(x, [label for _, label in METHODS], fontsize=9)
                ax.axhline(0, color='.5', linewidth=.8); ax.grid(axis='y', alpha=.14)
                if index % 3 == 0: ax.set_ylabel(ylabel+'\n(percentage points)')
        fig.suptitle(title, fontsize=14, y=.99)
        fig.legend(*axes[0, 0].get_legend_handles_labels(), loc='upper center', bbox_to_anchor=(.5, .95), ncol=len(groups), frameon=False, fontsize=9)
        fig.text(.07, .025, subtitle, fontsize=9, color='.3')
        fig.subplots_adjust(left=.08, right=.98, top=.86, bottom=.20, hspace=.40, wspace=.32)
        for ext in ['png', 'svg']:
            p = ROOT/'delivery'/(stem+'.'+ext); fig.savefig(p, dpi=170, bbox_inches='tight'); artifacts.append(bind(p))
        plt.close(fig)
    draw(dimension_rows,
        [(dict(support=s, condition=c), f'{s}M {c}', color, marker)
         for s, marker, colors in [(2, 'o', ['#94b6ce', '#d8a885']), (4, '^', ['#245d91', '#9e4a20'])]
         for (c, color) in zip(['Cold', 'Occupancy'], colors)],
        'Dimension effects at matched 2M and 4M support',
        'Same 1M independently inserted heldout references and 4,096 public queries. 512 identical source owners within each support size.\n'
        'Pointwise paired identity-family intervals; each panel has its own scale. 3D also uses the reviewed N3 initializer.\n'
        'These are frozen-support insertion pipelines, distinct from reference-fitted maps.',
        '3D minus 2D recall', 'voxel-support-dimension')
    draw(support_rows, [(dict(condition=c), c, color, marker) for c, color, marker in [('Cold', '#245d91', 'o'), ('Occupancy', '#9e4a20', '^')]],
        'Source-support doubling in the 3D voxel pipeline',
        'Same 1M heldout reference population, same query identities, 512 source owners and the same 3D recipe.\n'
        'Paired identity-family intervals are conditional on these fixed maps and do not include optimizer-seed uncertainty.\n'
        'Two support sizes estimate a doubling effect; they do not establish a scaling law.',
        '4M minus 2M recall', 'voxel-support-doubling')
    cp = ROOT/'delivery/voxel-support-metrics.csv'
    with cp.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0])); writer.writeheader(); writer.writerows(records)
    artifacts.append(bind(cp))
    lines = ['# Voxel dimension and actual support comparisons', '',
        'All 24 heldout conditions are retained: two support sizes, two dimensions, two local-fit policies and three query rules. '
        'The figures show all six retrieval budgets with their predeclared paired intervals. Density, source-distance excess and zero-radius counts remain separate CSV fields.', '',
        '![Dimension effects](voxel-support-dimension.png)', '', '![Support doubling](voxel-support-doubling.png)', '',
        'The dimensional comparison holds source-owner membership fixed within each support size and changes the complete 2D/3D pipeline, including its reviewed N2/N3 initializer. '
        'The support comparison holds the 3D recipe and reference population fixed. Both use one million independently inserted references; these scores are distinct from reference-fitted layouts.', '',
        'FFR 0.01%, 0.1% and 1% request 100, 1,000 and 10,000 references on this panel. Intervals are pointwise paired identity-family draws and exclude prior selection and optimizer-seed uncertainty. '
        'The linked CSV keeps density and source fidelity separate from retrieval.', '',
        '[All 24 metric rows](voxel-support-metrics.csv) · [Metric definitions](metric-card.md)', '']
    doc = ROOT/'delivery/voxel-support.md'; doc.write_text('\n'.join(lines)); artifacts.append(bind(doc))
    write(OUT, dict(status='complete', source=bind(Path(__file__)), inputs=inputs,
        records=records, dimension_contrasts=dimension_rows, support_contrasts=support_rows,
        artifacts=artifacts, completed_utc=now()))
    print('Voxel support figures complete', len(records), 'conditions', flush=True)


if __name__ == '__main__': {'stage': stage, 'run': run}[sys.argv[1]]()
