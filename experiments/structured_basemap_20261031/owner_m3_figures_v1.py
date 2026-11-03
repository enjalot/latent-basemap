"""M3 primary profiles rendered directly from saved scientific summaries."""
from pathlib import Path
import math
import os
import sys
import time
import traceback
from .durable_common import bind, checked, read, write
from .owner_m3_final_projection_v1 import completed

BUDGETS = (15, 250, 2000, 100, 1000, 10000)
ARMS = ('O6', 'A2', 'M256', 'F0')


def number(value):
    return float(value) if isinstance(value, (int, float)) and math.isfinite(value) else float('nan')


def run(spec, out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np
    from threadpoolctl import threadpool_limits
    guard = threadpool_limits(1)
    colors = {'O6': '#0072b2', 'A2': '#d55e00', 'M256': '#009e73', 'F0': '#777777'}
    labels = {'O6': 'O6 operator', 'A2': 'A2 attention', 'M256': 'M256 MLP',
              'F0': 'F0: inherited 4M support'}
    order = sorted(range(6), key=lambda j: BUDGETS[j])
    x = np.asarray([BUDGETS[j] for j in order])
    data = {}
    plt.rcParams.update({'font.size': 10, 'axes.spines.top': False,
                         'axes.spines.right': False, 'svg.fonttype': 'none'})
    fig, axes = plt.subplots(2, 3, figsize=(15, 8.2))
    for row, dataset in enumerate(('openalex', 'monet')):
        result, binding = completed(**spec['uncertainty'][dataset])
        if (result['scientific'] != spec['scientific'] or result['dataset'] != dataset
                or result['replicates'] != 65536
                or set(result['records']) != {*ARMS, 'O6-minus-A2', 'O6-minus-M256'}):
            raise ValueError('Original four-map/two-control uncertainty roster differs')
        records = {}
        for key, source in result['records'].items():
            summary = read(checked(source['summary']))
            if summary['columns'] != result['columns'] or summary['means']['shape'] != [45]:
                raise ValueError('Original metric/mean roster differs')
            records[key] = {column: summary['means']['row_major'][i]
                            for i, column in enumerate(summary['columns'])}
        data[dataset] = dict(uncertainty_result=binding, source_summary_bindings={
            key: value['summary'] for key, value in result['records'].items()},
            displayed_means=records, original_gates=result['original_gates'],
            both_controls_trigger=result['both_controls_trigger'],
            original_interval_definition=result['interval'])

        def draw(ax, key, metric, color, label, linestyle='-'):
            points, lower, upper = [], [], []
            for j in order:
                value = records[key][metric+':'+str(j)]
                points.append(number(value['point'])*100)
                bounds = value['interval95']
                lower.append(number(bounds[0])*100 if bounds is not None else float('nan'))
                upper.append(number(bounds[1])*100 if bounds is not None else float('nan'))
            ax.plot(x, points, marker='o', markersize=3.5, color=color,
                    label=label, linestyle=linestyle, linewidth=1.6)
            ax.fill_between(x, lower, upper, color=color, alpha=.10, linewidth=0)
            undefined = sum(not math.isfinite(v) for v in points+lower+upper)
            if undefined:
                data[dataset].setdefault('unrendered_nonfinite_values', []).append(
                    dict(arm=key, metric=metric, point_or_endpoint_count=undefined,
                         policy='Not zero-imputed; original values/interval status remain in figure-data and producer summaries.'))

        for arm in ARMS:
            style = '--' if arm == 'F0' else '-'
            draw(axes[row, 0], arm, 'recall', colors[arm], labels[arm], style)
            draw(axes[row, 2], arm, 'zero_recall', colors[arm], labels[arm], style)
        for control in ('M256', 'A2'):
            draw(axes[row, 1], 'O6-minus-'+control, 'recall', colors[control],
                 'O6 minus '+control)
        axes[row, 1].axhline(0, color='#555555', linewidth=.8)
        for ax in axes[row]:
            ax.set_xscale('log')
            ax.set_xticks(x, [str(v) for v in x], rotation=35, ha='right')
            ax.set_xlabel('Inspected references (B)')
            ax.grid(axis='y', alpha=.18)
        axes[row, 0].set_ylabel(dataset.upper()+'\nSource-top-15 recovery (%)')
        axes[row, 1].set_ylabel('Paired difference (percentage points)')
        axes[row, 2].set_ylabel('Queries with zero recovery (%)')
        axes[row, 0].set_ylim(bottom=0)
        axes[row, 2].set_ylim(0, 100)
    for ax, title in zip(axes[0], ('All four final maps', 'Operator versus matched controls', 'Zero-recovery tail')):
        ax.set_title(title)
    axes[0, 0].legend(frameon=False, fontsize=8, loc='best')
    axes[0, 1].legend(frameon=False, fontsize=8, loc='best')
    fig.suptitle('M3: fixed 3D maps on unseen points', fontsize=15, y=.98)
    fig.text(.5, .055, '4,096 development queries and 1M clean references per source; complete fractional ties.\n'
             'Shading: original pointwise 95% family-bootstrap intervals, conditional on fixed fits/supports.\n'
             'O6/A2/M256 use 1M support; F0 is 4M context. No pooled ranking or promotion claim.',
             ha='center', va='center', fontsize=9)
    fig.subplots_adjust(left=.075, right=.99, top=.91, bottom=.18, wspace=.33, hspace=.43)
    products = {}
    for extension in ('png', 'svg', 'pdf'):
        path = out/'retained'/('M3-primary-quality-and-controls.'+extension)
        fig.savefig(path, dpi=180)
        products[extension] = bind(path)
    plt.close(fig)
    payload = dict(datasets=data, budgets_original_order=list(BUDGETS), displayed_budget_order=x.tolist(),
        scope='Original primary panel only; fitted512/unseen512, full45-column mean/nine-quantile tails, cohorts, '
              'mechanism and serving costs remain in their separate complete producer artifacts. '
              'No intervals, rankings, thresholds or resamples are recomputed by this renderer.',
        scientific=spec['scientific'])
    write(out/'retained/figure-data.json', payload)
    return dict(figures=products, data=bind(out/'retained/figure-data.json'),
                scientific=spec['scientific'], scope=payload['scope'])


def main(path):
    spec = read(path)
    out = Path(spec['output'])
    (out/'retained').mkdir(parents=True, exist_ok=True)
    (out/'scratch').mkdir(exist_ok=True)
    os.environ['MPLCONFIGDIR'] = str(out/'scratch/matplotlib')
    started = time.monotonic()
    try:
        result = run(spec, out)
        write(out/'result.json', dict(status='complete', result=result, elapsed_seconds=time.monotonic()-started))
    except BaseException as exc:
        write(out/'result.json', dict(status='failed', error=str(exc), traceback=traceback.format_exc(),
            scientific_rejection=False, elapsed_seconds=time.monotonic()-started))
        raise


if __name__ == '__main__':
    main(sys.argv[1])
