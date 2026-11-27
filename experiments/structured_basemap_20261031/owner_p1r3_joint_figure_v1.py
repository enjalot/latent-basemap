"""Render the reviewed joint diagnostic without resampling or changing gates."""
from pathlib import Path
import csv
import os
import sys
import time
import traceback
from .durable_common import bind, checked, read, write


def main(path):
    spec = read(path)
    out = Path(spec['output'])
    retained = out / 'retained'
    retained.mkdir(parents=True, exist_ok=True)
    (out / 'scratch').mkdir(exist_ok=True)
    os.environ['MPLCONFIGDIR'] = str(out / 'scratch' / 'matplotlib')
    started = time.monotonic()
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        rows, profiles = [], {}
        for panel, binding in spec['joint_results'].items():
            result = read(checked(binding))
            assert result['status'] == 'complete'
            entries = result['result']['results']
            assert len(entries) == 48
            for name, profile_binding in entries.items():
                profile = read(checked(profile_binding))
                profiles[name] = profile
                assert len(profile['metrics']) == 8
                for metric, values in profile['metrics'].items():
                    p = values['Pearson']
                    interval = p['descriptive95'] or [None, None]
                    rows.append(dict(panel=panel, profile=name, metric=metric,
                        queries=values['queries'], Pearson=p['point'],
                        descriptive95_low=interval[0], descriptive95_high=interval[1],
                        status=p['status'], invalid_resamples=p['invalid_resamples'],
                        replicates=p['replicates'], source=profile_binding['path'],
                        source_sha256=profile_binding['sha256']))
        assert len(rows) == 768
        csv_path = retained / 'all-768-correlations.csv'
        with csv_path.open('w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        budgets = [15, 100, 250, 1000, 2000, 10000]
        fig, axes = plt.subplots(1, 2, figsize=(10.6, 4.3), sharey=True)
        for ax, panel, title in zip(axes, ('clean', 'fitted'),
                ('Unseen development queries (2,048)', 'Fitted diagnostic queries (512)')):
            for arm, label, color in [('beta0', 'Control', '#315c9b'),
                    ('beta025', 'Error feedback', '#b75035')]:
                p = profiles[f'{panel}-{arm}-head81920-compiled-depth4']
                values = [p['metrics'][f'recall-B{b}']['Pearson'] for b in budgets]
                y = [v['point'] for v in values]
                errors = [[v['point']-v['descriptive95'][0] for v in values],
                    [v['descriptive95'][1]-v['point'] for v in values]]
                ax.errorbar(budgets, y, yerr=errors, color=color, marker='o',
                    capsize=3, linewidth=1.5, label=label)
                coverage = p['metrics']['coverage']['Pearson']['point']
                ax.axhline(coverage, color=color, linestyle=':', alpha=.65,
                    label=label + ' coverage association')
            ax.axhline(0, color='#555555', linewidth=.7)
            ax.set_xscale('log')
            ax.set_xticks(budgets, [str(b) for b in budgets])
            ax.set_xlabel('Retrieval budget B')
            ax.set_title(title, fontsize=11)
            ax.grid(alpha=.15)
        axes[0].set_ylabel('Pearson r: reconstruction error vs recovery')
        axes[0].set_ylim(-.68, .12)
        axes[1].legend(fontsize=8, loc='upper right')
        fig.suptitle('P1: error tracks coverage more strongly than tight retrieval', fontsize=13)
        fig.text(.5, .015, 'Final compiled depth 4; pointwise descriptive 95% intervals, 32,768 family draws. '
            'Association only; recovery is capped by coverage.', ha='center', fontsize=8)
        fig.tight_layout(rect=(0, .06, 1, .93))
        paths = [retained / ('p1r3-error-retrieval.' + ext) for ext in ('png', 'svg')]
        for p in paths:
            fig.savefig(p, dpi=180)
        plt.close(fig)
        write(out / 'result.json', dict(status='complete', result=dict(
            all_correlations=bind(csv_path), figures=[bind(p) for p in paths],
            original_relations=768, inputs=spec['joint_results'], review=spec['joint_review'],
            scope='Presentation of existing reviewed original diagnostics. No new outcomes, '
                'resampling, scientific choices or promotion tests.'),
            elapsed_seconds=time.monotonic()-started))
    except BaseException as exc:
        write(out / 'result.json', dict(status='failed', error=str(exc),
            traceback=traceback.format_exc(), scientific_rejection=False,
            elapsed_seconds=time.monotonic()-started))
        raise


if __name__ == '__main__':
    main(sys.argv[1])
