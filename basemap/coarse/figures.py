"""Standalone figures from already reported scalar estimates and intervals."""
from pathlib import Path
from .io import read, write, checked, bind


def coarse_comparison(root, roster, spec):
    """Render named published profiles; never open vectors or coordinates."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    root = Path(root)
    output = root / 'figures' / spec['name']
    output.mkdir(parents=True, exist_ok=True)
    groups = spec['profiles']
    sources = spec['datasets']
    metrics = [('R0.1%', 'Recall at 0.1% (higher is better)'),
               ('R1%', 'Recall at 1% (higher is better)'),
               ('tail10%', 'Neighbors beyond 10% (lower is better)')]
    reports = {g['report']['path']: read(checked(g['report'])) for g in groups}
    values = []
    fig, axes = plt.subplots(len(sources), 3, figsize=(13.5, 8.0), squeeze=False)
    colors = ['#2166ac', '#d95f02']
    markers = ['o', 's']
    for row, source in enumerate(sources):
        for column, (metric, title) in enumerate(metrics):
            ax = axes[row, column]
            for index, group in enumerate(groups):
                report = reports[group['report']['path']]
                for tier, references in enumerate([2000000, 4000000]):
                    key = f'{source}/{group["arm"]}/{references}'
                    estimate = report['records'][key][metric]
                    point = estimate['point'] * 100
                    low, high = [v * 100 for v in estimate['ci95']]
                    assert low <= point <= high
                    y = index + (-.13 if tier == 0 else .13)
                    ax.plot([low, high], [y, y], color=colors[tier], linewidth=1.4)
                    ax.plot(point, y, marker=markers[tier], color=colors[tier],
                            markersize=4.6, linestyle='none')
                    values.append(dict(dataset=source, references=references,
                                       label=group['label'], arm=group['arm'],
                                       metric=metric, point_percent=point,
                                       ci95_percent=[low, high], report=group['report']))
            ax.set_yticks(range(len(groups)))
            ax.set_yticklabels([g['label'] for g in groups] if column == 0 else [])
            ax.set_ylim(len(groups) - .5, -.5)
            ax.set_title(title, fontsize=10)
            ax.grid(axis='x', alpha=.22)
            ax.tick_params(labelsize=9)
            ax.spines[['top', 'right']].set_visible(False)
            ax.set_xlabel('Percent', fontsize=9)
            if column == 0:
                ax.set_ylabel(source.upper(), fontsize=11, labelpad=12)
    legend = [Line2D([0], [0], marker=markers[i], color=colors[i],
                     label=label, linewidth=1.4, markersize=5)
              for i, label in enumerate(['2M references', '4M references'])]
    fig.legend(handles=legend, loc='upper right', ncol=2, frameon=False,
               bbox_to_anchor=(.99, 1.0))
    fig.suptitle(spec['title'], x=.02, ha='left', fontsize=14)
    fig.text(.02, .015, spec['footnote'], ha='left', va='bottom', fontsize=8)
    fig.tight_layout(rect=(0, .07, 1, .94))
    fig.savefig(output / 'comparison.svg', metadata={'Creator': 'basemap.coarse.figures'})
    fig.savefig(output / 'comparison.png', dpi=170)
    plt.close(fig)
    write(output / 'plotted-scalars.json', dict(values=values, spec=spec,
          scope='Only saved reported point estimates and intervals; no new estimation, selection or raw-data access.'))
    write(output / 'manifest.json', dict(status='complete', plotted_scalar_count=len(values),
          files={name: bind(output / name) for name in ['comparison.svg', 'comparison.png', 'plotted-scalars.json']},
          scope='Descriptive visualization; overlapping point intervals do not replace paired contrast tests.'))
