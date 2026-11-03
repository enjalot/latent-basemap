"""Static, exportable figures keeping transductive and unseen results separate."""
from .common import *
from .readout import load_score
from .scale_readout import load as load_scale
from experiments.benchmark_20261019.review_development_reports import bootstrap
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import csv


def run():
    rp = ROOT/'registrations/frontier-figure-v1.json'
    reg = read(rp)
    groups = np.load(ROOT/'data/legacy255k/query_families.i64.npy')
    records = []
    for item in reg['transductive']:
        s, a, binding = load_score(item['name'])
        fit = read(s['fit']['path']) if s['fit'] else None
        partition = read(fit['partition']['path']) if fit else None
        records.append(dict(**item, score=binding, recall=a.mean(axis=0), values=a,
            ci=np.array([bootstrap(a[:, j], groups) for j in range(3)]),
            loaded=partition['query_loaded_reference_count']['mean'] if partition else 250000,
            coverage=partition['query_reference_source15_coverage']['mean'] if partition else 1.))
    fig, axes = plt.subplots(2, 2, figsize=(15, 11), layout='constrained')
    fig.suptitle('OpenAlex: fixed tiles and local relayout', fontsize=19, fontweight='bold')
    ax = axes[0, 0]
    for r in records:
        x, y = 100*r['recall'][2], 100*r['recall'][0]
        marker = '^' if r.get('dimension', 2) == 3 else 'o'
        ax.scatter(x, y, color=r['color'], marker=marker, s=65, zorder=3)
        ax.annotate(r['label'], (x, y), xytext=tuple(r['offset']), textcoords='offset points', fontsize=8,
                    arrowprops=dict(arrowstyle='-', color=r['color'], lw=.6))
    ax.axhline(27, color='#888888', lw=1, ls='--')
    ax.set(xlabel='B2000 recall (%)', ylabel='B15 recall (%)', title='Transductive: all 5,000 queries / 250K references')
    ax.set_xlim(64.5, 71.2)
    ax.set_ylim(5, 37)
    ax.grid(alpha=.15)
    ax = axes[0, 1]
    for r in records:
        y = 100*r['recall'][0]
        err = np.array([[y-100*r['ci'][0, 0]], [100*r['ci'][0, 1]-y]])
        ax.errorbar(r['loaded'], y, yerr=err, fmt='^' if r.get('dimension', 2) == 3 else 'o',
                    color=r['color'], markersize=6, capsize=2)
    ax.axhline(27, color='#888888', lw=1, ls='--')
    ax.set_xscale('log')
    ax.set(xlabel='Mean references in query tile (log scale)', ylabel='B15 recall (%)', title='Tile loading versus tight-neighbor recovery')
    ax.set_ylim(5, 37)
    ax.grid(alpha=.15)
    ax = axes[1, 0]
    unseen = []
    for item in reg['unseen']:
        s, a = load_scale(item['path'])
        value = a['recall'].mean(axis=0)
        unseen.append(dict(**item, score=bind(item['path']), recall=value.tolist()))
        x, y = 100*value[2], 100*value[0]
        ax.scatter(x, y, color=item['color'], s=65)
        ax.annotate(item['label'], (x, y), xytext=tuple(item['offset']), textcoords='offset points', fontsize=8,
                    arrowprops=dict(arrowstyle='-', color=item['color'], lw=.6))
    ax.set(xlabel='B2000 recall (%)', ylabel='B15 recall (%)', title='Unseen: 2M fitted support / 4,096 queries / 1M references')
    ax.set_xlim(54, 64)
    ax.set_ylim(2, 15)
    ax.grid(alpha=.15)
    ax = axes[1, 1]
    for r in records:
        if r.get('cdf'):
            value = np.sort(100*r['values'][:, 0])
            ax.step(value, np.arange(1, len(value)+1)/len(value), label=r['label'], color=r['color'], lw=1.6)
    ax.set(xlabel='Per-query B15 recall (%)', ylabel='Fraction of queries at or below recall',
           title='Transductive query distribution', xlim=(0, 100), ylim=(0, 1))
    ax.legend(fontsize=8, loc='lower right')
    ax.grid(alpha=.15)
    footer = ('Exposed development results; panels use different identities and reference counts. Triangle: separate 3D voxel result.\n'
              'B15/B2000 use unchanged source-top15 mass denominators. Intervals: pointwise identity-family bootstrap; not selection-adjusted.')
    fig.supxlabel(footer, fontsize=9)
    for ext in ('png', 'svg', 'pdf'):
        fig.savefig(ROOT/'delivery'/f'frontier-v2.{ext}', dpi=180)
    plt.close(fig)
    out = []
    for r in records:
        out.append({key: (value.tolist() if isinstance(value, np.ndarray) else value)
                    for key, value in r.items() if key != 'values'})
    write(ROOT/'reports/frontier-figure-v2.json', dict(status='complete', transductive=out, unseen=unseen,
        registration=bind(rp), source=bind(Path(__file__)), layout_revision='More axis headroom after visual inspection found annotations crossing the top title; numbers and registered inputs unchanged.', completed_utc=now()))
    with (ROOT/'delivery/frontier-v2.csv').open('w') as f:
        writer = csv.writer(f)
        writer.writerow(['track', 'case', 'dimension', 'B15_percent', 'B250_percent', 'B2000_percent', 'mean_loaded_refs'])
        for r in records:
            writer.writerow(['transductive250K', r['label'], r.get('dimension', 2), *[100*v for v in r['recall']], r['loaded']])
        for r in unseen:
            writer.writerow(['unseen1M', r['label'], 2, *[100*v for v in r['recall'][:3]], ''])
    print('FRONTIER FIGURE READY', flush=True)


if __name__ == '__main__':
    run()
