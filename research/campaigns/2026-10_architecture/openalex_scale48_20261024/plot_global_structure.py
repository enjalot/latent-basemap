"""Show broad-ordering tradeoffs and matched scale changes without a composite."""
from .common import *
from .stage_benchmarks import job
from .scheduler_phase_v3 import validate
import numpy as np
import csv
import sys


def stage():
    identifier = 'global-structure-figures-v1'
    job(identifier, [PYTHON, '-m', MODULE+'.plot_global_structure', 'run'], seconds=120,
        threads=1, memory=3, disk=.03, dependencies=[ROOT/'reports/global-structure-contrasts-v1.json'],
        outputs=[ROOT/'reports/global-structure-figures-v1.json'], priority=94)
    validate(read(ROOT/'specs'/(identifier+'.job.json')), read(ROOT/'campaign.json'))


def run():
    from . import metric_inventory_v3
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    metric_inventory_v3.run()
    pointer = read(ROOT/'reports/metric-inventory-v3-latest.json')
    inventory = read(pointer['inventory']['path'])
    records = {r['summary']['path']: r for r in inventory['scores']}
    comparisons = read(ROOT/'reports/global-structure-contrasts-v1.json')
    reg = read(comparisons['registration']['path'])
    maps = []
    for rb in reg['map_registrations']:
        assert bind(rb['path']) == rb
        rp = Path(read(rb['path'])['output']); m = read(rp)
        assert m['status'] == 'complete'
        rec = records[m['score']['path']]
        assert rec['global_structure'] == bind(rp)
        maps.append((m, rec))
    plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False,
                         'svg.fonttype': 'none', 'font.family': 'DejaVu Sans'})
    colors = {'N2':'#35699a', 'U2-d':'#ba6b32', 'U2-n60':'#608444'}
    markers = {524288:'o', 2000000:'s', 4000000:'D'}
    names = {'jina-fineweb-en':'Fineweb', 'jina-multilingual':'Multilingual',
        'minilm-mix':'MiniLM mixed', 'minilm-wikipedia-en':'MiniLM Wikipedia',
        'monet-clip':'Image CLIP', 'monet-dino-full':'Image DINO',
        'monet-dino-pca768':'Image DINO PCA', 'openalex-denseon':'OpenAlex'}
    selected = [(m, r) for m, r in maps if m['family'] == 'canonical_benchmark'
                and m['reference_panel'] == 'ref-heldout' and m['model'] in colors]
    fig, axes = plt.subplots(2, 4, figsize=(14, 8))
    rows, artifacts = [], []
    for ax, ds in zip(axes.flat, sorted(names)):
        for method, color in colors.items():
            cells = sorted([(m, r) for m, r in selected if m['dataset'] == ds and m['model'] == method],
                           key=lambda x:x[0]['training_support_rows'])
            xs, ys = [], []
            for m, r in cells:
                view = next(v for v in m['views'] if v['view'] == 'whole_reference')
                x, y = 100*r['retrieval']['means'][0], 100*view['family_summary']['mean'][0]
                xs.append(x); ys.append(y)
                ax.scatter(x, y, color=color, marker=markers[m['training_support_rows']], s=43, zorder=3)
                rows.append(dict(dataset=ds, method=method, training_rows=m['training_support_rows'],
                    reference_count=m['reference_count'], B15=r['retrieval']['means'][0],
                    triplet_agreement=view['family_summary']['mean'][0],
                    triplet_margin_1pct=view['family_summary']['mean'][3],
                    source_gap_weighted_triplet=view['family_summary']['mean'][4],
                    within_query_distance_spearman=view['family_summary']['mean'][5],
                    score_path=m['score']['path'], global_report=r['global_structure']['path']))
            ax.plot(xs, ys, color=color, linewidth=.9, alpha=.65)
        ax.axhline(50, color='.6', linewidth=.7, linestyle=':')
        ax.set_title(names[ds]); ax.grid(alpha=.12)
        ax.set_xlabel('B15 recall (%)')
    for ax in axes[:, 0]:
        ax.set_ylabel('Broad triplet agreement (%)')
    handles = [Line2D([0], [0], color=c, label=m) for m, c in colors.items()]
    handles += [Line2D([0], [0], color='.4', linestyle='none', marker=m, label={524288:'512K',2000000:'2M',4000000:'4M'}[n]) for n, m in markers.items()]
    fig.legend(handles=handles, loc='upper center', bbox_to_anchor=(.5, .945), ncol=6, frameon=False)
    fig.suptitle('Local retrieval and broad ordering measure different properties', fontsize=15, y=.99)
    fig.text(.065, .035, 'Canonical maps; the same heldout 1M references within each dataset. Lines connect increasing training sizes.\n'
        'B15 uses all 4,096 public queries. Broad ordering uses 256 shared queries × 128 fixed random reference pairs; map ties receive half credit.\n'
        'These points are descriptive. Paired conditional intervals and source-margin sensitivity are in the accompanying contrast CSV.\n'
        'Only completed, bound maps in this snapshot are shown; other 4M fits and evaluations are still running.', fontsize=9, color='.3')
    fig.subplots_adjust(left=.065, right=.985, top=.86, bottom=.22, hspace=.40, wspace=.30)
    for ext in ['png', 'svg']:
        p = ROOT/'delivery'/('canonical-local-global-v1.'+ext); fig.savefig(p, dpi=170, bbox_inches='tight', pad_inches=.15); artifacts.append(bind(p))
    plt.close(fig)
    fig, axes = plt.subplots(1, 3, figsize=(12.5, 5.7))
    reference_names = {1000000:'1m-projection',2000000:'2m-projection',4000000:'4m',8000000:'8m'}
    for suffix, label, color in [('cold1000-s42', 'Cold', '#35699a'),
                                ('cold1000-fermi-u65536-s42', 'Occupancy', '#ba6b32')]:
        means, lower, upper = [], [], []
        for n, prefix in reference_names.items():
            name = 'reference'+prefix+'-N2-fixed512-'+suffix
            hits = [m for m, _ in maps if m['model'] == name and m['placement'] == 'querygeometry_source15_r1']
            assert len(hits) == 1
            v = next(v for v in hits[0]['views'] if v['view'] == 'fixed_first1m')['family_summary']
            means.append(v['mean']); lower.append(v['ci95'][0]); upper.append(v['ci95'][1])
        mean, lo, hi = map(np.asarray, [means, lower, upper])
        for ax, j, title in zip(axes, [0,3,5], ['Triplet agreement', 'Triplet agreement: source gap >1%', 'Within-query distance Spearman']):
            ax.plot([1,2,4,8], mean[:,j], 'o-', color=color, label=label, markersize=4)
            ax.fill_between([1,2,4,8], lo[:,j], hi[:,j], color=color, alpha=.12)
            ax.set_xscale('log', base=2); ax.set_xticks([1,2,4,8], ['1M','2M','4M','8M'])
            ax.set_xlabel('Fitted reference population'); ax.set_title(title, fontsize=10); ax.grid(alpha=.12)
    fig.legend(*axes[0].get_legend_handles_labels(), loc='upper center', bbox_to_anchor=(.5,.92), ncol=2, frameon=False)
    fig.suptitle('Track broad geometry on the same first-million points', fontsize=14, y=.99)
    fig.text(.065, .035, 'OpenAlex, fixed 2M coarse source support and 512 owners. The same 256 queries and first-1M reference pairs are reused at every size.\n'
        'Shading shows pointwise query-family intervals conditional on these fixed pairs; it excludes fit-seed and reference-sampling uncertainty.\n'
        'Whole-universe triplet results use different sampled reference pairs and are kept separately in the metric inventory.\n'
        'Absolute intervals largely overlap here; paired adjacent-scale differences are available in the contrast CSV.', fontsize=9, color='.3')
    fig.subplots_adjust(left=.065, right=.985, top=.79, bottom=.27, wspace=.30)
    for ext in ['png','svg']:
        p = ROOT/'delivery'/('reference-fixed-pair-geometry-v1.'+ext); fig.savefig(p, dpi=170, bbox_inches='tight', pad_inches=.15); artifacts.append(bind(p))
    plt.close(fig)
    p = ROOT/'delivery/canonical-local-global-v1.csv'
    with p.open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    artifacts.append(bind(p))
    write(ROOT/'reports/global-structure-figures-v1.json', dict(status='complete', inventory=pointer['inventory'],
        contrasts=bind(ROOT/'reports/global-structure-contrasts-v1.json'), artifacts=artifacts,
        canonical_heldout_conditions=len(rows), source=bind(Path(__file__)), completed_utc=now()))


if __name__ == '__main__':
    {'stage': stage, 'run': run}[sys.argv[1]]()
