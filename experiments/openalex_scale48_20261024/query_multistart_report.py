"""Read-only presentation of both frozen R19 gates and their complete metrics."""
from .common import *
from . import query_multistart as experiment
import csv
import numpy as np


def run():
    records = []; scales = []; artifacts = []
    for n in [1000000, 4000000]:
        tag, prefix, rp, gp = experiment.paths(n)
        if not gp.exists():
            continue
        gate = read(gp); reg = read(rp)
        if reg['status'] != 'registered':
            scales.append(dict(reference_count=n, closed=True, gate=bind(gp))); continue
        assert gate['status'] == 'complete' and gate['registration'] == bind(rp)
        assert bind(gate['comparison']['path']) == gate['comparison']
        comparison = read(gate['comparison']['path'])
        name, panel = reg['parent_name'], reg['panel']
        assert reg['source_support_rows'] == 2000000
        base = ROOT/'scores'/name/experiment.BASELINE/panel/'summary.json'; baseline = read(base)
        assert baseline['status'] == 'complete'
        conditions = []
        for item in comparison['records']:
            sp = Path(item['score']['path']); score = read(sp)
            assert bind(sp) == item['score'] and score['global_recall'] == item['means']
            pp = ROOT/'placements'/name/item['name']/'dev_queries.00000000-4096.json'; p = read(pp)
            assert p['bitwise_independent_requests'] and not p['selection_uses_global_evaluation_truth']
            assert p['containment']['ownership_violations'] == p['containment']['outside_original_bounds'] == 0
            for j, label in enumerate(comparison['budget_labels']):
                records.append(dict(reference_count=n, reference_panel=panel, source_support_rows=2000000,
                    method=item['name'], metric=label, baseline=baseline['global_recall'][j],
                    candidate=item['means'][j], difference=item['differences'][j],
                    ci_low=item['ci95'][j][0], ci_high=item['ci95'][j][1],
                    primary=item['name'] == experiment.PRIMARY, score_path=str(sp)))
            conditions.append(dict(method=item['name'], means=item['means'], differences=item['differences'],
                ci95=item['ci95'], zero_fraction=item['zero_fraction'], placement=bind(pp),
                changed_queries=p['changed_queries'], movement_over_map15_scale_quantiles=p['movement_over_map15_scale_quantiles'],
                source_proxy_before=p['source_proxy_before'], source_proxy_after=p['source_proxy_after'],
                shared_four_start_producer_seconds=p['elapsed_seconds'], shared_four_start_worker_seconds=p['worker_seconds']))
        assert gate['loading_and_coverage_identical'] and gate['reference_density_metrics_unchanged']
        scales.append(dict(reference_count=n, reference_panel=panel, source_support_rows=2000000,
            registration=bind(rp), gate=bind(gp), comparison=gate['comparison'], baseline=bind(base),
            gate_components=gate['gate_components'], passed=all(gate['gate_components'].values()),
            conditions=conditions, baseline_recall=baseline['global_recall'],
            tile_differences=gate['tile_differences'], tile_ci95=gate['tile_ci95'],
            fixed_reference_density_reused=True, loading_and_coverage_bitwise_identical=True))
        artifacts.extend([bind(gp), gate['comparison']])
    assert records and len(scales) == 2 and all(s.get('passed') for s in scales)
    table = ROOT/'delivery/round19-query-multistart.csv'
    with table.open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(records[0])); writer.writeheader(); writer.writerows(records)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    labels = ['B15', 'B250', 'B2000', 'fraction_0.01pct', 'fraction_0.1pct', 'fraction_1pct']
    fig, axes = plt.subplots(2, 3, figsize=(12, 6.8), constrained_layout=True)
    keys = [(n, method) for n in [1000000, 4000000] for method in experiment.METHODS]
    for j, ax in enumerate(axes.flat):
        for y, (n, method) in enumerate(keys):
            r = next((r for r in records if r['reference_count'] == n and r['method'] == method and r['metric'] == labels[j]), None)
            if r:
                color = '#2368a0' if n == 1000000 else '#b74b21'
                ax.hlines(y, 100*r['ci_low'], 100*r['ci_high'], color=color, linewidth=2)
                ax.scatter(100*r['difference'], y, color=color, marker='o' if method == experiment.PRIMARY else 's', s=30)
        ax.axvline(0, color='gray', linewidth=.8)
        ax.set_yticks(range(4), ['1M · 2 starts', '1M · 4 starts', '4M · 2 starts', '4M · 4 starts'])
        ax.set_ylim(3.5, -.5); ax.set_title(labels[j].replace('fraction_', 'FFR ').replace('pct', '%'))
        ax.set_xlabel('Recall gain (percentage points)'); ax.grid(axis='x', alpha=.2)
        ax.spines[['top', 'right']].set_visible(False)
    fig.suptitle('Dispersed query starts versus the same two-sweep line-search baseline\n'
                 'Pointwise paired identity-family 95% intervals · both maps use 2M source support', fontsize=12)
    figures = []
    for suffix in ['png', 'svg']:
        p = ROOT/'delivery'/('round19-query-multistart.'+suffix); fig.savefig(p, dpi=150); figures.append(bind(p))
    plt.close(fig)
    lines = ['# Dispersed starts for independent query placement', '',
        'The four-start primary passes both frozen gates. All six retrieval budgets, matched uncertainty and tile-restricted results are retained. '
        'The 1M panel is heldout references; the 4M panel is a projection prefix. Both use 2M source support and the same 4,096 public development queries. '
        'These are two matched within-map improvements, not a nested-population scaling law or an actual 4M-support result.', '',
        '| References | Query placement | B15 | B2000 | FFR 0.1% | FFR 1% |',
        '|---:|---|---:|---:|---:|---:|']
    for s in scales:
        if s.get('closed'):
            continue
        for name, means in [('Original two-sweep line search', s['baseline_recall'])]+[(x['method'], x['means']) for x in s['conditions']]:
            lines.append(f"| {s['reference_count']:,} | {name} | "+' | '.join(f'{100*means[j]:.4f}%' for j in [0,2,4,5])+' |')
    lines += ['', '| References | Primary B15 gain | Paired 95% interval | Full gate |', '|---:|---:|---|---|']
    for s in scales:
        if s.get('closed'):
            continue
        p = next(x for x in s['conditions'] if x['method'] == experiment.PRIMARY)
        lines.append(f"| {s['reference_count']:,} | {100*p['differences'][0]:.4f} pp | "
                     f"[{100*p['ci95'][0][0]:.4f}, {100*p['ci95'][0][1]:.4f}] pp | {'Pass' if s['passed'] else 'Fail'} |")
    lines += ['', 'Up to four representatives are selected by farthest-first traversal of the same fifteen in-owner source anchors. '
        'Each receives the unchanged two-sweep, eight-direction optimizer; the original result is retained unless the owner-local source proxy strictly improves. '
        'This changes both starting position and the searched neighborhood. The [covering idea](https://www.cs.columbia.edu/~verma/classes/uml/ref/clustering_minimize_intercluster_distance_gonzalez.pdf) '
        'motivates the starts; its approximation guarantee does not apply to query recall.', '',
        'References, owner assignments and tile population remain fixed. Query placement replays independently under single and reversed requests. '
        'Queries can move substantially within their tile; no exported point crosses an original owner boundary. Reference density, shape and tissue therefore reuse the parent maps. '
        'Broader geometry, source-region agreement and source-distance excess receive separate diagnostics using the new query positions; their completion is tracked in the metric inventory.', '',
        '| References | Changed queries / 4096 | Four-start producer seconds | Worker seconds summed | 95th / maximum move in map15 radii |',
        '|---:|---:|---:|---:|---|']
    for s in scales:
        if s.get('closed'):
            continue
        p = next(x for x in s['conditions'] if x['method'] == experiment.PRIMARY); movement = p['movement_over_map15_scale_quantiles']
        lines.append(f"| {s['reference_count']:,} | {p['changed_queries']} | {p['shared_four_start_producer_seconds']:.2f} | "
                     f"{p['shared_four_start_worker_seconds']:.2f} | {movement[2]:.2f} / {movement[3]:.2f} |")
    lines += ['', 'The two-start checkpoint shares the four-start computation; these times must not be counted twice. '
        'They exclude reused source-anchor lookup, preparation and the preexisting line-search baseline. They are not single-request or end-to-end latency. '
        'Uncertainty uses 2,000 paired identity-family draws, conditional on fixed references and one optimizer seed. The public-development intervals do not adjust for adaptive method selection.', '',
        'The passed 4M gate activates the precommitted ten-map composition roster: two adaptive R7 maps plus cold, occupancy and two adaptive portfolios at each of actual 2M and 4M support. '
        'Every admitted composition remains in the comparison, irrespective of its result. Their outcomes are reported separately.', '',
        '![All six paired budget comparisons](round19-query-multistart.png)', '',
        '[All numeric comparisons](round19-query-multistart.csv) · [Metric definitions](metric-card.md)', '']
    doc = ROOT/'delivery/round19-query-multistart.md'; doc.write_text('\n'.join(lines))
    write(ROOT/'reports/round19-query-multistart-delivery-v1.json', dict(status='complete', scales=scales,
        evidence=artifacts, document=bind(doc), csv=bind(table), figures=figures,
        source=bind(Path(__file__)), delivery_only=True, protected_roles_opened=False, completed_utc=now()))
    print(json.dumps(dict(document=str(doc), scales=len(scales), metric_rows=len(records))))


if __name__ == '__main__':
    run()
