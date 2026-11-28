"""Persist the hierarchy findings without changing numerical registrations."""
from .common import *
import csv


def refresh():
    records = []
    for path in sorted((ROOT/'hierarchy').glob('*/window-ceilings-v1.json')):
        value = read(path)
        if value.get('status') == 'complete':
            records.append((path, value))
    if not records:
        return []
    rows, events = [], []
    lines = ['# Window boundaries and the loading tradeoff', '',
        'These are new window measurements on retained frozen A4M small 2D maps. '
        'Each dataset uses 4,096 exposed development queries and 1M clean references. '
        'One hierarchy is constructed from 16,384 independent alignment-fit coordinates. '
        'Coordinates never change. Coverage is the fraction of global source15 mass inside the loaded window; '
        'it is a ceiling on retrieval, not achieved recall.', '',
        '| Space / window | Mean source coverage [95% CI] | Mean loaded rows | p95 loaded rows | Zero coverage |',
        '|---|---:|---:|---:|---:|']
    for path, value in records:
        for key, cell in value['window_results'].items():
            group = cell['groups']['all']; ci = group['coverage']['ci95_percentile'][0]
            cov = group['coverage']['mean'][0]
            label = f"{2**cell['depth']} windows" + (' + overlap' if cell['halo'] else '')
            lines.append(f"| {value['dataset']} / {label} | {100*cov:.2f}% [{100*ci[0]:.2f}, {100*ci[1]:.2f}] | "
                         f"{group['payload_mean']:,.0f} | {group['payload_quantiles'][4]:,.0f} | {100*group['zero_coverage_fraction']:.2f}% |")
            for cohort, g in cell['groups'].items():
                rows.append(dict(dataset=value['dataset'], window=key, cohort=cohort, queries=g['queries'],
                    coverage=g['coverage']['mean'][0], ci_low=g['coverage']['ci95_percentile'][0][0],
                    ci_high=g['coverage']['ci95_percentile'][0][1], payload_mean=g['payload_mean'],
                    payload_p95=g['payload_quantiles'][4], payload_p99=g['payload_quantiles'][5],
                    zero_coverage=g['zero_coverage_fraction'], half_coverage=g['at_least_half_fraction'],
                    ninety_coverage=g['at_least_ninety_fraction'], evidence=str(path)))
        a = value['window_results']['d8-halo0']['groups']['all']
        b = value['window_results']['d8-halo0.125']['groups']['all']
        finding = (f"At 256 windows, {value['dataset']} retains {100*a['coverage']['mean'][0]:.2f}% of source15 mass "
                   f"with {a['payload_mean']:,.0f} mean loaded rows. Fixed overlap raises coverage to "
                   f"{100*b['coverage']['mean'][0]:.2f}% with {b['payload_mean']:,.0f} rows. "
                   f"The overlap p95 payload is {b['payload_quantiles'][4]:,.0f} rows.")
        lines += ['', finding, '', f"[Full results, boundary cohorts and truth-selected ancestor costs]({path}) · "
                  f"[Unchanged map quality/geometry profile]({value['inherited_map_profile']['path']})."]
        events.append((str(path), f"### {value['dataset']} — fixed-window coverage\n\n"
            f"**What did we test?** Fixed spatial windows and overlap on a frozen map. "
            f"**What changed?** Only loaded membership; coordinates stayed fixed. "
            f"**What did we learn?** {finding} "
            f"**How certain?** 2,000 family-bootstrap intervals condition on these fits and 4,096 exposed queries; "
            f"the descriptive cross-dataset difference is not an independent fit replicate. "
            f"**Unanswered:** Whether new local geometry and unseen insertion recover more of this retained mass, "
            f"and at what complete placement cost. **Distinguishing observation:** Compare frozen global and local "
            f"coordinates within the same loaded windows, then measure separate overlap and insertion effects. "
            f"[Evidence]({path}).\n"))
    lines += ['', '![Window coverage and loading](figures/hierarchy-window-ceilings.svg)', '', '## What this changes', '',
        'The two spaces have different boundary losses at the same nominal window count. Overlap buys coverage '
        'with roughly twice the average loading at the finest level, and a larger loading tail. This supports '
        'keeping seam/coverage measurements alongside local-detail scores. It does not establish that overlap '
        'repairs chart-coordinate discontinuities or improves ranking.', '',
        'Validity: frozen identities, root coverage, ancestor nesting and overlap inclusion pass. '
        'Mechanism: window exclusion is isolated from coordinate changes. Utility: coverage/loading tradeoffs '
        'and boundary/interior distributions are measured. Promotion: not assessed.', '',
        'The first two execution attempts stopped at a shape assertion: the inherited array contains a larger '
        'reference prefix. A prospectively registered adapter selects the declared first 1M rows; no window '
        'outcomes had been produced, and all parameters and gates stayed fixed. Both failures remain charged.', '',
        'Warm routing timers exclude map inference, source lookup and loading, so they are not end-to-end '
        'placement timings. Truth-selected ancestors are oracle diagnostics. Global quality, density and '
        'movement remain those of the bound retained map; there is no new geometry claim.', '',
        '[Complete per-cohort table](hierarchy-window-ceilings.csv) · [Plan and next investigations](hierarchy-plan.md)', '']
    (DOCS/'hierarchy-window-report.md').write_text('\n'.join(lines))
    with (DOCS/'hierarchy-window-ceilings.csv').open('w') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, len(records), figsize=(10, 4), squeeze=False)
    for ax, (_, value) in zip(axes[0], records):
        for halo, marker, title in [(0, 'o', 'Owner / ancestors'), (.125, 's', 'Fixed overlap')]:
            cells = [c for c in value['window_results'].values() if c['halo'] == halo]
            cells.sort(key=lambda c: c['depth'], reverse=True)
            g = [c['groups']['all'] for c in cells]
            x = [a['payload_mean'] for a in g]; y = [100*a['coverage']['mean'][0] for a in g]
            low = [v-100*a['coverage']['ci95_percentile'][0][0] for v,a in zip(y,g)]
            high = [100*a['coverage']['ci95_percentile'][0][1]-v for v,a in zip(y,g)]
            ax.errorbar(x, y, yerr=[low,high], marker=marker, label=title)
        ax.set_xscale('log'); ax.set_ylim(0,102); ax.set_title(value['dataset'])
        ax.set_xlabel('Mean references loaded'); ax.set_ylabel('Global source15 coverage (%)')
        ax.grid(alpha=.2); ax.legend(fontsize=8)
    fig.suptitle('Fixed coordinates: window coverage is a ceiling, not recall')
    fig.tight_layout()
    for suffix in ['svg','png']:
        fig.savefig(DOCS/'figures'/('hierarchy-window-ceilings.'+suffix), dpi=160)
    plt.close(fig)
    return events
