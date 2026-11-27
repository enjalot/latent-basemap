"""Unbound H50 synthesis on matched current-target full populations."""
from .common import *
from .chart_resolution_depth_reporting import interval


def refresh():
    reg=ROOT/'registrations/hierarchy-global-window-full-v1.json'
    if not reg.exists():return []
    events=[];r=read(reg)
    lines=['# Local/global tradeoffs depend on population and dataset','',
        '[Prospective design](global-window-full-plan.md) · [One-million comparison](global-window-bridge.md) · [Window synthesis](window-synthesis.md) · [Selected query examples](global-window-full-cases.html)','',
        'At the full populations, native windows improve tight recovery over the wide global3D map in both datasets. OpenAlex retains a clear broad-neighborhood penalty for windows. In MONET, the earlier broad penalty no longer appears as a resolved difference at69.7M: native maps improve B250 while B2000 remains unresolved. This does not establish broad-budget equivalence or reliable fine detail.','',
        'The comparison uses exactly matched query identities, family labels, CPU-FP64 source targets and full-population budgets at4M and each full clean population. All maps stay fixed. Global coordinates use the qualified CPU-FP32 path in both tiers; H45’s GPU one-million coordinates are not substituted into the population interaction.','',
        f'[Registration]({reg}). New bounds **0.533 CPU-core hours, zero GPU-stage hours and0.024GiB**. No new map, rank or source-vector computation. All constituent absolute outcomes were exposed before this paired exploratory analysis.','']
    if (DOCS/'figures/global-window-full-v1.svg').exists():lines+=['![Global and local maps as unseen populations grow](figures/global-window-full-v1.svg)','']
    for ds,title in [('openalex','OpenAlex'),('monet','MONET')]:
        p=ROOT/'hierarchy'/ds/'global-window-full-v1/contrasts.json';lines+=['## '+title,'']
        if not p.exists():lines+=['Comparison pending.',''];continue
        v=read(p);lines+=['| Population / map | B15, % | B250, % | B2000, % | Zero B15, % | Visible source mass, % |','|---|---:|---:|---:|---:|---:|']
        for row in v['profiles']:
            for name,binding in row['profiles'].items():
                a=read(Path(binding['path']));g=a['readouts']['current'] if name=='global' else a['groups']['all'];m=g['recall_uncertainty']['mean']
                coverage=g.get('mean_coverage',g.get('coverage_uncertainty',{}).get('mean',[None])[0])
                lines.append(f'| [{row["references"]:,} / {name}]({binding["path"]}) | {100*m[0]:.3f} | {100*m[1]:.3f} | {100*m[2]:.3f} | {100*g["zero_recovery_fraction"][0]:.3f} | {100*coverage:.3f} |')
        full=v['profiles'][-1];assert full['references']==v['populations'][-1]
        lines+=['','| Full-population map | Queries unable to recover half the target mass, % | Median budget among reachable queries | 90th-percentile budget among reachable queries |','|---|---:|---:|---:|']
        severity=[]
        for name,binding in full['profiles'].items():
            a=read(checked(binding));g=a['readouts']['current'] if name=='global' else a['groups']['all'];inv=g['inverse_budget'];j=inv['targets'].index(.5)
            if name=='global':
                assert inv['unreachable_fraction'][j]==0 and inv['quantile_levels']==[.1,.5,.9,.95,.99]
                quant=[row[j] for row in inv['quantiles']]
            else:quant=inv['reached_only_quantiles'][j]
            lines.append(f'| {name} | {100*inv["unreachable_fraction"][j]:.3f} | {quant[1]:,.1f} | {quant[2]:,.1f} |')
            gap=g['distance_excess_top15'];severity.append(f'| {name} | {gap["mean"]:.4f} | {gap["p50"]:.4f} | {gap["p95"]:.4f} | {gap["p99"]:.4f} |')
        lines+=['',
            'An unreachable query lacks enough source-neighbor mass inside its window, even if every eligible map point is inspected. Required-budget quantiles exclude those queries for native maps; their apparently lower median cannot be read as an unconditional advantage. These are retained empirical summaries on1,024 queries, with no new confidence interval or adequacy threshold.','',
            '| Full-population map | Mean clipped source-distance excess | Median | 95th percentile | 99th percentile |','|---|---:|---:|---:|---:|',*severity,'',
            'Source-distance excess is max(0, returned point’s source cosine distance minus the query’s source15 cutoff), pooled across the15 returned map neighbors per query. Zeros remain in every summary. Its units are cosine distance, not a fraction of mistakes or a semantic label. Global excess uses FP64 arithmetic; native excess uses FP32, so these original descriptive summaries remain separate and are excluded from paired effects. Tail percentiles describe the15,360 returned pairs, which are not independent observations.','']
        lines+=['','| Full native minus global | B15, pp [95% CI] | B250 | B2000 | Original guards |','|---|---|---|---|---|']
        for c in v['comparisons']:
            if not c['primary']:continue
            g=c['groups']['all'];gates=', '.join(k+': '+('passed' if flag else 'not passed') for k,flag in c['registered_utility'].items())
            lines.append('| '+c['name'].split('_')[1]+' | '+' | '.join(interval(g,i) for i in range(3))+' | '+gates+' |')
        lines+=['','| Change in native/global advantage,4M→full | B15, pp [95% CI] | B250 | B2000 |','|---|---|---|---|']
        for c in v['comparisons']:
            if c['kind']=='interaction':lines.append('| '+c['name'].split('_')[0]+' | '+' | '.join(interval(c['groups']['all'],i) for i in range(3))+' |')
        lines+=['',f'[Every paired budget, zero-tail, coverage, inverse-reachability, eligible-count and source/overview cohort contrast]({p}). Original linked profiles preserve absolute tails and density/collisions.','',
            'A positive population interaction means the local/global difference improves; it does not mean either map’s absolute recovery improves. Current nearest source neighbors change with population. Added competition and neighbor replacement are not separated by this cross-system interaction.','',
            f'[Ten fixed-rule illustrative selections]({v["cases"]["path"]}) include target IDs/weights, exact rank intervals, source cutoff and both map-neighbor lists. Largest-effect/coverage examples are not prevalence estimates; duplicate selections remain explicit and no semantic labels are invented.','']
        findings='; '.join(c['name'].split('_')[1]+' B15 '+interval(c['groups']['all'],0)+'pp, B2000 '+interval(c['groups']['all'],2)+'pp' for c in v['comparisons'] if c['primary'])
        events.append((str(p),f'### {title} — matched full-population global and local maps\n\n**What did we test?** Frozen wide global3D versus native16/64 at exactly matched4M/full clean populations. **What changed?** New paired analysis of existing qualified outputs; no refit or new ranks. **What did we learn?** {findings}. **How certain?** Exact query/family/target/budget identities and conditional family intervals; all source profiles were previously exposed. **What remains unanswered?** Full-population pure visibility versus geometry, unequal training/support/compute and genuinely shared learned scales. **Distinguishing observation:** A matched full-population visibility-only control would separate exclusion from within-window geometry; the existing current-target interaction establishes population dependence without that attribution. [Evidence]({p}).\n'))
    lines+=['**Validity:** exact identity and inherited rank/source/coordinate checks pass in both datasets. **Mechanism:** the complete-system tradeoff depends on population and dataset; fitting, routing, visibility and insertion remain bundled. **Utility:** the complete original combined guard is not passed by any full native/global comparison. OpenAlex fails on a resolved broad loss; MONET remains too uncertain to establish its narrow broad-preservation margin. **Promotion:** not assessed.','',
        'Global source-distance excess uses FP64 cosine and native excess FP32. Both descriptive panels remain available, but that auxiliary feature is excluded from paired effects. Main source targets and map ranks are matched. Movement between unrelated frames and a causal timing ratio are not inferred. [Whole insertion costs](tapered-root-bulk.md) · [Full static index costs](full-window-lookup.md) · [Resident lookup results](resident-windows.md).','']
    (DOCS/'global-window-full.md').write_text('\n'.join(lines));return events
