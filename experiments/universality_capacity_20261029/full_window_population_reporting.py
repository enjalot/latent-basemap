"""Unbound report of fixed-window full-population outcomes and cost limits."""
from .common import *
from .window_population_reporting import interval


def refresh():
    reg=ROOT/'registrations/hierarchy-full-window-population-v1.json'
    if not reg.exists():return []
    r=read(reg);f=r['forecasts'];events=[];lines=['# Fixed charts at the full unseen populations','',f'[Design](full-window-population-proposal.md) · [Registration]({reg}) · [Window synthesis](window-synthesis.md) · [Accounting](resource-accounting.md)','',
        'H22 freezes the dense H20 2D/3D maps and original 16-window overview. It extends the same clean unseen populations to 6,275,644 OpenAlex and 69,722,800 MONET points. Every overlapping four-million reference coordinate, overview coordinate and owner must remain exactly unchanged. No map is refitted when points arrive.','',
        'Both new four-million profiles and full-population profiles use the inherited CPU-float64 source targets. The earlier GPU-float32 target comparison is an explicitly separate arithmetic bridge. Fixed-old-four-million targets at full competition isolate crowding from replacement of the source-neighbor set. Exactly the same 1,024 exposed density families are used.','',
        f"Full new bounds: {f['new_cpu_core_hours_bound']:.3f} CPU-core hours, {f['new_gpu_stage_hours_bound']:.3f} GPU-stage hours and {f['new_retained_gib_bound']:.3f} GiB. Full coordinates remain in ordinary bounded worker RAM. The entire integrated projection/evaluation GPU lease is charged, including dependent CPU scoring; occupancy is not GPU utilization. Completed profiles persist; an interrupted RAM projection has no automatic replay.",'']
    if (DOCS/'figures/full-window-population.svg').exists():lines += ['![Frozen charts at four million and the full clean populations](figures/full-window-population.svg)','', 'Filled points use current source neighbors; hollow points retain the old four-million targets. Each dataset has its own population span. Lines connect measured endpoints and do not estimate an intervening scaling law.','']
    for ds,title in [('openalex','OpenAlex'),('monet','MONET')]:
        out=ROOT/'hierarchy'/ds/'full-window-population-v1';n=r['counts'][ds];lines+=['## '+title,'']
        cost=out/'projection-cost.json'
        if cost.exists():
            c=read(cost);lines += [f"Full-projection cost gate: **{c['status']}**, {c['forecast_remaining_seconds']:.1f}s forecast against {c['available_seconds']:.1f}s remaining. [Timing-only forecast]({cost}).",'']
        p=out/'full-attempt.json'
        if p.exists():lines += [f"Full-population scientific status: **{read(p)['scientific_status']}**. [Attempt and component outcomes]({p}).",'']
        else:
            live=out/'live.json'
            if live.exists():
                current=read(live);lines += [f"Current stage: **{current['status']}**; {current.get('rows_completed',n):,} reference rows processed. [Machine progress]({live}).",'']
            else:lines += ['Full-population result pending.','']
        p=out/'projection.json'
        if p.exists():
            v=read(p);lines += [f"All {n:,} reference coordinates passed finite/source/family checks; all four million overlapping root/local coordinates and owners match exactly. Source loading {v['source_read_seconds']:.1f}s; root/routing/two-dimension kernel {v['kernel_seconds']:.1f}s. [Hashes and invariance evidence]({p}). Coordinates were held in RAM, not retained as a full export.",'']
        lines += ['| References / targets | Map | B15, % | B250, % | B2000, % | Zero B15, % | Coverage, % |','|---|---|---|---|---|---|---|']
        for count,target,label in [(4000000,'current','4M / current'),(n,'current','Full / current'),(n,'fixed4000000','Full / fixed 4M')]:
            for dim in (2,3):
                p=out/f'{count}-d{dim}-{target}.json'
                if not p.exists():lines.append(f'| {label} | {dim}D | Pending or unresolved | — | — | — | — |');continue
                g=read(p)['groups']['all'];a=g['recall_uncertainty']['mean'];lines.append(f"| [{label}]({p}) | {dim}D | {100*a[0]:.3f} | {100*a[1]:.3f} | {100*a[2]:.3f} | {100*g['zero_recovery_fraction'][0]:.3f} | {100*g['coverage_uncertainty']['mean'][0]:.3f} |")
        lines += ['','Full linked profiles include absolute intervals, six budgets, tails, inverse budgets, source excess, candidate counts, per-window density/collisions and original boundary cohorts. Fixed-target results are competition diagnostics, not current full-population nearest-neighbor recovery.','']
        p=out/'contrasts.json'
        if p.exists():
            v=read(p);lines += ['| Controlled change | B15, pp [95% CI] | B250 | B2000 |','|---|---|---|---|']
            for c in v['comparisons']:a=c['groups']['all'];lines.append(f"| {c['name']} | {interval(a,0)} | {interval(a,1)} | {interval(a,2)} |")
            lines += ['',f"[All conditional cohorts, dimension guards and unavailable comparisons]({p}); scientific status **{v['scientific_status']}**. Dimension utility guards remain the inherited ones; density and arithmetic sensitivity are descriptive.",''];selected=[c for c in v['comparisons'] if c['name'] in ('d3_fixed4m_target_competition','d3_total_population_change','dimension_current')];finding='; '.join(c['name']+' B15 '+interval(c['groups']['all'],0)+' pp; B2000 '+interval(c['groups']['all'],2)+' pp' for c in selected)
            events.append((str(p),f"### {title} — fixed native charts at the full unseen population\n\n**What did we test?** Dense2D/3D local charts among {n:,} clean unseen references, with matched CPU-float64 source targets. **What changed?** Candidate population; the map function, overview and all overlapping coordinates stayed fixed. **What did we learn?** {finding or 'No completed full comparison; inspect cost and missing cells.'} **How certain?** Exact overlapping-coordinate/rank checks and conditional intervals for the same1,024 exposed families; no fit/draw replication. **What remains unanswered?** Other partitions, serving populations and learned scale sharing; any cost-limited cell. **Distinguishing observation:** Fixed-target loss versus current-target replacement separates added competition from changed source neighborhoods. [Evidence]({p}).\n"))
        failures=[p for p in (ROOT/'jobs').glob('54-full-window-*-'+ds+'*/receipt.json') if read(p)['status']!='complete']
        if failures:lines += ['Failed attempts remain charged: '+', '.join(f'[{p.parent.name}]({p})' for p in failures)+'.','']
    lines += ['Validity, mechanism, utility and promotion remain distinct. These results concern fixed local charts with full-denominator coverage; they are not a single global metric, query-specific layout, static-index benchmark or production promotion.','']
    (DOCS/'full-window-population.md').write_text('\n'.join(lines));return events
