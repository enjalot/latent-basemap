"""Unbound report of finer-window full-population contrasts."""
from .common import *
from .window_population_reporting import interval


def refresh():
    reg=ROOT/'registrations/hierarchy-finer-full-population-v1.json'
    if not reg.exists():return []
    r=read(reg);f=r['forecasts'];events=[];lines=['# Fixed finer charts at the full unseen populations','',f'[Design](finer-full-population-plan.md) · [Registration]({reg}) · [Window synthesis](window-synthesis.md) · [Accounting](resource-accounting.md)','',
        'H27 freezes the dense H24 native 3D maps in 64 windows and compares them with completed H22 maps in 16 windows. It extends the same clean unseen populations to 6,275,644 OpenAlex and 69,722,800 MONET points. Every overlapping four-million reference coordinate, overview coordinate and owner must remain exactly unchanged. No map is refitted when points arrive.','',
        'Both new four-million profiles and full-population profiles use the inherited CPU-float64 source targets. The earlier GPU-float32 target comparison is an explicitly separate arithmetic bridge. Fixed-old-four-million targets at full competition isolate crowding from replacement of the source-neighbor set. Exactly the same 1,024 exposed density families are used.','',
        f"Full new bounds: {f['new_cpu_core_hours_bound']:.3f} CPU-core hours, {f['new_gpu_stage_hours_bound']:.3f} GPU-stage hours and {f['new_retained_gib_bound']:.3f} GiB. Full coordinates remain in ordinary bounded worker RAM. The entire integrated projection/evaluation GPU lease is charged, including dependent CPU scoring; occupancy is not GPU utilization. Completed profiles persist; an interrupted RAM projection has no automatic replay.",'']
    if (DOCS/'figures/finer-full-population.svg').exists():lines += ['![Finer-window contrasts at four million and full populations retain fixed and proportional budgets](figures/finer-full-population.svg)','']
    for ds,title in [('openalex','OpenAlex'),('monet','MONET')]:
        out=ROOT/'hierarchy'/ds/'finer-full-population-v1';n=r['counts'][ds];lines+=['## '+title,'']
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
            v=read(p);lines += [f"All {n:,} reference coordinates passed finite/source/family checks; all four million overlapping root/local coordinates and owners match exactly. Source loading {v['source_read_seconds']:.1f}s; root/routing/native3D kernel {v['kernel_seconds']:.1f}s. [Hashes and invariance evidence]({p}). Coordinates were held in RAM, not retained as a full export.",'']
        lines += ['| References / targets | Map | B15, % | B250, % | B2000, % | Zero B15, % | Coverage, % |','|---|---|---|---|---|---|---|']
        for count,target,label in [(4000000,'current','4M / current'),(n,'current','Full / current'),(n,'fixed4000000','Full / fixed 4M')]:
            for windows in (16,64):
                label_key='small' if count==4000000 else 'current' if target=='current' else 'fixed'
                p=checked(r['inputs'][ds]['coarse_'+label_key]) if windows==16 else out/f'{count}-d3-{target}.json'
                if not p.exists():lines.append(f'| {label} | 3D / {windows} windows | Pending or unresolved | — | — | — | — |');continue
                g=read(p)['groups']['all'];a=g['recall_uncertainty']['mean'];lines.append(f"| [{label}]({p}) | 3D / {windows} windows | {100*a[0]:.3f} | {100*a[1]:.3f} | {100*a[2]:.3f} | {100*g['zero_recovery_fraction'][0]:.3f} | {100*g['coverage_uncertainty']['mean'][0]:.3f} |")
        lines += ['','Full linked profiles include absolute intervals, six budgets, tails, inverse budgets, source excess, candidate counts, per-window density/collisions and original boundary cohorts. Fixed-target results are competition diagnostics, not current full-population nearest-neighbor recovery.','']
        p=out/'contrasts.json'
        if p.exists():
            v=read(p);lines += ['| Controlled change | B15, pp [95% CI] | B250 | B2000 |','|---|---|---|---|']
            for c in v['comparisons']:a=c['groups']['all'];lines.append(f"| {c['name']} | {interval(a,0)} | {interval(a,1)} | {interval(a,2)} |")
            full=next((c for c in v['comparisons'] if c['name']=='partition_current'),None)
            if full:
                a=full['groups']['all'];lines += ['',
                    'The same full-population partition contrast at proportional budgets and coverage:','',
                    '| Measure | 64 minus16 windows, pp [95% CI] |','|---|---|',
                    *[f'| {label} | {interval(a,index)} |' for label,index in [('Budget0.01% of full population',3),('Budget0.1%',4),('Budget1%',5),('Source-neighbor coverage',12),('Zero B15',6),('Unreachable50% recovery',16),('Unreachable90% recovery',18)]], '',
                    'A smaller penalty at a fixed2,000-neighbor budget does not establish equivalent broad coverage. Proportional budgets, unreachable targets and query tails remain separate parts of the result.','']
            lines += ['',f"[All conditional cohorts, partition guards and unavailable comparisons]({p}); scientific status **{v['scientific_status']}**. Partition utility guards remain the inherited ones; density and arithmetic sensitivity are descriptive.",''];selected=[c for c in v['comparisons'] if c['name'] in ('fine_fixed4m_target_competition','fine_total_population_change','partition_current','partition_density_interaction')];finding='; '.join(c['name']+' B15 '+interval(c['groups']['all'],0)+' pp; B2000 '+interval(c['groups']['all'],2)+' pp' for c in selected)
            events.append((str(p),f"### {title} — fixed finer charts at the full unseen population\n\n**What did we test?** Fixed native3D charts with16/64windows among {n:,} clean unseen references, with matched CPU-float64 source targets. **What changed?** Candidate population and the already fitted partition/geometry; each map function, overview and all overlapping coordinates stayed fixed. **What did we learn?** {finding or 'No completed full comparison; inspect cost and missing cells.'} **How certain?** Exact overlapping-coordinate/rank checks and conditional intervals for the same1,024 exposed families; no fit/draw replication. **What remains unanswered?** Visibility versus fitted geometry, serving populations and learned scale sharing; any cost-limited cell. **Distinguishing observation:** Fixed-target loss versus current-target replacement separates added competition from changed source neighborhoods. [Evidence]({p}).\n"))
        failures=[p for p in (ROOT/'jobs').glob('62-finer-full-*-'+ds+'*/receipt.json') if read(p)['status']!='complete']
        if failures:lines += ['Failed attempts remain charged: '+', '.join(f'[{p.parent.name}]({p})' for p in failures)+'.','']
    lines += ['Validity, mechanism, utility and promotion remain distinct. These results concern fixed local charts with full-denominator coverage. Partition effects combine exclusions, anchor restriction and fitted geometry. Full-coordinate export, static-index performance and production serving are separate questions.','']
    (DOCS/'finer-full-population.md').write_text('\n'.join(lines));return events
