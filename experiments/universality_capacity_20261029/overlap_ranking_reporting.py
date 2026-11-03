"""Unbound presentation: coverage opportunity versus achieved overlap ranking."""
from .common import *
from .window_population_reporting import interval


def refresh():
    reg=ROOT/'registrations/hierarchy-overlap-ranking-v1.json'
    if not reg.exists():return []
    r=read(reg);f=r['forecasts'];events=[]
    lines=['# Do adjacent windows improve actual map-neighbor recovery?','',
        f'[Plan](overlap-ranking-proposal.md) · [Frozen registration]({reg}) · [Coverage ceilings](overlap-coverage.md) · [Translation/seam tradeoffs](frame-translations.md) · [Resource accounting](resource-accounting.md)','',
        'This study keeps every point’s owner and coordinates fixed. It adds visibility into the nearest geometric adjacent window or every one-hop adjacent window, then ranks points by their actual distances in the named shared coordinate frame. Original aligned charts and existing overview-guarded translations supply two map versions. Owner-only and all-window profiles remain unchanged controls.','',
        'Both datasets use 262,144 clean references and the same 4,096 exposed H10/H11 development families. No source-target selector, coordinate refit, source reranking or query-dependent frame is introduced. Source targets retain their full mass when windows exclude them. Conditional family intervals are specific to these fixed maps and roles.','',
        f"Full new bounds: {f['new_cpu_core_hours_bound']:.3f} CPU-core hours, zero GPU hours and {f['new_storage_gib_bound']:.3f} GiB. Full enrolled admission forecast: {f['campaign_cpu_core_hours_full_enrolled_bound']:.3f}/232 CPU-core hours before closeout reserve, {f['campaign_gpu_stage_hours_full_enrolled_bound']:.3f}/24 GPU-stage hours. All reserved storage plus closeout: {f['prospective_storage_with_all_reservations_and_closeout_gib']:.3f}/6 GiB.",'']
    q=ROOT/'reports/hierarchy-overlap-ranking-qualification-v1.json'
    if q.exists():lines += [f"Grouped exact-rank qualification: **{read(q)['status']}**. [Full dense, tie, self-exclusion and query-order evidence]({q}). Real policy membership must also match H11 exactly; per-query coverage and candidate counts are checked against its retained ceiling.",'']
    for ds,label in [('openalex','OpenAlex'),('monet','MONET')]:
        out=ROOT/'hierarchy'/ds/'overlap-ranking-v1';lines += ['## '+label,'']
        p=out/'prepare.json';bindings=dict(read(p)['baselines']) if p.exists() else {}
        for frame in ('aligned','guarded'):
            for policy in ('nearest_adjacent','adjacent_union'):
                p=out/(frame+'_'+policy+'.json')
                if p.exists():bindings[frame+'_'+policy]=bind(p)
        lines += ['| Frame / visibility | B15, % | B250, % | B2000, % | Zero B15, % | Coverage, % | Mean candidates |','|---|---|---|---|---|---|---|']
        for frame in ('aligned','guarded'):
            for policy in ('owner','nearest_adjacent','adjacent_union','all'):
                model=frame+'_'+policy
                if model not in bindings:lines.append(f'| {frame} / {policy} | Pending or unavailable | — | — | — | — | — |');continue
                p=checked(bindings[model]);g=read(p)['groups']['all'];a=g['recall_uncertainty']['mean']
                lines.append(f"| [{frame} / {policy}]({p}) | {100*a[0]:.3f} | {100*a[1]:.3f} | {100*a[2]:.3f} | {100*g['zero_recovery_fraction'][0]:.3f} | {100*g['coverage_uncertainty']['mean'][0]:.3f} | {g['loaded_candidates']['mean']:,.0f} |")
        lines += ['','Linked profiles retain all six budgets, confidence intervals, recovery tails, unreachable inverse budgets, source-distance excess, union density and boundary/window cohorts. Added candidate count describes payload, not measured rendering or serving latency.','']
        p=out/'contrasts.json'
        if p.exists():
            v=read(p);lines += ['| Controlled change | B15, pp [95% CI] | B250 | B2000 | Original exploratory margins |','|---|---|---|---|---|']
            for c in v['comparisons']:
                ci=c['groups']['all'];gate=c['useful_frontier'];message='Explanatory interaction' if gate is None else ', '.join(k+': '+('pass' if passed else 'not passed') for k,passed in gate.items())
                lines.append(f"| {c['name']} | {interval(ci,0)} | {interval(ci,1)} | {interval(ci,2)} | {message} |")
            for c in v['unavailable']:lines.append(f"| {c['name']} | Unresolved | — | — | Missing cell |")
            lines += ['',f'[Complete paired effects and cohorts]({p}). A failed margin limits the named frame and visibility policy at this population. It does not reject adjacent windows or shared layouts in general.','']
            events.append((str(p),f"### {label} — achieved ranking across fixed adjacent windows\n\n**What did we test?** Actual shared-frame map distances after expanding visibility from the owner to fixed adjacent windows. **What changed?** Visibility and the previously fitted frame version, with identical source targets and persistent coordinates. **What did we learn?** [Paired contrasts]({p}) distinguish added target coverage from its realized recovery and extra competition. **How certain?** Conditional intervals on4,096 exposed families; missing cells remain unresolved. **What remains unanswered?** Larger populations, alternative shared geometry and complete multiwindow interaction costs. **Distinguishing observation:** Frame effects at identical membership separate coordinate-ordering losses from visibility-selection losses.\n"))
        if (out/'prepare.json').exists():
            pre=read(out/'prepare.json');lines += [f"[Inherited frame movement]({pre['inherited_movement']['path']}) and [complete point insertion costs]({pre['inherited_performance']['path']}) remain separate evidence. This study adds no new movement or insertion pipeline. It does not establish continuous visual seams.",'']
    if (ROOT/'registrations/hierarchy-overlap-gain-loss-v1.json').exists():lines += ['[Registered gain/loss diagnostic](overlap-gain-loss.md) distinguishes distant newly visible targets from cancellation by extra competition. It changes no geometry or original quality gate.', '']
    lines += ['Validity, mechanism, utility and promotion remain separate. Coverage gains alone cannot pass a recovery margin. New projections, larger populations or improved selectors require a new registered hypothesis; promotion is not assessed.','']
    (DOCS/'overlap-ranking.md').write_text('\n'.join(lines));return events
