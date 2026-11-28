"""Unbound question report for the sequential window controls."""
from .common import *
from .window_population_reporting import interval


def refresh():
    reg=ROOT/'registrations/hierarchy-window-mechanism-v1.json'
    if not reg.exists():return []
    r=read(reg);f=r['forecasts'];events=[]
    lines=['# What changes when a window becomes finer?','',f'[Registration]({reg}) · [Question synthesis](window-synthesis.md) · [Exclusion diagnosis](finer-exclusion.md) · [Accounting](resource-accounting.md)','',
        'H26 separates the effects of visibility, insertion anchors and fitted geometry. Both datasets use one million clean unseen references, native 3D charts, the same 262k support and fixed 2D overview. Existing coarse and fine endpoints are reused; only the two intermediate controls are new.','',
        '| Cell | Fitted coordinates | Insertion anchors | Visible window |','|---|---|---|---|','| A: coarse | Existing 16-window fit | Parent 16-window support | Parent window |','| B: visibility only | Exact A coordinates | Exact A placement | Nested 64-window leaf |','| C: anchor restriction | Existing 16-window fit | Nested 64-window support | Nested leaf |','| D: fine | Existing 64-window fit | Same anchors as C | Same leaf |','',
        'A→B isolates the effect of excluding competitors and source targets while keeping coordinates exact. B→C isolates anchor restriction in the same fitted geometry. C→D changes the fitted geometry with anchors, placement rule and visibility held fixed. That last intervention includes the original fitting graph and negative population; it is not a pure parameter-capacity change. These are effects along one fixed sequence, not a complete factorial.','',
        'Exactly the same 1,024 exposed families and original float32 source targets are used. Each new profile has an independent full-reference rank oracle across all 64 owners. Retained-target ranks cannot worsen under visibility alone. Per-target fractional-tie credits separate gains, losses and exclusion penalties; the three steps must sum to the endpoint change for every query.','',
        f"New full bounds: {f['new_gpu_stage_hours_bound']:.3f} GPU-stage hours, {f['new_cpu_core_hours_bound']:.3f} CPU-core hours, {f['new_retained_gib_bound']:.3f} GiB. No new fit, graph, dataset, embedding, scientific replication or confirmation is introduced. The new construction uses inherited reference roots and owners, so its timing is not whole-request serving latency.",'']
    for ds,title in [('openalex','OpenAlex'),('monet','MONET')]:
        out=ROOT/'hierarchy'/ds/'window-mechanism-v1';inp=r['inputs'][ds]
        lines+=['## '+title,'','| Cell | B15, % | B250, % | B2000, % | Zero B15, % | Coverage, % |','|---|---|---|---|---|---|']
        paths=[('A: coarse',checked(inp['coarse_profile'])),('B: visibility',out/'1000000-visibility.json'),('C: restricted anchors',out/'1000000-restricted_anchors.json'),('D: fine',checked(inp['fine_profile']))]
        for label,p in paths:
            if not p.exists():lines.append(f'| {label} | Pending or unresolved | — | — | — | — |');continue
            g=read(p)['groups']['all'];m=g['recall_uncertainty']['mean'];lines.append(f"| [{label}]({p}) | {100*m[0]:.3f} | {100*m[1]:.3f} | {100*m[2]:.3f} | {100*g['zero_recovery_fraction'][0]:.3f} | {100*g['coverage_uncertainty']['mean'][0]:.3f} |")
        lines+=['','Linked profiles retain absolute uncertainty, all six budgets, tails, inverse budgets, source excess, coordinate density/collisions, candidate counts and the original boundary cohorts.','']
        p=out/'contrasts.json'
        if p.exists():
            v=read(p);lines+=['| Change | B15, pp [95% CI] | B250 | B2000 |','|---|---|---|---|']
            for c in v['comparisons']:g=c['groups']['all'];lines.append(f"| {c['name']} | {interval(g,0)} | {interval(g,1)} | {interval(g,2)} |")
            lines+=['',f"Scientific status **{v['scientific_status']}**. [Complete paired profiles, exact gain/loss accounting and unchanged utility guards]({p}).",'']
            finding='; '.join(c['name']+' B15 '+interval(c['groups']['all'],0)+' pp, B2000 '+interval(c['groups']['all'],2)+' pp' for c in v['comparisons'][:3])
            events.append((str(p),f"### {title} — visibility, anchors and fitted geometry\n\n**What did we test?** Three sequential window interventions at one million clean unseen references. **What changed?** Visibility alone, then insertion anchors at fixed geometry, then geometry at fixed anchors and visibility. **What did we learn?** {finding}. **How certain?** Exact coordinate/identity and per-target accounting controls, qualified full-reference ranks and conditional intervals for 1,024 exposed families. **What remains unanswered?** Other populations, partitions, objectives and independently fitted maps. **Distinguishing observation:** The visibility-only retained-target improvement measures reduced competition; the remaining matched-visibility changes identify anchor and fitted-geometry contributions along this sequence. [Evidence]({p}).\n"))
        p=out/'projection.json'
        if p.exists():
            v=read(p);lines += [f"Restricted-anchor construction: {v['elapsed_seconds']:.1f}s worker elapsed, including {v['source_read_seconds']:.1f}s source loading and {v['placement_seconds']:.1f}s placement. [Invariance and component costs]({p}).",'']
        failed=[p for p in (ROOT/'jobs').glob('61-window-mechanism-*-'+ds+'*/receipt.json') if read(p)['status']!='complete']
        if failed:lines += ['Failed attempts remain charged: '+', '.join(f'[{p.parent.name}]({p})' for p in failed)+'.','']
    lines += ['Validity, mechanism, utility and promotion are separate. This is a one-million mechanism study. H27 independently tests full-population scaling. Existing [H24 seam and insertion profiles](finer-support.md) provide context; this experiment adds no continuity or production-latency claim.','']
    (DOCS/'window-mechanism.md').write_text('\n'.join(lines));return events
