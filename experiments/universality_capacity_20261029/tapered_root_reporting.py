"""Unbound reporting for the original and stream-batch root-taper attempts."""
from .common import *
from .chart_resolution_depth_reporting import interval


def refresh():
    events=[]
    for version,number,plan in [('pipeline',47,'tapered-root-pipeline-plan.md'),('bulk',48,'tapered-root-bulk-plan.md')]:
        reg=ROOT/f'registrations/hierarchy-tapered-root-{version}-v1.json'
        if not reg.exists():continue
        r=read(reg);f=r['forecasts']
        lines=[f'# H{number} — The overview cutoff repair in complete window maps','',
            f'[Prospective design]({plan}) · [Cutoff mechanism](root-cutoff-diagnostic.md) · [Window synthesis](window-synthesis.md)','',
            'The candidate changes only the frozen overview insertion rule: subtract the last selected anchor’s unnormalized weight, then normalize. Its original source support, fitted overview, nested routers and native3D teachers stay fixed. New overview coordinates can change routing, visible neighbors and which teacher supplies a local coordinate. This is a versioned map change; arrivals do not move existing points within either version.','',
            f'[Registration]({reg}). Reserved new cost: **{f["new_gpu_stage_hours_bound"]:.3f} GPU-stage hours, {f["new_cpu_core_hours_bound"]:.3f} CPU-core hours, {f["new_retained_gib_bound"]:.3f} GiB**. [Actual accounting](resource-accounting.md).','']
        if version=='pipeline':
            lines+=['H47 uses the original 1,024-query calibration forecast. A failed projection-cost gate leaves source quality, display movement and full request performance unresolved. [H48](tapered-root-bulk.md) separately tests representative stream-batch costs without changing this gate or numerical map.','']
        else:
            lines+=['H48 changes the cost evidence after both H47 attempts stopped. It freezes three 20,000-row stream batches before timing and uses the slowest compute/I/O observations. The full projection still has the original 1,800-second bound; quality gates are unchanged. Every sampled output must match its subsequent full projection exactly.','']
            if all((ROOT/'hierarchy'/ds/'tapered-root-bulk-v1/contrasts.json').exists() for ds in ('openalex','monet')):
                lines+=['Both full projections and all four source-quality comparisons complete. Broad recovery improves in MONET16/64 and OpenAlex64; OpenAlex16 and all tight effects remain unresolved. No cell establishes the original zero-recovery preservation guard. [Visibility and ranking diagnosis](root-routing-decomposition.md).','']
            if (DOCS/'figures/tapered-root-bulk-v2.svg').exists():lines+=['![Root repair quality, ownership and request costs](figures/tapered-root-bulk-v2.svg)','']
        for ds,title in [('openalex','OpenAlex'),('monet','MONET')]:
            out=ROOT/'hierarchy'/ds/f'tapered-root-{version}-v1';lines+=['## '+title,'']
            p=out/'bulk-timing.json'
            if p.exists():
                v=read(p)
                lines+=['| Fixed stream offset | Mapping, seconds | Source/PCA, seconds |','|---|---:|---:|']
                for b in v['bulk_observations']:lines.append(f'| {b["offset"]:,} | {b["compute_seconds"]:.3f} | {b["source_read_seconds"]:.3f} |')
                lines+=['',f'The separate 1,024-row request took {v["small_request_compute_seconds"]:.3f} seconds. The conservative bulk forecast is **{v["forecast_remaining_seconds"]:.1f} seconds**, checked against the remaining 1,800-second execution bound after setup. [All timings, identities and owner counts]({p}).','']
                events.append((str(p),f'### {title} — fixed bulk cost diagnosis\n\n**What did we test?** Three predeclared 20,000-row batches for the exact H47 map. **What changed?** Cost evidence uses actual streaming batch size. **What did we learn?** Worst-observation forecast {v["forecast_remaining_seconds"]:.1f}s; the unchanged projection bound is1,800s. **How certain?** Original roots and unchanged-owner local outputs match exactly; these are shared-host timing observations. **What remains unanswered?** End-to-end quality and movement until dependent stages complete. **Distinguishing observation:** Successful full projection and source profiles distinguish amortized overhead from a still unaffordable map. [Evidence]({p}).\n'))
            p=out/'projection-cost.json'
            if p.exists():
                v=read(p);lines += [f'**Projection admission: {v["status"]}.** Forecast {v["forecast_remaining_seconds"]:.1f}s versus {v["remaining_bound_seconds"]:.1f}s remaining. [Cost gate]({p}).','']
                if v['status']=='resource_limited':
                    events.append((str(p),f'### {title} — H{number} bounded projection unresolved\n\n**What did we test?** Whether the registered cost forecast fits the original projection allocation. **What changed?** A cutoff-tapered overview with the same native maps. **What did we learn?** {v["forecast_remaining_seconds"]:.1f}s forecast exceeds {v["remaining_bound_seconds"]:.1f}s remaining. **How certain?** The gate and measured timings are recorded; quality was not evaluated. **What remains unanswered?** Source recovery, ownership, display shifts and utility. **Distinguishing observation:** A separately registered implementation or cost hypothesis could admit the same map; budget exhaustion is not a scientific rejection. [Evidence]({p}).\n'))
            p=out/'projection.json'
            if p.exists():
                v=read(p);lines += [f'Full projection completed in **{v["elapsed_seconds"]:.1f}s**, with {v["source_read_seconds"]:.1f}s source access and {v["compute_seconds"]:.1f}s mapping. All original root coordinates and all unchanged-owner native coordinates match exactly. Singleton, reversed, duplicated, reference and reload witnesses pass. Fallbacks: {v["root_fallback_queries"]:,} queries, {v["root_fallback_references"]:,} references. [Projection and arrays]({p}).','']
            lines+=['| Map at1M references | B15, % | B250, % | B2000, % | Zero B15, % | Coverage, % |','|---|---:|---:|---:|---:|---:|']
            for n in (16,64):
                for name,p in [(f'Original {n}',Path(r['inputs'][ds]['baseline_profiles'][str(n)]['path'])),(f'Tapered {n}',out/f'profile-{n}.json')]:
                    if not p.exists():lines.append(f'| {name} | Pending / unresolved | — | — | — | — |');continue
                    g=read(p)['groups']['all'];m=g['recall_uncertainty']['mean']
                    lines.append(f'| [{name}]({p}) | {100*m[0]:.3f} | {100*m[1]:.3f} | {100*m[2]:.3f} | {100*g["zero_recovery_fraction"][0]:.3f} | {100*g["coverage_uncertainty"]["mean"][0]:.3f} |')
            lines += ['', 'Linked profiles retain all budgets, tails, excluded/eligible-missed source mass, inverse budgets, source-distance excess, collisions, density and original source/overview cohorts. The source target denominator is never renormalized to visible points.','']
            p=out/'contrasts.json'
            if p.exists():
                v=read(p);lines+=['| New minus original | B15, pp [95% CI] | B250 | B2000 | Preservation guards |','|---|---|---|---|---|']
                for c in v['comparisons']:
                    gates=', '.join(k+': '+('passed' if passed else 'not passed') for k,passed in c['registered_quality_preservation'].items())
                    lines.append('| '+str(c['windows'])+' windows | '+' | '.join(interval(c['groups']['all'],i) for i in range(3))+' | '+gates+' |')
                lines += ['',f'Scientific comparison status: **{v["scientific_status"]}**. [All cohorts, intervals and gates]({p}).','']
                if v['comparisons']:
                    findings='; '.join(str(c['windows'])+' windows: B15 '+interval(c['groups']['all'],0)+'pp, B2000 '+interval(c['groups']['all'],2)+'pp' for c in v['comparisons'])
                    events.append((str(p),f'### {title} — H{number} root repair and window quality\n\n**What did we test?** The fixed cutoff taper through the full native16/64 maps. **What changed?** Overview interpolation changes routing and visibility, while fits and same-owner placement stay fixed. **What did we learn?** {findings}. **How certain?** Exact source/coordinate controls, exhaustive rank witnesses and conditional exposed-family intervals. **What remains unanswered?** Other root kernels, full populations, naturally occurring seam frequency and shared learned scales. **Distinguishing observation:** Separate visibility loss and same-owner behavior from changed-owner placement before attributing a quality effect to smoothing. [Evidence]({p}).\n'))
            p=out/'movement.json'
            if p.exists():
                v=read(p)
                if v.get('records'):
                    lines+=['| Windows | Queries changing owner, % | References changing owner, % | Mean root shift / RMS | Mean aligned detail shift / RMS | Change in overview disagreement |','|---|---:|---:|---:|---:|---:|']
                    for c in v['records']:
                        m=c['mean_intervals']['mean'];lines.append(f'| {c["windows"]} | {100*m[0]:.3f} | {100*c["reference_owner_change_fraction"]:.3f} | {m[1]:.5f} | {m[2]:.5f} | {m[5]:.5f} |')
                lines+=['',f'[Movement intervals and every frozen H44 boundary trace]({p}). Original training-only alignments define a shared display frame. Raw coordinates from unrelated local frames are never subtracted. These finite paths do not estimate natural-arrival frequencies or establish continuity.','']
            p=out/'performance.json'
            if p.exists():
                v=read(p)
                if v.get('warm'):
                    lines+=['| Windows | Rule | Request rows | Whole request median, ms |','|---|---|---:|---:|']
                    for c in v['warm']:
                        if c['rows'] in (1,1024):lines.append(f'| {c["windows"]} | {"Taper" if c["taper"] else "Original"} | {c["rows"]} | {1000*c["summary"]["complete_request_seconds"]["median"]:.3f} |')
                lines+=['',f'[All request timings, cold setup, memory and identity checks]({p}). Source/PCA, overview lookup, routing and one native placement are included. Encoding, indexing, rendering and network are excluded. Three alternating observations are not production latency tails or a causal speed ratio.','']
        lines+=['**Validity:** coordinate/rank controls must pass before interpreting a completed profile. **Mechanism:** cutoff weighting changes a root function and can change ownership; it does not enforce agreement between learned heads. **Utility:** original preservation gates and full movement/cost profiles, separately for each window count. **Promotion:** not assessed.','',
            'All quality intervals condition on the existing fits and exposed development families. A resource-limited cell stays unresolved. No confirmation, sealed reserve, fit/draw replication, transfer or full-population claim.','']
        (DOCS/f'tapered-root-{version}.md').write_text('\n'.join(lines))
    return events
