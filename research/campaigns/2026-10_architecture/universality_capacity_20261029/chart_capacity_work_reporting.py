"""Unbound question report for the registered H23 capacity/work comparison."""
from .common import *
from .window_population_reporting import interval


def refresh():
    reg=ROOT/'registrations/hierarchy-chart-capacity-work-v1.json'
    if not reg.exists():return []
    r=read(reg);f=r['planned_unadmitted_forecast'];events=[]
    admission=ROOT/'audits/hierarchy-chart-capacity-work-admission-v1.json'
    lines=['# Can width or more training recover useful chart detail?','',
        f'[Design](chart-capacity-work-proposal.md) · [Frozen registration]({reg}) · [Initial learned maps](chart-projector.md) · [Error diagnosis](chart-projector-diagnostic.md) · [Accounting](resource-accounting.md)','',
        'H23 tests two interventions against the exact H21 3D student: width 128→256 at 4,096 updates, and 4,096→16,384 updates at width 128. Both datasets receive both new cells. The width-256/long-horizon cell is deferred, so the interaction is unmeasured. This is four new fits, with no seed or draw replication.','',
        'The same 196,608 reserved inputs, dense teacher coordinates, training-only normalization, balanced owner batches, Adam settings and 16 independent heads are retained. The longer horizon changes the cosine learning-rate schedule as well as update count. Equal updates are not equal compute, and wider initialization is not a function-preserving widening. No learned sharing across charts or scales is tested.','',
        f"Full numerical roster bounds: {f['new_cpu_core_hours_bound']:.3f} CPU-core hours, {f['new_gpu_stage_hours_bound']:.3f} GPU-stage hours and {f['new_retained_gib_bound']:.3f} GiB. Admission, preparation, failed attempts and closeout count separately. These bounds are ceilings, not actual spending.",'']
    if admission.exists():
        a=read(admission)
        if a['admitted']:
            lines += [f'**Full roster admitted.** [Measured-resource admission and forecast]({admission}).','']
        else:
            lines += [f"**Not admitted; scientifically unresolved.** Resource/deadline checks: {', '.join(a['reasons'])}. [Concrete forecast]({admission}). No numerical cells were enqueued.",'']
    else:
        lines += ['**Registered, awaiting resource admission.** The durable admission job waits for the terminal MONET full-population receipt, then checks the complete roster against all ceilings, floors and cutoffs. This is a resource dependency; H22 quality does not select or gate H23.','']
    lines += ['All quality comparisons use the same one-million clean references and 1,024 exposed families. Original teacher-preservation guards remain fixed. Improvement over the old student requires B15 lower CI >0.5 pp, B2000 lower CI ≥−0.5 pp, and zero-B15 increase upper CI ≤1 pp. No promotion or confirmation is assessed.','']
    for ds,title in [('openalex','OpenAlex'),('monet','MONET')]:
        out=ROOT/'hierarchy'/ds/'chart-capacity-work-v1';lines += ['## '+title,'']
        fitpaths={'small_short':Path(r['baseline_fits'][ds]['path']),**{c:out/c/'fit-d3.json' for c in r['cells']}}
        lines += ['| Student | Parameters | Updates | Training normalized MSE | Fit wall time, s |','|---|---|---|---|---|']
        for cell,p in fitpaths.items():
            if not p.exists():lines.append(f'| {cell} | Pending or unresolved | — | — | — |');continue
            v=read(p);counts=v['training_rows_per_owner'];errors=v['training_normalized_mse_per_owner_axis'];mse=sum(n*sum(e)/len(e) for n,e in zip(counts,errors))/sum(counts)
            lines.append(f"| [{cell}]({p}) | {v['parameters']:,} | {v['successful_updates']:,} | {mse:.6f} | {v['elapsed_seconds']:.2f} |")
        lines += ['','Training error is weighted by training rows. Linked curves, normalization, initialization and final inference models remain available. Completed optimizer snapshots and reference caches have a separate [retirement ledger](closed-chart-retirement.md). Training error alone is not unseen map usefulness.','',
            '| Map | B15, % | B250, % | B2000, % | Zero B15, % | Coverage, % |','|---|---|---|---|---|---|']
        paths={'teacher':Path(r['inputs'][ds]['baseline_profiles']['d3']['path']),'small_short':Path(r['baseline_profiles'][ds]['path']),**{c:out/c/'d3-profile.json' for c in r['cells']}}
        for cell,p in paths.items():
            if not p.exists():lines.append(f'| {cell} | Pending or unresolved | — | — | — | — |');continue
            g=read(p)['groups']['all'];v=g['recall_uncertainty']['mean'];lines.append(f"| [{cell}]({p}) | {100*v[0]:.3f} | {100*v[1]:.3f} | {100*v[2]:.3f} | {100*g['zero_recovery_fraction'][0]:.3f} | {100*g['coverage_uncertainty']['mean'][0]:.3f} |")
        lines += ['','Linked profiles preserve absolute uncertainty, all budgets, tails, inverse reachability, source-distance excess, density/collisions, candidate counts and boundary cohorts.','']
        p=out/'contrasts.json'
        if p.exists():
            v=read(p);lines += ['| Intervention | B15, pp [95% CI] | B250 | B2000 | Fixed utility guards |','|---|---|---|---|---|']
            for c in v['comparisons']:
                a=c['groups']['all'];gate=c['registered_utility'];g='Descriptive' if gate is None else ', '.join(k+': '+('passed' if x else 'not passed') for k,x in gate.items());lines.append(f"| {c['name']} | {interval(a,0)} | {interval(a,1)} | {interval(a,2)} | {g} |")
            lines += ['',f"[Full paired cohorts and unavailable contrasts]({p}); status **{v['scientific_status']}**. Conditional family intervals exclude fit/draw variability and simultaneous inference.",'','| Student | Teacher top-15 retained, % [95% CI] |','|---|---|']
            for c in v['teacher_neighbor_fidelity']:lines.append(f"| {c['cell']} | {interval(c['mean_interval'],0)} |")
            lines += ['','Stable-ID teacher-neighbor retention measures function fidelity, separately from source-neighbor quality.','']
            selected=[c for c in v['comparisons'] if c['name'] in ('width_at_short_budget','budget_at_small_width')];finding='; '.join(c['name']+' B15 '+interval(c['groups']['all'],0)+' pp; B2000 '+interval(c['groups']['all'],2)+' pp' for c in selected)
            events.append((str(p),f"### {title} — chart width and training budget\n\n**What did we test?** Wider or longer-trained 3D chart functions against the exact small/short baseline. **What changed?** Width at fixed update count, or update horizon with its cosine schedule; targets and all roles stayed fixed. **What did we learn?** {finding or 'No valid paired intervention; missing cells remain unresolved.'} **How certain?** Qualified coordinates/ranks and conditional intervals for 1,024 exposed families, without fit/draw replication. **What remains unanswered?** Width-by-work interaction, other objectives, larger populations and learned scale sharing. **Distinguishing observation:** Compare training/query fidelity, source-quality changes and whole request costs; lower training MSE alone cannot demonstrate useful unseen detail. [Evidence]({p}).\n"))
        lines += ['### Query fidelity and seams','']
        for cell in r['cells']:
            p=out/cell/'movement.json'
            if not p.exists() or 'metric_order' not in read(p):continue
            v=read(p);a=v['mean_intervals'];lines += [f'**{cell}** ([tails and unchanged teacher frames]({p}))','', '| Quantity | Mean [95% CI] |','|---|---|']
            for i,k in enumerate(v['metric_order']):lo,hi=a['ci95_percentile'][i];lines.append(f"| {k} | {a['mean'][i]:.6f} [{lo:.6f}, {hi:.6f}] |")
            lines += ['']
        lines += ['Movement uses overview RMS; native teacher MSE has different units. Frames are inherited unchanged. Sampled sibling disagreement does not establish continuous seams.','']
        p=out/'performance.json'
        if p.exists() and 'warm' in read(p):
            v=read(p);lines += ['### Whole request cost','',f"Fresh-worker first {v['cold']['cell']} point: {v['cold']['module_entry_to_ready_first_point_seconds']:.3f}s.",'','| Map | Arrivals | Whole request median, ms | Local operation median, ms |','|---|---|---|---|']
            for c in v['warm']:
                if c['rows'] in (1,1024):lines.append(f"| {c['cell']} | {c['rows']} | {1000*c['summary']['complete_request_seconds']['median']:.3f} | {1000*c['summary']['local_prediction_or_insertion_seconds']['median']:.3f} |")
            lines += ['',f'[All ordered observations, components and minimal bundle sizes]({p}). Source/PCA, the unchanged root lookup, routing and local placement are included. The prototype holds all model weights; minimal serving state is reported separately. Three alternating observations do not establish latency tails or causal speedups. Encoder, static coordinate index, rendering and network are excluded.','']
        failed=[p for p in (ROOT/'jobs').glob('57-chart-capacity-*-'+ds+'*/receipt.json') if read(p)['status']!='complete']
        if failed:lines += ['Failed attempts remain charged: '+', '.join(f'[{p.parent.name}]({p})' for p in failed)+'. Missing results remain unresolved.','']
    lines += ['Validity, mechanism, utility and promotion are reported separately. Failure at this target, capacity, horizon and population does not reject all learned local maps.','']
    (DOCS/'chart-capacity-work.md').write_text('\n'.join(lines));return events
