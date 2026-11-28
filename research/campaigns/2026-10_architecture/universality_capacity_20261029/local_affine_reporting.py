"""Unbound H31 report, preserving the failed numerical qualification."""
from .common import *
from .window_population_reporting import interval


def refresh():
    reg=ROOT/'registrations/hierarchy-local-affine-v2.json'
    if not reg.exists():return []
    r=read(reg);f=r['forecasts'];events=[]
    lines=['# Fixed source-local affine insertion','',
        f'[Design](local-affine-plan.md) · [Frozen v2 registration]({reg}) · [Native support controls](local-support.md) · [Synthesis](window-synthesis.md)','',
        'H31 tests an arrival function on the existing native 3D charts. It reconstructs the input from its 15 source anchors using regularized affine weights, then applies those weights to their fixed chart coordinates. The two controls are exact positive barycentric interpolation and the existing attraction method. Geometry, support, overview, routing, source targets and candidate visibility stay fixed.','',
        'The ridge is fixed at 0.001 times the local Gram trace; negative weights are allowed and measured. No new fit, graph, dataset or learned scale sharing is introduced. All comparisons use the same exposed families and inherited source targets.','',
        '**Numerical qualification history:** v1 used an all-zero source fixture, outside the domain of cosine distance, and stopped before any dataset projection. v2 changes that fixture to identical nonzero vectors, retaining zero reconstruction variance. Exact source comparisons verify the mapping equation and evaluation code are unchanged apart from their explicit namespaces. Failed and dependency-unresolved stages remain charged. [Original registration]('+str(ROOT/'registrations/hierarchy-local-affine-v1.json')+') · [Repair review]('+str(ROOT/'audits/local-affine-prospective-review-v2.json')+').','',
        f"New full v2 bounds: {f['new_gpu_stage_hours_bound']:.3f} GPU-stage hours, {f['new_cpu_core_hours_bound']:.3f} CPU-core hours and {f['new_retained_gib_bound']:.3f} GiB. [Actual accounting](resource-accounting.md).",'',
        'One-million coordinates are retained explicitly for independent CPU evaluation. The four-million continuation reuses that exact prefix and keeps its full coordinate arrays in RAM; complete quality profiles, hashes and prefix checks remain, but no full four-million coordinate archive is claimed. The dependent four-million CPU scoring is charged to that entire GPU stage.','']
    if (DOCS/'figures/local-insertion-compatibility.svg').exists():
        lines += ['![Unseen insertion quality and separate fitted-geometry compatibility](figures/local-insertion-compatibility.svg)','',
            'The lower row is the separate [training-only reinsertion diagnostic](fitted-roundtrip.md), which holds fitted reference coordinates fixed. It does not estimate an unseen generalization gap.','']
    for ds,title in [('openalex','OpenAlex'),('monet','MONET')]:
        out=ROOT/'hierarchy'/ds/'local-affine-v2';lines+=['## '+title,'']
        for pop,label in [('1000000','One million'),('4000000','Four million'),('4000000-fixed1000000','Four million, fixed old one-million targets')]:
            lines+=['### '+label,'','| Insertion | B15, % | B250, % | B2000, % | Zero B15, % | Coverage, % |','|---|---|---|---|---|---|']
            paths=[('Attraction',checked(r['inputs'][ds]['baseline_profiles'][pop])),('Barycentric',out/(pop+'-bary.json')),('Local affine',out/(pop+'-affine.json'))]
            for name,p in paths:
                if not p.exists():lines.append(f'| {name} | Pending or unresolved | — | — | — | — |');continue
                g=read(p)['groups']['all'];m=g['recall_uncertainty']['mean']
                lines.append(f'| [{name}]({p}) | {100*m[0]:.3f} | {100*m[1]:.3f} | {100*m[2]:.3f} | {100*g["zero_recovery_fraction"][0]:.3f} | {100*g["coverage_uncertainty"]["mean"][0]:.3f} |')
            lines+=['','Linked profiles retain all six budgets, absolute uncertainty, tails, inverse budgets, source excess, density/collisions and original cohorts.','']
        p=out/'contrasts.json'
        if p.exists():
            v=read(p);lines+=['| Population / change | B15, pp [95% CI] | B250 | B2000 | Registered guards |','|---|---|---|---|---|']
            for c in v['comparisons']:
                g=c['groups']['all'];gate=', '.join(k+': '+('passed' if x else 'not passed') for k,x in c['registered_utility'].items())
                lines.append('| '+c['population']+' / '+c['name']+' | '+' | '.join(interval(g,i) for i in range(3))+' | '+gate+' |')
            lines += ['',f'[Full paired contrasts, fixed-target density decomposition and unresolved cells]({p}). Scientific status **{v["scientific_status"]}**. Guards apply to these recipes and populations; a cost limit is not a scientific rejection.','']
            finding='; '.join(c['name']+' B15 '+interval(c['groups']['all'],0)+' pp, B2000 '+interval(c['groups']['all'],2)+' pp' for c in v['comparisons'] if c['population']=='4000000')
            events.append((str(p),f"### {title} — source-local affine insertion\n\n**What did we test?** A fixed affine arrival function, positive interpolation and the existing attraction map on identical native3D geometry and15source anchors. **What changed?** Only the insertion rule; fitted support, overview and visibility remain fixed. **What did we learn?** {finding or 'No valid four-million comparison; inspect bounded cost/validity records.'} **How certain?** Qualified solver/rank arithmetic, fixed roles, exact prefix invariance and conditional intervals on1,024 exposed families. **What remains unanswered?** Other fixed functions, learned local objectives and independent-fit behavior. **Distinguishing observation:** Reconstruction/weight diagnostics alongside neighborhood quality separate a better source reconstruction from a useful chart mapping. [Evidence]({p}).\n"))
        for name,key,label in [('small-projection.json','reference_affine_statistics','First one million'),('large-projection.json','suffix_affine_statistics','Additional three million')]:
            p=out/name
            if p.exists():
                v=read(p);s=v[key];m=dict(zip(s['statistic_order'],s['mean']))
                lines += [f"**{label} weight diagnostics:** negative weights for {100*s['negative_weight_fraction']:.2f}% of arrivals; mean weight L1 norm {m['weight_l1']:.4f}; coordinate-box extrapolation {100*m['outside_anchor_coordinate_box']:.2f}%. [Exact streaming extrema, objective checks, histograms and identities]({p}).",'']
        p=out/'movement.json'
        if p.exists() and 'models' in read(p):
            v=read(p);lines+=['| Insertion | Overview discrepancy | Sibling discrepancy | Version movement from attraction |','|---|---|---|---|']
            for a in v['models']:lines.append('| '+a['model']+' | '+' | '.join(f'{x:.4f}' for x in a['groups']['all']['mean_intervals']['mean'])+' |')
            lines += ['',f'[Full movement intervals and tails]({p}), in unchanged overview RMS. These are sampled same-point discrepancies and version changes, not arrival drift or continuous seams.','']
        p=out/'performance.json'
        if p.exists() and 'warm' in read(p):
            v=read(p);lines+=['| Insertion | Batch | Whole request, ms | Local operation, ms |','|---|---|---|---|']
            for a in v['warm']:
                if a['rows'] in (1,1024):lines.append(f"| {a['model']} | {a['rows']} | {1000*a['summary']['complete_request_seconds']['median']:.3f} | {1000*a['summary']['local_operation_seconds']['median']:.3f} |")
            lines += ['',f'[Cold request, all ordered observations and memory]({p}). The affine prototype also computes the control and numerical diagnostics; timings are unoptimized implementation costs. Source/PCA, overview lookup, routing and local mapping are included. Encoder, static lookup, network and rendering are excluded. Three ordered observations do not establish latency tails.','']
        for name in ('small-attempt.json','large-attempt.json'):
            p=out/name
            if p.exists() and read(p).get('scientific_status')!='complete':lines += [f"Bounded stage remains **{read(p).get('scientific_status')}**: {read(p).get('reason')}. [Receipt]({p}).",'']
    lines+=['Validity, mechanism, utility and promotion remain separate. No confirmation or promotion is assessed.','']
    (DOCS/'local-affine.md').write_text('\n'.join(lines));return events
