"""Unbound, question-organized synthesis of the single64-owner intervention."""
from .common import *
from .window_population_reporting import interval

MODELS=('overview_window','local_anchor_overview','local_bary','local_attraction','d3_barycenter','d3_attraction')
LABELS=('Overview in window','Overview via local anchors','Local2D barycenter','Local2D attraction','Local3D barycenter','Local3D attraction')


def refresh():
    reg=ROOT/'registrations/hierarchy-finer-atlas-v1.json'
    if not reg.exists():return []
    r=read(reg);f=r['forecasts'];events=[];lines=['# Do smaller fixed regions recover useful detail?','',
        f'[Paired figure](figures/finer-atlas-four-million.svg) · [Prospective plan](finer-atlas-proposal.md) · [Frozen registration]({reg}) · [Four-million baseline](window-four-million.md) · [Matched overlap tradeoff](overlap-geometry-arrival.md) · [Resource accounting](resource-accounting.md)','',
        'A single nested change from16 to64 owners keeps the native2D overview and65,536 unique training points fixed. Both local2D and3D maps use the same declared native fitting recipe, with barycentric and attraction insertion. Root filtering and root-through-local-anchor controls remain independent of learned-chart failures.','',
        'Finer regions must lose or retain source coverage at fixed targets. The question is whether improved local resolution compensates for those exclusions. Partition changes also change graph/negative pools, anchor selection, coordinate scale and work; equal support is not equal compute. Independent native charts are not learned sharing across scales.','',
        f"Full new bounds: {f['new_cpu_core_hours_bound']:.3f} CPU-core hours, {f['new_gpu_stage_hours_bound']:.3f} GPU-stage hours and {f['new_retained_gib_bound']:.3f} GiB. Storage including all reservations and closeout at admission: {f['prospective_storage_with_all_reservations_and_closeout_gib']:.3f}/6 GiB.",'',
        'Exactly1,024 exposed density-development families, the same1M/4M source targets and fixed-old-target controls. Original16-owner and boundary cohorts stay fixed for paired inference;64-leaf means are descriptive. Conditional intervals do not include fit/draw variability or confirmation.','']
    for ds,title in [('openalex','OpenAlex'),('monet','MONET')]:
        out=ROOT/'hierarchy'/ds/'finer-atlas-v1';lines+=['## '+title,''];prep=out/'prepare.json'
        if prep.exists():
            v=read(prep);counts=v['training_leaf_counts'];lines += [f"64 training regions contain {min(counts):,}–{max(counts):,} points. Exact old tree prefix, parent owners and inherited root coordinates passed. Calibration leaves without a witness: {v['calibration_unrepresented_leaves']}. [Preparation]({prep}).",'']
        for pop in ('1000000','4000000'):
            lines += [f'### {int(pop):,} current references','', '| Map | 16-owner B15 / B250 / B2000, % | 64-owner B15 / B250 / B2000, % | Fine zero B15, % | Fine coverage, % |','|---|---|---|---|---|']
            for model,label in zip(MODELS,LABELS):
                baseline=read(checked(r['inputs'][ds]['baseline_profiles'][pop][model]));old=baseline['groups']['all']['recall_uncertainty']['mean'];oldtxt=' / '.join(f'{100*x:.3f}' for x in old[:3]);p=out/(pop+'-'+model+'.json')
                if not p.exists():lines.append(f'| {label} | {oldtxt} | Pending or unavailable | — | — |');continue
                g=read(p)['groups']['all'];a=g['recall_uncertainty']['mean'];newtxt=' / '.join(f'{100*x:.3f}' for x in a[:3]);lines.append(f"| [{label}]({p}) | {oldtxt} | {newtxt} | {100*g['zero_recovery_fraction'][0]:.3f} | {100*g['coverage_uncertainty']['mean'][0]:.3f} |")
            lines+=['','Full profiles retain absolute uncertainty, all six budgets, tails, full source denominators, unreachable inverse budgets, source excess, collision density and candidate payload.',''];p=out/(pop+'-contrasts.json')
            if p.exists():
                v=read(p);lines+=['| Controlled change | B15, pp [95% CI] | B250 | B2000 | Original margins |','|---|---|---|---|---|']
                for c in v['comparisons']:
                    a=c['groups']['all'];g=c['useful_frontier'];msg='Explanatory interaction' if g is None else ', '.join(k+': '+('pass' if val else 'not passed') for k,val in g.items())
                    lines.append(f"| {c['name']} | {interval(a,0)} | {interval(a,1)} | {interval(a,2)} | {msg} |")
                lines += ['',f"[All paired cohorts and unavailable contrasts]({p}); scientific status: {v['scientific_status']}. A failed margin limits the named contrast, not a whole map family.",'']
                selected=[c for c in v['comparisons'] if c['name'] in ('partition_local_attraction','partition_d3_attraction')];effects='; '.join(c['name']+' B15 '+interval(c['groups']['all'],0)+'pp, B2000 '+interval(c['groups']['all'],2)+'pp' for c in selected)
                events.append((str(p),f"### {title} — finer persistent charts at {int(pop):,} references\n\n**What did we test?** One nested16→64 partition at fixed overview and unique support, in2D and3D. **What changed?** Filtering, anchor pools, geometry and arrival placement have matched controls. **What did we learn?** {effects or 'No complete principal pair; consult missing-cell evidence.'} **How certain?** Qualified64-owner scores, full-reference calibration oracles and paired conditional intervals on1,024 exposed families/fixed maps. **What remains unanswered?** Whether the tradeoff supports a useful display/navigation policy, broader populations and learned sharing across scales. **Distinguishing observation:** Fixed-old-target contrasts separate competition from source-neighbor replacement; paired coverage/payload and root/anchor controls separate exclusion from coordinate-placement gains. [Full evidence]({p}).\n"))
        p=out/'density-contrasts.json'
        if p.exists():
            v=read(p);lines += ['### Additional competition versus new source targets','', '| Map / effect | B15, pp [95% CI] | B250 | B2000 |','|---|---|---|---|']
            for c in v['comparisons']:lines.append(f"| {c['model']} / {c['name']} | {interval(c['paired'],0)} | {interval(c['paired'],1)} | {interval(c['paired'],2)} |")
            lines += ['',f'[Density decomposition and missing comparisons]({p}). Fractional budgets grow; monotonicity checks apply only to the three fixed budgets.','']
        for dim in (2,3):
            p=out/f'movement-d{dim}.json'
            if p.exists() and read(p).get('scientific_status')=='complete':
                v=read(p);a=v['mean_intervals'];lines += [f'### {dim}D movement and chart disagreement','','| Quantity / overview RMS | Mean [95% CI] |','|---|---|']
                for i,name in enumerate(v['metric_order']):lo,hi=a['ci95_percentile'][i];lines.append(f"| {name} | {a['mean'][i]:.4f} [{lo:.4f}, {hi:.4f}] |")
                lines+=['',f'[Training-only transforms and full tails]({p}). Fine siblings represent smaller region pairs than the old16-owner study. Version movement differs from arrival drift; this is not a continuous or semantic seam guarantee.','']
        p=out/'performance.json'
        if p.exists():
            v=read(p);lines += ['### Complete new-point insertion','',f"First {v['cold']['model']} point in a fresh worker: {v['cold']['module_entry_to_ready_first_point_seconds']:.3f}s.",'','| Map | Arrivals | Warm median, ms |','|---|---|---|']
            for c in v['warm']:
                if c['rows'] in (1,1024):lines.append(f"| {c['model']} | {c['rows']} | {1000*c['summary']['complete_request_seconds']['median']:.3f} |")
            lines += ['',f'[All observations, resident state and scope]({p}). Source/PCA, overview lookup, routing and local insertion count. Encoder, static-coordinate lookup, rendering and network are excluded. Ordered shared-host observations are not causal speedups or latency-tail guarantees.','']
        failed=[]
        for p in (ROOT/'jobs').glob('49-finer-*-'+ds+'*/receipt.json'):
            v=read(p)
            if v['status']!='complete':failed.append(p)
        if failed:lines += ['Failed or interrupted attempts remain charged: '+', '.join(f'[{p.parent.name}]({p})' for p in failed)+'. Missing scientific comparisons remain unresolved.','']
    lines += ['Validity, mechanism, utility and promotion remain separate. No confirmation or promotion is assessed. The64-window coordinate-index cost has not been measured;16-window lookup timings cannot be transferred to it.','']
    lines += ['Artifact availability: The completed H18 2D/3D full four-million coordinate payloads were retired after all consumers completed. Exact one-million reference prefixes, all query/alignment members, fitted charts and scientific profiles remain. [Retention ledger and replay requirements](closed-chart-retirement.md). This is not a lossless full-cache archive.','']
    (DOCS/'finer-atlas.md').write_text('\n'.join(lines));return events
