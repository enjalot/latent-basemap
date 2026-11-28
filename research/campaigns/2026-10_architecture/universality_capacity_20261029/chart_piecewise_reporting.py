"""Unbound report for function locality with unchanged visible chart coverage."""
from .common import *
from .chart_resolution_depth_reporting import interval


def refresh():
    reg=ROOT/'registrations/hierarchy-chart-piecewise-v1.json'
    if not reg.exists():return []
    r=read(reg);f=r['forecasts'];events=[]
    lines=['# Smaller learned pieces inside the same visible map','',
        '[Design](chart-piecewise-plan.md) · [Objective and depth controls](chart-resolution-depth.md) · [Scientific synthesis](window-synthesis.md)','',
        'H39 compares the completed H25 function with four smaller routed functions inside each unchanged parent chart. The teacher coordinates, 16 visible charts, reference eligibility, supervision, parent normalization and sampling stay fixed. The existing 64-leaf overview tree selects the new internal functions. This separates function allocation from the source-coverage loss caused by displaying more windows.','',
        '| Function allocation | Per-head architecture | Total parameters |',
        '|---|---|---:|','| H25: 16 parent heads | 768→128→128→3 | 1,845,296 |',
        '| H39: 64 internal heads | 768→36→36→3 | 1,864,128 |','',
        'The candidate has 1.02054% more parameters and a different shape-specific initialization. It is one allocation intervention, not an exactly parameter-matched factorial or evidence of sharing across learned scales. All 737,856 labels, 16,384 updates and 256 sampled rows per original parent are unchanged. Padding and routing change computation; the loss gathers predictions back into the original sample order before calculating the original parent MSE.','',
        f'[Frozen registration]({reg}). Full new bounds: **{f["new_gpu_stage_hours_bound"]:.3f} GPU-stage hours, {f["new_cpu_core_hours_bound"]:.3f} CPU-core hours, {f["new_retained_gib_bound"]:.3f} GiB**. [Actual charges and inherited costs](resource-accounting.md).','']
    retirement=ROOT/'retentions/closed-chart-controls-v1/complete.json'
    if retirement.exists():
        lines += [f'**Artifact availability:** after H39 and H40 closed, the original optimizer containers and repeatable1M reference arrays were retired. Every final model, normalization, query/sibling/subhead array and scientific profile remains; immediate optimizer continuation is unavailable. [Exact retention ledger]({retirement}) · [Availability policy](closed-chart-retirement.md).', '']
    for ds,title in [('openalex','OpenAlex'),('monet','MONET')]:
        out=ROOT/'hierarchy'/ds/'chart-piecewise-v1';cell=out/'piecewise';lines+=['## '+title,'']
        fit=cell/'fit-d3.json'
        if fit.exists():
            v=read(fit);counts=v['training_rows_per_owner'];err=v['training_normalized_mse_per_owner_axis'];base=v['baseline_training_mse_per_owner_axis']
            weighted=lambda e:sum(n*sum(row)/3 for n,row in zip(counts,e))/sum(counts)
            lines += [f'All {v["successful_updates"]:,} updates completed. Unweighted training MSE, weighted by original row counts: **{weighted(base):.6f} H25 → {weighted(err):.6f} candidate**. The full original H25 training summary replayed exactly. [Training curves, parent/subhead errors, sampling group identities and final state]({fit}).','']
        else:
            p=cell/'fit-attempt.json'
            lines += [('Unresolved fit: '+read(p).get('reason','see attempt')+f'. [Attempt]({p}).') if p.exists() else 'Fit pending.','']
        lines += ['| Map | B15, % | B250, % | B2000, % | Zero B15, % | Coverage, % |','|---|---:|---:|---:|---:|---:|']
        for name,p in [('Teacher',Path(r['inputs'][ds]['baseline_profiles']['d3']['path'])),('H25 baseline',Path(r['baseline_profiles'][ds]['path'])),('Piecewise candidate',cell/'d3-profile.json')]:
            if not p.exists():lines.append(f'| {name} | Pending or unresolved | — | — | — | — |');continue
            g=read(p)['groups']['all'];m=g['recall_uncertainty']['mean']
            lines.append(f'| [{name}]({p}) | {100*m[0]:.3f} | {100*m[1]:.3f} | {100*m[2]:.3f} | {100*g["zero_recovery_fraction"][0]:.3f} | {100*g["coverage_uncertainty"]["mean"][0]:.3f} |')
        lines += ['', 'All six budgets, tails, source excess, density/collisions, inverse reachability and owner/boundary cohorts remain in the linked profiles. Source coverage is required to match exactly; the internal function split does not exclude any previously eligible reference.','']
        p=out/'contrasts.json'
        if p.exists():
            v=read(p);lines += ['| Candidate minus control | B15, pp [95% CI] | B250 | B2000 | Registered guards |','|---|---|---|---|---|']
            for c in v['comparisons']:
                gate=', '.join(k+': '+('passed' if passed else 'not passed') for k,passed in c['registered_utility'].items())
                lines.append('| '+c['name']+' | '+' | '.join(interval(c['groups']['all'],i) for i in range(3))+' | '+gate+' |')
            lines += ['', f'Scientific status **{v["scientific_status"]}**. [Paired source-quality changes and teacher fidelity]({p}).','',
                '| Function | Mean query MSE | Teacher top15 retention, % | Median error / teacher15 radius |','|---|---:|---:|---:|']
            for d in v['query_diagnostics']:
                values=d['groups']['all']['mean'];rad=d['coordinate_error_per_teacher_radius_quantiles'];med='Unavailable' if rad is None else f'{rad[2]:.3f}'
                lines.append(f'| {d["cell"]} | {values[0]:.6f} | {100*values[1]:.3f} | {med} |')
            findings='; '.join(c['name']+' B15 '+interval(c['groups']['all'],0)+'pp, B2000 '+interval(c['groups']['all'],2)+'pp' for c in v['comparisons'] if c['primary'])
            events.append((str(p),f'### {title} — local function allocation at fixed visible coverage\n\n**What did we test?** Four smaller internal functions per original chart, at nearly the same total parameter count as H25. **What changed?** Internal routing, head count and width; teacher/visiblewindows/labels/normalization/sampling/horizon stay fixed. **What did we learn?** {findings or "No valid candidate profile after bounded attempts; inspect the unresolved result."}. **How certain?** Qualified packing/RNG/resume/request identities, exact baseline replay and conditional family intervals on one fixed fit. **What remains unanswered?** Other partitions/function classes, a combined objective/depth change, larger populations, fit robustness and genuine learned scale sharing. **Distinguishing observation:** Paired training/query fidelity and source recovery together with internal-sibling discrepancy show whether extra locality buys precision at a discontinuity cost. [Evidence]({p}).\n'))
        p=out/'internal-seams.json'
        if p.exists():
            v=read(p)
            if 'groups' in v:
                mean=v['groups']['all']['mean'];ci=v['groups']['all']['ci95_percentile'];rad=v['teacher_radius_units_quantiles'];median='Unavailable' if rad is None else f'{rad[2]:.3f}'
                lines += [f'**Internal subhead disagreement:** mean native displacement **{mean[0]:.5f} [{ci[0][0]:.5f}, {ci[0][1]:.5f}]**; median displacement / teacher15 radius **{median}**. The old single parent function has no internal head switch. [All parent cohorts, tails, query identities and zero-radius counts]({p}).','',
                    'This sends the same point through its immediate sibling leaf in the same parent coordinate frame. It may extrapolate outside that head’s training region; it does not measure an observed navigation jump or prove continuous seams. No new seam gate was added.','']
            else:lines += [f'Internal disagreement unresolved: {v.get("reason","see attempt")}. [Attempt]({p}).','']
        p=cell/'movement.json'
        if p.exists():lines += [f'[Overview, neighboring-parent and teacher movement profiles]({p}). The neighboring-parent counterfactual follows that parent’s two frozen child cuts; frames are inherited from teacher training.','']
        p=out/'performance.json'
        if p.exists():
            v=read(p)
            if 'warm' in v:
                lines += ['| Function | Request rows | Whole request median, ms | Local operation median, ms |','|---|---:|---:|---:|']
                for c in v['warm']:
                    if c['rows'] in (1,1024):lines.append(f'| {c["cell"]} | {c["rows"]} | {1000*c["summary"]["complete_request_seconds"]["median"]:.3f} | {1000*c["summary"]["local_prediction_or_insertion_seconds"]["median"]:.3f} |')
                lines += ['', f'[All ordered timings, cold-start scope, router/model bytes and memory]({p}). These costs include source/PCA, overview lookup and the candidate’s extra child routing. Encoding, static coordinate lookup, updates, rendering and network are separate.','']
            else:lines += [f'Performance unresolved: {v.get("reason","see attempt")}. [Attempt]({p}).','']
    lines += ['**Validity:** numerical, identity and dense-rank checks precede comparison. **Mechanism:** local function allocation at fixed visible coverage and supervision. **Utility:** the original improvement/preservation guards plus the complete movement/cost profile. **Promotion:** not assessed.','',
        'Intervals condition on fixed fits and exposed development families. No query/draw replication, confirmation, new relationship graph or dataset was added. Missing and cost-limited cells remain unresolved; a failed guard does not reject piecewise maps as a family.','']
    (DOCS/'chart-piecewise.md').write_text('\n'.join(lines));return events
