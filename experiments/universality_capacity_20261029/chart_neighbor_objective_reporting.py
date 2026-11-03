"""Unbound direct local-order distillation report."""
from .common import *
from .chart_resolution_depth_reporting import interval


def refresh():
    reg=ROOT/'registrations/hierarchy-chart-neighbor-objective-v1.json'
    if not reg.exists():return []
    r=read(reg);f=r['forecasts'];events=[]
    lines=['# Does direct neighbor ordering preserve learned map detail?','',
        '[Prospective design](chart-neighbor-objective-plan.md) · [Coordinate weighting and depth](chart-resolution-depth.md) · [Population stress](chart-population.md) · [Synthesis](window-synthesis.md)','',
        'H41 keeps H25’s function, exact initialization, labels, normalization, query draws and update count. It adds a direct ordering loss between a nearby positive and a nearby negative in the existing teacher coordinates. The coefficient is fixed at0.01, with two fixed ID-selected training pairs per query and a separate pair-choice RNG. This tests one objective/supervision recipe. Additional pair inputs change computation and exposure; equal query updates are not equal FLOPs or identical total input exposure.','',
        'A positive comes from the teacher’s first15 self-excluded neighbors; a negative comes from ranks16–64 in the same parent. Temperature uses that training point’s15th-neighbor radius with a registered floor. Both teacher probabilities and student logits concern native3D distance ordering. The original coordinate MSE remains. These constraints derive from existing teacher labels; they introduce no new source graph or dataset.','',
        f'[Registration]({reg}). Full new bounds: **{f["new_gpu_stage_hours_bound"]:.3f} GPU-stage hours, {f["new_cpu_core_hours_bound"]:.3f} CPU-core hours, {f["new_retained_gib_bound"]:.3f} GiB**. [Actual and inherited costs](resource-accounting.md). The explicit target-wave barrier protects the small storage margin; later CPU evaluation and GPU work remain independent.','']
    lines += ['**Artifact availability:** H41 final weights, normalization, pair banks, query arrays and results remain available. Completed consumers allowed retirement of optimizer containers and reproducible1M reference arrays. Both query and pair RNG states were retained exactly; immediate Adam continuation requires reconstruction. [Retirement ledger]('+str(ROOT/'retentions/closed-neighbor-state-v1/complete.json')+').','']
    for ds,title in [('openalex','OpenAlex'),('monet','MONET')]:
        out=ROOT/'hierarchy'/ds/'chart-neighbor-objective-v1';cell=out/'neighborhood';lines+=['## '+title,'']
        p=out/'pair-targets.json'
        if p.exists():
            v=read(p);parents=v['parents'];rows=sum(x['stats']['rows'] for x in parents);zero=sum(x['stats']['zero_radius_rows'] for x in parents);ties=sum(x['stats']['expanded_cutoff_ties'] for x in parents)
            lines += [f'**Training target bank:** {rows:,} existing teacher rows and {2*rows:,} selected pairs; {zero:,} zero-radius rows and {ties:,} cutoff-tie expansions. All16×32 exhaustive neighbor/radius witnesses pass. [Exact banks, group identities and parent statistics]({p}).','']
        p=cell/'fit-d3.json'
        if p.exists():
            v=read(p);counts=v['training_rows_per_owner'];weighted=lambda e:sum(n*sum(a)/3 for n,a in zip(counts,e))/sum(counts)
            lines += [f'All {v["successful_updates"]:,} updates completed with exact H25 initialization and baseline replay. Full training MSE, weighted by original row counts: **{weighted(v["baseline_training_mse_per_owner_axis"]):.6f} baseline → {weighted(v["training_normalized_mse_per_owner_axis"]):.6f} candidate**. [Curves, final model and state]({p}).','',
                '| Function on all fixed training pairs | BCE, equal mean over parents | Positive closer, equal mean over parents |','|---|---:|---:|']
            for name,key in [('H25','baseline_pair_diagnostics'),('Candidate','training_pair_diagnostics')]:
                records=v[key];lines.append(f'| {name} | {sum(x["BCE_mean"] for x in records)/16:.6f} | {100*sum(x["student_positive_closer_fraction"] for x in records)/16:.3f}% |')
            lines += ['', 'These diagnostics evaluate both stored pairs using public native coordinates in float64. The optimized minibatch loss uses float32 and one sampled pair per query. Pair ordering is not a full training top15-retention measure; teacher ties and per-parent results remain in the fit record.','']
        else:
            p=cell/'fit-attempt.json';lines += [('Unresolved fit: '+read(p).get('reason','see attempt')+f'. [Attempt]({p}).') if p.exists() else 'Fit pending or active.','']
        lines+=['| Map at1M references | B15, % | B250, % | B2000, % | Zero B15, % | Coverage, % |','|---|---:|---:|---:|---:|---:|']
        for name,p in [('Teacher',Path(r['inputs'][ds]['baseline_profiles']['d3']['path'])),('H25 baseline',Path(r['baseline_profiles'][ds]['path'])),('Local-order candidate',cell/'d3-profile.json')]:
            if not p.exists():lines.append(f'| {name} | Pending / unresolved | — | — | — | — |');continue
            g=read(p)['groups']['all'];m=g['recall_uncertainty']['mean'];lines.append(f'| [{name}]({p}) | {100*m[0]:.3f} | {100*m[1]:.3f} | {100*m[2]:.3f} | {100*g["zero_recovery_fraction"][0]:.3f} | {100*g["coverage_uncertainty"]["mean"][0]:.3f} |')
        lines += ['', 'The complete six-budget/tail/coverage/inverse/source-excess/density/collision/owner-boundary profiles are linked above. Visible windows and eligible reference counts stay fixed.','']
        p=out/'contrasts.json'
        if p.exists():
            v=read(p);lines+=['| Candidate minus control | B15, pp [95% CI] | B250 | B2000 | Original guards |','|---|---|---|---|---|']
            for c in v['comparisons']:
                gate=', '.join(k+': '+('passed' if passed else 'not passed') for k,passed in c['registered_utility'].items())
                lines.append('| '+c['name']+' | '+' | '.join(interval(c['groups']['all'],i) for i in range(3))+' | '+gate+' |')
            lines+=['',f'[All contrasts, teacher fidelity and conditional radius cohorts]({p}). Scientific status **{v["scientific_status"]}**.','',
                '| Function | Mean query MSE | Teacher top15 retention, % | Median error / teacher15 radius |','|---|---:|---:|---:|']
            for d in v['query_diagnostics']:
                m=d['groups']['all']['mean'];rad=d['coordinate_error_per_teacher_radius_quantiles'];median='Unavailable' if rad is None else f'{rad[2]:.3f}'
                lines.append(f'| {d["cell"]} | {m[0]:.6f} | {100*m[1]:.3f} | {median} |')
            findings='; '.join(c['name']+' B15 '+interval(c['groups']['all'],0)+'pp, B2000 '+interval(c['groups']['all'],2)+'pp' for c in v['comparisons'] if c['primary'])
            events.append((str(p),f'### {title} — direct local teacher ordering\n\n**What did we test?** CoordinateMSE plus0.01local-order BCE versus originalH25 at identicalfunction/initialization/labels/queryupdates. **What changed?** Twofixedteachergeometrypairs perrow andextra positive/negativeforwardwork, withindependentpairchoiceRNG. **What did we learn?** {findings or "No valid primary comparison after bounded attempts."}. **How certain?** Exactneighbor/tie/resume/query-RNG controls, fullbaseline replay, all-owner map-rank oracles andconditionalfamilyintervals. **What remains unanswered?** Otherlossscales/targetbanks, exposure/optimization conflict, newpopulation behavior, fitrobustness andshared learnedscales. **Distinguishing observation:** Fulltraining-pair BCE/ordering andMSE versusunseenqueryfidelity/sourcequality separatefailuretolearnthisconstraint frompoortransfer orgeometrytradeoffs. [Evidence]({p}).\n'))
        p=cell/'movement.json'
        if p.exists():lines += ['', f'[Full overview, neighboring-parent and teacher movement profile]({p}).','']
        p=out/'performance.json'
        if p.exists():
            v=read(p)
            if 'warm' in v:
                lines+=['| Function | Request rows | Whole request median, ms | Local operation median, ms |','|---|---:|---:|---:|']
                for c in v['warm']:
                    if c['rows'] in (1,1024):lines.append(f'| {c["cell"]} | {c["rows"]} | {1000*c["summary"]["complete_request_seconds"]["median"]:.3f} | {1000*c["summary"]["local_prediction_or_insertion_seconds"]["median"]:.3f} |')
            lines += ['', f'[All timings, cold scope, memory and identity checks]({p}). Pair banks are training-only; source/PCA, overview lookup, routing and local placement are included. Encoding, coordinate-index lookup, updates, rendering and network are separate.','']
    lines += ['**Validity:** qualified implementation, exact roles and exhaustive ranks. **Mechanism:** direct local ordering at fixed function and query-update recipe, with extra constraints and compute. **Utility:** original improvement/preservation guards plus full movement/cost profiles. **Promotion:** not assessed.','',
        'Intervals condition on fixed fits and exposed development families. No seed/draw replication, confirmation or coefficient sweep was performed. An invalid or cost-limited comparison stays unresolved; a failed gate does not reject neighborhood-preserving objectives as a family.','']
    (DOCS/'chart-neighbor-objective.md').write_text('\n'.join(lines));return events
