"""Unbound question report for the independent H37 objective/depth controls."""
from .common import *
from .window_population_reporting import interval


def refresh():
    reg=ROOT/'registrations/hierarchy-chart-resolution-depth-v1.json'
    operation=ROOT/'registrations/operations-chart-resolution-depth-admission-v1.json'
    if not operation.exists():return []
    events=[]
    lines=['# Can local resolution or depth improve a learned chart?', '',
        '[Design and stopping rules](chart-resolution-depth-plan.md) · [Existing supervision control](chart-supervision.md) · [Synthesis](window-synthesis.md)', '',
        'H37 tests two independent changes to the same learned native 3D placement function. One weights coordinate errors by a fixed training-only teacher-neighbor radius. The other adds a hidden layer while keeping the parameter count within 0.115% of the baseline. Both use the same 737,856 existing teacher labels, normalization, 16,384 updates, sampling rule and fixed overview.', '',
        'The two new arms share the completed H25 baseline. They do not form a full objective-by-depth factorial. These are sixteen independent chart functions, with no learned sharing across scales. A failed resolution-weight construction does not block the depth fit.', '']
    if not reg.exists():
        p=ROOT/'audits/chart-resolution-depth-admission-v1.json'
        if p.exists():
            v=read(p);lines += [f'**Not admitted:** {v.get("reason", "see admission record")}. [Admission result]({p}). No scientific comparison is inferred.', '']
        else:
            lines += [f'**Prepared; waiting for actual H36 resource closure.** A [durable admission operation]({operation}) will recheck every full bound and the original deadlines before enrolling science. It grants no GPU authority in advance. No candidate result exists yet.', '']
        (DOCS/'chart-resolution-depth.md').write_text('\n'.join(lines));return []
    retirement=ROOT/'retentions/closed-chart-controls-v1/complete.json'
    if retirement.exists():
        lines += [f'**Continuation-state availability:** after all H37/H40 consumers closed, the final optimizer containers were retired; inference weights, normalization, RNG arrays, tensor hashes, targets and all results remain. Immediate optimizer continuation is unavailable. [Exact retention ledger]({retirement}).', '']
    if (DOCS/'figures/chart-resolution-depth-v1.svg').exists():
        lines += ['![Depth gains and density-weighting tradeoff](figures/chart-resolution-depth-v1.svg)', '', '[Figure sources and values](figures/chart-resolution-depth-v1.sources.json). Top intervals are paired; bottom cohort intervals are marginal descriptive summaries.', '']
    r=read(reg);f=r['forecasts']
    lines += [f'[Frozen scientific registration]({reg}). New full bounds: **{f["new_gpu_stage_hours_bound"]:.3f} GPU-stage hours, {f["new_cpu_core_hours_bound"]:.3f} CPU-core hours, {f["new_retained_gib_bound"]:.3f} GiB**. [Measured accounting](resource-accounting.md).', '',
        'The resolution arm keeps the baseline’s exact initial tensors. Its inverse squared-radius weights are clipped before per-window mean normalization; the final normalized range is reported below. The deeper arm changes layer shape and initialization under the same fixed rule; equal updates are not equal compute. No hyperparameter sweep or outcome-based model selection is used.', '']
    for ds,title in [('openalex','OpenAlex'),('monet','MONET')]:
        out=ROOT/'hierarchy'/ds/'chart-resolution-depth-v1';lines+=['## '+title,'']
        p=out/'weights.json'
        if p.exists():
            v=read(p);records=v['windows'];n=sum(x['rows'] for x in records)
            lines += [f'Training weight construction completed over {n:,} rows. Zero-radius fraction {100*sum(x["zero_radius_rows"] for x in records)/n:.3f}%; low/high clipping fractions before mean normalization {100*sum(x["low_clip_rows"] for x in records)/n:.3f}% / {100*sum(x["high_clip_rows"] for x in records)/n:.3f}%. [All window distributions, effective weighted counts and dense radius witnesses]({p}).', '']
        lines += ['| Cell | Fit state | Parameters | Mean unweighted training MSE |', '|---|---|---:|---:|']
        for cell in ('baseline','resolution','depth'):
            p=Path(r['baseline_fits'][ds]['path']) if cell=='baseline' else out/cell/'fit-d3.json'
            if not p.exists():
                a=out/cell/'fit-attempt.json';state=read(a).get('scientific_status','unresolved') if a.exists() else 'Pending'
                lines.append(f'| {cell} | {state} | — | — |');continue
            v=read(p);counts=v['training_rows_per_owner'];error=v['training_normalized_mse_per_owner_axis']
            mean=sum(n*sum(e)/len(e) for n,e in zip(counts,error))/sum(counts)
            lines.append(f'| [{cell}]({p}) | Complete | {v["parameters"]:,} | {mean:.6f} |')
        lines += ['', 'Training error uses the fixed training role and is not an unseen-quality estimate. New fits also retain weighted errors for both baseline and candidate, full curves, initial tensor hashes and final model/optimizer/RNG state.', '',
            '| Cell | B15, % | B250, % | B2000, % | Zero B15, % | Coverage, % |', '|---|---:|---:|---:|---:|---:|']
        for cell in ('teacher','baseline','resolution','depth'):
            p=Path(r['inputs'][ds]['baseline_profiles']['d3']['path']) if cell=='teacher' else Path(r['baseline_profiles'][ds]['path']) if cell=='baseline' else out/cell/'d3-profile.json'
            if not p.exists():
                lines.append(f'| {cell} | Pending or unresolved | — | — | — | — |');continue
            g=read(p)['groups']['all'];m=g['recall_uncertainty']['mean']
            lines.append(f'| [{cell}]({p}) | {100*m[0]:.3f} | {100*m[1]:.3f} | {100*m[2]:.3f} | {100*g["zero_recovery_fraction"][0]:.3f} | {100*g["coverage_uncertainty"]["mean"][0]:.3f} |')
        lines += ['', 'All six budgets, tails, coverage, inverse reachability, source excess, density/collisions and boundary/owner cohorts remain in the linked profiles.', '']
        p=out/'contrasts.json'
        if p.exists():
            v=read(p);lines+=['| Matched change | B15, pp [95% CI] | B250 | B2000 | Registered guards |','|---|---|---|---|---|']
            for c in v['comparisons']:
                gates=', '.join(k+': '+('passed' if ok else 'not passed') for k,ok in c['registered_utility'].items())
                lines.append('| '+c['name']+' | '+' | '.join(interval(c['groups']['all'],i) for i in range(3))+' | '+gates+' |')
            lines += ['', f'Scientific status **{v["scientific_status"]}**. [All paired cohorts and fidelity diagnostics]({p}).', '',
                '| Cell | Teacher top15 retention, % | Mean normalized query MSE | Median error / teacher15 radius |', '|---|---:|---:|---:|']
            for d in v['query_diagnostics']:
                m=d['groups']['all']['mean'];rad=d['coordinate_error_per_teacher_radius_quantiles'];median='Unavailable' if rad is None else f'{rad[2]:.3f}'
                lines.append(f'| {d["cell"]} | {100*m[1]:.3f} | {m[0]:.6f} | {median} |')
            lines += ['', 'Teacher-radius quartiles are descriptive evaluation cohorts. Zero teacher radii are excluded only from radius-normalized diagnostics and counted explicitly. Conditional family intervals do not measure fit variation.', '']
            lines += ['| Teacher-radius cohort | Cell | Normalized MSE [95% CI] | Teacher top15 retention, % [95% CI] |',
                '|---|---|---|---|']
            for quartile,label in [(0,'Densest quarter'),(3,'Sparsest quarter')]:
                for d in v['query_diagnostics']:
                    g=d['groups'].get('teacher_radius_quartile_'+str(quartile))
                    if not g:continue
                    mean=g['mean'];ci=g['ci95_percentile']
                    lines.append(f'| {label} | {d["cell"]} | {mean[0]:.5f} [{ci[0][0]:.5f}, {ci[0][1]:.5f}] | {100*mean[1]:.3f} [{100*ci[1][0]:.3f}, {100*ci[1][1]:.3f}] |')
            lines += ['', 'These are per-cell cohort intervals, not paired tests of cohort differences. The cohorts use the fixed teacher map radius; they are not natural semantic rarity groups. Interior quartiles and every owner remain in the linked diagnostics.', '']
            finding='; '.join(c['name']+' B15 '+interval(c['groups']['all'],0)+' pp, B2000 '+interval(c['groups']['all'],2)+' pp' for c in v['comparisons'] if c['primary'])
            events.append((str(p),f'### {title} — independent objective and depth controls\n\n**What did we test?** Resolution-weighted coordinate error and a nearly parameter-matched deeper function against the same H25 baseline. **What changed?** One fixed training-only objective weighting or one architecture, with labels, normalization and update schedule unchanged. **What did we learn?** {finding or "No valid candidate comparison; inspect bounded attempts."} **How certain?** Qualified inference/resume, exact roles and baseline training replay, all-owner dense quality checks and conditional family intervals. **What remains unanswered?** Other losses/function classes, a combined interaction, larger populations and fit/transfer robustness. **Distinguishing observation:** Joint changes in training error, teacher-radius fidelity and unseen source recovery separate a local-resolution tradeoff from an approximation or generalization limit. [Evidence]({p}).\n'))
        for cell in ('resolution','depth'):
            p=out/cell/'movement.json'
            if p.exists():lines += [f'[{cell}: overview/sibling/teacher disagreement, intervals and tails]({p}).', '']
        p=out/'performance.json'
        if p.exists():
            v=read(p)
            if 'warm' in v:
                lines+=['| Cell | Request rows | Whole request median, ms | Local operation median, ms |','|---|---:|---:|---:|']
                for c in v['warm']:
                    if c['rows'] in (1,1024):
                        lines.append(f'| {c["cell"]} | {c["rows"]} | {1000*c["summary"]["complete_request_seconds"]["median"]:.3f} | {1000*c["summary"]["local_prediction_or_insertion_seconds"]["median"]:.3f} |')
                lines += ['', f'[All raw timings, batches, cold-start scope, model sizes and memory]({p}). Three ordered host measurements, not production latency tails. Encoding, static index queries, rendering and network remain separate.', '']
    retirement=ROOT/'retentions/closed-resolution-cache-v1/complete.json'
    if retirement.exists():
        lines += [f'**Artifact availability:** the four completed reference-cache containers were retired after all consumers closed. All final model/Adam/RNG states, labels, profiles, contrasts, movement and cost records remain. Every query and sibling prediction is retained exactly in the [named retention ledger]({retirement}). Reconstructing full reference coordinates requires a new admitted execution; original serialized NPZ bytes are not promised. [Storage contract](closed-chart-retirement.md).', '']
    lines += ['Validity, mechanism, utility and promotion are reported separately. No new confirmation or independent scientific replication is used. Missing or cost-limited cells remain unresolved. Current weights, profiles and model bytes must not be inferred from a historical failed attempt.', '']
    (DOCS/'chart-resolution-depth.md').write_text('\n'.join(lines));return events
