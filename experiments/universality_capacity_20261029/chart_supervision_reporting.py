"""Unbound report of supervision coverage, including pending admission."""
from .common import *
from .window_population_reporting import interval


def refresh():
    reg=ROOT/'registrations/hierarchy-chart-supervision-v1.json';ops=ROOT/'registrations/operations-chart-supervision-followup-v1.json'
    if not reg.exists() and not ops.exists():return []
    events=[];lines=['# Can broader supervision improve the same chart function?','', '[Prospective design](chart-supervision-coverage-proposal.md) · [Capacity/work evidence](chart-capacity-work.md) · [Question synthesis](window-synthesis.md) · [Accounting](resource-accounting.md)','',
        'H25 increases distinct supervised training arrivals from 196,608 to 737,856 in both datasets. The native 3D teacher, 16-window overview, width128 student, 16,384 updates, initialization, optimizer and original coordinate normalization remain fixed. The old target set is retained exactly; 541,248 labels are added from existing training roles. Total source exposure becomes exactly one million rows.','',
        'The primary control is H23 small/long in both datasets, irrespective of its earlier quality. More training rows imply fewer expected revisits at the same update budget. Teacher and small/short profiles remain separate context. The experiment tests broader supervised exposure, not an equal-epoch comparison or learned sharing across scales.','']
    if not reg.exists():
        o=read(ops);f=o['planned_unadmitted_forecast'];lines += [f'**Design and source code frozen; scientific roster not yet admitted.** [Operational registration]({ops}).', '',
            'The durable controller waits for the full-population consumers to close, verifies and retires only their consumed H24 full-coordinate caches while retaining exact 1M/query prefixes, then checks the entire scientific roster against actual resource usage, all pending bounds, physical floors and both cutoffs. The separate window mechanism investigation can continue. No outcome from either window experiment selects this roster.','',
            f"Planned new ceilings: {f['new_gpu_stage_hours_bound']:.3f} GPU-stage hours, {f['new_cpu_core_hours_bound']:.3f} CPU-core hours, {f['new_retained_gib_bound']:.3f} GiB. These are not yet scientific spending authority; completed retirement and a passing admission forecast are required.",'']
        for label,name in [('Cache-retirement admission','chart-supervision-retirement-admission-v1.json'),('Scientific admission','chart-supervision-admission-v1.json')]:
            p=ROOT/'audits'/name
            if p.exists():
                v=read(p);lines += [f"{label}: admitted **{v['admitted']}**. {v.get('reason','')} [Receipt]({p}).",'']
        (DOCS/'chart-supervision.md').write_text('\n'.join(lines));return events
    r=read(reg);f=r['forecasts'];lines += [f"**Scientific roster admitted.** [Frozen registration]({reg}). Full new bounds: {f['new_gpu_stage_hours_bound']:.3f} GPU-stage hours, {f['new_cpu_core_hours_bound']:.3f} CPU-core hours and {f['new_retained_gib_bound']:.3f} GiB.",'']
    if (ROOT/'retentions/closed-student-state-v1/complete.json').exists():
        lines += ['Completed optimizer snapshots and reference caches are retired with final models, query arrays and scientific results retained. Immediate optimizer continuation requires a new admitted reconstruction. [Artifact availability](closed-chart-retirement.md).', '']
    for ds,title in [('openalex','OpenAlex'),('monet','MONET')]:
        out=ROOT/'hierarchy'/ds/'chart-supervision-v1';cell=out/'broad_supervision';lines += ['## '+title,'']
        target=out/'targets.json'
        if target.exists():
            v=read(target);lines += [f"{v['student_supervision_rows']:,} teacher labels available; all {v['old_prefix_rows']:,} old target/root/owner/ID records remain exact. [Target identities and construction cost]({target}).",'']
        fit=cell/'fit-d3.json'
        if fit.exists():
            v=read(fit);lines += ['| Fixed training subset | Old student MSE | New student MSE | Rows |','|---|---|---|---|']
            for q in v['training_partition_diagnostics']:lines.append(f"| {q['name']} | {q['old_student_row_weighted_mse']:.6f} | {q['new_student_row_weighted_mse']:.6f} | {q['rows']:,} |")
            lines += ['',f"Normalized MSE uses the unchanged original axis weights. These are training-role diagnostics, not unseen-query results. The old student on the common prefix exactly reproduces its original training summary. [Fit, learning curve, state history and exposure]({fit}).",'']
        lines += ['| Model | B15, % | B250, % | B2000, % | Zero B15, % | Coverage, % |','|---|---|---|---|---|---|']
        paths=[('Native teacher',checked(r['inputs'][ds]['baseline_profiles']['d3'])),('Small/short context',checked(r['short_profiles'][ds])),('Small/long control',checked(r['baseline_profiles'][ds])),('Broader supervision',cell/'d3-profile.json')]
        for label,p in paths:
            if not p.exists():lines.append(f'| {label} | Pending or unresolved | — | — | — | — |');continue
            g=read(p)['groups']['all'];m=g['recall_uncertainty']['mean'];lines.append(f"| [{label}]({p}) | {100*m[0]:.3f} | {100*m[1]:.3f} | {100*m[2]:.3f} | {100*g['zero_recovery_fraction'][0]:.3f} | {100*g['coverage_uncertainty']['mean'][0]:.3f} |")
        lines += ['','Linked profiles retain all six budgets, absolute uncertainty, tails, inverse budgets, source excess, candidate counts, density/collisions and original cohorts.','']
        p=out/'contrasts.json'
        if p.exists():
            v=read(p);lines += ['| Change | B15, pp [95% CI] | B250 | B2000 |','|---|---|---|---|']
            for c in v['comparisons']:g=c['groups']['all'];lines.append(f"| {c['name']} | {interval(g,0)} | {interval(g,1)} | {interval(g,2)} |")
            lines += ['',f"[Full conditional contrasts, unchanged usefulness/preservation guards and missing cells]({p}). Scientific status **{v['scientific_status']}**. The primary coverage effect and teacher-preservation question remain separate.",'']
            for a in v['teacher_neighbor_fidelity']:lines += [f"Teacher top15 retention, {a['cell']}: {interval(a['mean_interval'],0)}%.",'']
            primary=next((c for c in v['comparisons'] if c['primary']),None);finding='No valid new comparison; inspect missing cells and cost limits.' if primary is None else 'Broader-minus-matched supervision: B15 '+interval(primary['groups']['all'],0)+' pp; B250 '+interval(primary['groups']['all'],1)+' pp; B2000 '+interval(primary['groups']['all'],2)+' pp.'
            events.append((str(p),f"### {title} — broader supervision at fixed model and work\n\n**What did we test?** 737,856 versus196,608 supervised arrivals for the same width128/16,384-update native3D chart function. **What changed?** Distinct training coverage and expected revisits; teacher, original normalization, optimizer horizon and reference population stayed fixed. **What did we learn?** {finding} **How certain?** Exact prefix/identity/normalization controls and conditional family intervals on1,024 exposed families; one fit percondition, no replication or confirmation. **What remains unanswered?** Local relational objectives, other function families and independent-fit behavior. **Distinguishing observation:** Improved query coordinate error with persistent neighborhood loss would support a local-fidelity objective investigation; improved neighborhood quality at fixed model/work would support the coverage explanation. [Evidence]({p}).\n"))
        p=cell/'movement.json'
        if p.exists():
            v=read(p);lines += ['| Query movement/error | Mean | 95% conditional interval |','|---|---|---|']
            for i,name in enumerate(v['metric_order']):m=v['mean_intervals']['mean'][i];lo,hi=v['mean_intervals']['ci95_percentile'][i];lines.append(f'| {name} | {m:.6f} | [{lo:.6f}, {hi:.6f}] |')
            lines += ['',f"[Quantiles, per-query errors and fixed teacher-frame transforms]({p}). RMS displacements and normalized MSE have different units. Sampled sibling disagreement is not a continuity bound.",'']
        p=out/'performance.json'
        if p.exists():
            v=read(p)
            if 'warm' in v:
                lines += ['| Pipeline | Batch | Whole request, ms | Local operation, ms |','|---|---|---|---|']
                for a in v['warm']:
                    if a['rows'] in (1,1024):lines.append(f"| {a['cell']} | {a['rows']} | {1000*a['summary']['complete_request_seconds']['median']:.3f} | {1000*a['summary']['local_prediction_or_insertion_seconds']['median']:.3f} |")
                lines += ['',f"Cold prototype first new-student request: {v['cold']['module_entry_to_ready_first_point_seconds']:.3f}s. [All ordered observations, component costs and memory]({p}). The original source index for the overview remains required. Three ordered observations do not establish latency tails.",'']
    lines += ['Validity, mechanism, utility and promotion remain separate. No promotion is assessed. The same fixed one-million reference population is used throughout; full-population deployment remains a separate question.','']
    (DOCS/'chart-supervision.md').write_text('\n'.join(lines));return events
