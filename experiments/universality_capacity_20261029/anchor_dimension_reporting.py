"""Unbound living presentation of the retained-chart dimension/objective study."""
from .common import *


def interval(ci,i):
    lo,hi=ci['ci95_percentile'][i]
    return f"{100*ci['mean'][i]:+.3f} [{100*lo:+.3f}, {100*hi:+.3f}]"


def refresh():
    reg=ROOT/'registrations/hierarchy-anchor-dimension-v1.json'
    if not reg.exists():return []
    r=read(reg);events=[]
    lines=['# Do 3D detail and better new-point placement combine?', '',
        f'[Frozen registration]({reg}) · [Question, controls and stopping rules](anchor-dimension-plan.md) · [Resources](resource-accounting.md)', '',
        'This comparison reuses three completed cells:2D barycentric charts,2D attraction-only placement, and3D barycentric charts. The only new cell places arrivals independently into the existing3D charts with the same attraction-only objective. Both datasets retain the same65,536-point support,16source windows, exact source15 anchors/weights, and2D overview. No chart is refitted.', '',
        'Dimension and point-placement main effects are reported alongside their paired interaction and the combined change. Dimension also changes inherited chart scale and optimization history; the same bounded32-iteration solver need not be equally close to convergence. Loss, gradient, stop and movement profiles constrain the interpretation. This placement experiment does not solve inter-chart seams.', '',
        'Quality uses the same4,096 exposed development queries. The65,536/262,144 reference populations and fixed65,536-target contrast distinguish competition from changing source targets. All intervals condition on these fitted maps and queries; no fit/draw replication, full-corpus generality or confirmation is claimed.', '',
        f"New full-stage bounds are {r['forecasts']['new_cpu_core_hours_bound']:.3f} CPU-core hours and {r['forecasts']['new_gpu_stage_hours_bound']:.3f} GPU-stage hours, plus0.045GiB retained storage. The complete enrolled bounds at admission are {r['forecasts']['campaign_cpu_core_hours_full_enrolled_bound']:.3f}/232 CPU-core hours before closeout reserve and {r['forecasts']['campaign_gpu_stage_hours_full_enrolled_bound']:.3f}/24 GPU-stage hours. Combined serial storage forecast: {r['forecasts']['combined_serial_peak_gib']:.3f}/6GiB. These are bounds, not spending targets.", '']
    q=ROOT/'reports/hierarchy-anchor-dimension-qualification-v1.json'
    if q.exists():
        v=read(q);lines += [f"Numerical qualification: **{v['status']}**. Original2D fixture coordinates and optimizer statistics agree bitwise. The independent2D/3D finite-difference gradient maximum absolute error is {v['independent_gradient_max_abs_error']:.3g}. Three-dimensional descent, fixed training coordinates, order/singleton/mixed/duplicate/reload checks pass; the existing exact3D rank qualification is reused. [Receipt]({q}).",'']
    else:lines += ['Qualification is pending; no new scientific result is claimed.','']
    for ds in ('openalex','monet'):
        out=ROOT/'hierarchy'/ds/'anchor-dimension-source-v1'
        lines += ['## '+ds, '',
            '| References / target / contrast | B15 change, pp [95% CI] | B250 | B2000 | Zero-B15 change | Evidence |',
            '|---|---|---|---|---|---|']
        completed=0
        for pop in ('65536','262144','262144-fixed65536'):
            p=out/(pop+'-factorial.json')
            if not p.exists():continue
            v=read(p);completed+=1
            for c in v['comparisons']:
                ci=c['groups']['all']
                lines.append(f"| {pop} / {c['name']} | {interval(ci,0)} | {interval(ci,1)} | {interval(ci,2)} | {interval(ci,6)} | [All features and source cohorts]({p}) |")
            if pop=='262144':
                rows={c['name']:c['groups']['all'] for c in v['comparisons']}
                events.append((str(p),f"### {ds} — 3D geometry and independent arrival placement\n\n**What did we test?** The retained-chart2D/3D by barycenter/attraction comparison. **What changed?** Only the missing3D arrival rule was computed; all source windows, anchors and fitted coordinates stay fixed. **What did we learn?** Attraction within3D changes B15 {interval(rows['objective_3d'],0)}pp and B250 {interval(rows['objective_3d'],1)}pp. The dimension/objective interaction is B15 {interval(rows['dimension_objective_interaction'],0)}pp, B250 {interval(rows['dimension_objective_interaction'],1)}pp, B2000 {interval(rows['dimension_objective_interaction'],2)}pp. **How certain?** Conditional paired family intervals on4,096 exposed queries; fixed fits only. **What remains unanswered?** Chart-scale/optimizer effects, cross-window seams and full-corpus placement. **Distinguishing observation:** The dimension effect after attraction, fixed-target competition, optimizer stop/gradient distributions and whole-pipeline costs distinguish useful combination from a mean-only gain. [Full factorial]({p}).\n"))
        if not completed:lines+=['| Pending | — | — | — | — | — |']
        p=out/'262144-attraction.json'
        if p.exists():
            v=read(p);g=v['groups']['all'];ci=g['recall_uncertainty']
            lines += ['',f"At262,144 clean references,3D attraction recovery is B15 {100*ci['mean'][0]:.3f}%, B250 {100*ci['mean'][1]:.3f}%, B2000 {100*ci['mean'][2]:.3f}%; zero-B15 fraction {100*g['zero_recovery_fraction'][0]:.3f}%. [Absolute uncertainty, all six budgets, source cohorts, inverse-budget tails, coverage and collisions]({p}).",'']
            coverage=g['coverage_uncertainty'];lo,hi=coverage['ci95_percentile'][0];inv=g['inverse_budget'];half=inv['targets'].index(.5);quant=inv['reached_only_quantiles'][half]
            lines += [f"The owner window contains only {100*g['mean_coverage']:.3f}% of source15 mass on average [95% conditional family interval {100*lo:.3f},{100*hi:.3f}]. Recovering half of the full source15 target mass is structurally unreachable for {100*inv['unreachable_fraction'][half]:.3f}% of queries under this window restriction. Among the remaining queries, the median required candidate budget is {quant[1]:,.1f}, with a descriptive95th percentile of {quant[3]:,.1f}. Those reached-only quantiles exclude the unreachable queries. Mean top15 cosine-distance excess over the source15 cutoff is {g['distance_excess_top15']['mean']:.4f}; the linked profile retains its tail distribution.",'']
        p=out/'movement.json'
        if p.exists():
            v=read(p);s=v['optimizer_development']['attraction'];quant=s['quantiles']
            lines += [f"The development-query optimizer stops are {s['stop_counts']} ({s['stop_meanings']}). Median/p95 final gradient norm is {quant[5][2]:.6g}/{quant[5][4]:.6g}; median/p95 accepted steps is {quant[3][2]:.1f}/{quant[3][4]:.1f}. Chart-normalized version movement and full loss/gradient distributions are [retained here]({p}). Hitting32 steps is an iteration-bound stop, not convergence.",'']
        p=out/'density-contrasts.json'
        if p.exists():lines += [f'[Fixed-target competition and target-change profiles, including monotonicity checks]({p}).','']
        p=out/'performance.json'
        if p.exists():
            v=read(p);lines += [f"Fresh-worker first attraction point: {v['cold']['module_entry_to_ready_first_point_seconds']:.3f}s from module entry. Resident source support: {v['resident_support_bytes']/1024**2:.1f}MiB; retained2D overview plus3D chart coordinates: {v['coordinate_bytes']/1024**2:.3f}MiB. [Complete request components and raw observations]({p}).",'',
                '| Rule / request size | Median complete warm request, ms | Observed min–max, ms |','|---|---|---|']
            for row in v['warm']:
                t=row['summary']['complete_request_seconds']
                lines.append(f"| {row['model']} / {row['rows']} | {1000*t['median']:.3f} | {1000*t['minimum']:.3f}–{1000*t['maximum']:.3f} |")
            lines+=['','These observations include existing-embedding source/PCA, exact support lookup, retained2D overview, routing and local3D placement. Encoder, map-neighbor ranking, network and rendering are excluded. Shared-host/order effects and three observations do not establish causal speedup or latency-tail guarantees.','']
        else:lines += ['Complete insertion timing awaits its normal GPU lease; CPU quality progress is independent.','']
    if all((ROOT/'hierarchy'/ds/'anchor-dimension-source-v1/262144-factorial.json').exists() for ds in ('openalex','monet')):
        lines += ['## What changed in our understanding', '',
            'The two interventions still help together, but their gains are not uniformly additive. At262,144 references,3D attraction improves B15 over3D barycenters by2.843pp [2.596,3.104] in OpenAlex and2.752pp [2.458,3.055] in MONET. After attraction is already used,3D still improves B15 over2D by2.093pp [1.873,2.319] and2.065pp [1.792,2.345], respectively. Thus improved2D placement does not remove the useful dimensional effect in these source windows.', '',
            'The B15 interaction is unresolved in OpenAlex (+0.145pp [−0.109,+0.400]) and negative in MONET (−0.959pp [−1.265,−0.645]). B250 interactions are negative in both. Attraction also reduces B2000 recovery within3D by0.562pp [0.316,0.798] in OpenAlex and0.477pp [0.277,0.669] in MONET, despite its tighter-budget gains. Within3D, attraction fails the original B2000 non-harm margin in both datasets, despite its tight-budget gains. The combined3D/attraction system still improves all three budgets over2D barycenters at this population. The fixed-target comparisons preserve the broad pattern; the65,536-reference setting has different broad-budget tradeoffs.', '',
            'This supports a useful combination with overlapping benefits and a resolution tradeoff. It does not identify convergence, a universal best insertion objective or a seamless atlas. Many queries reach the32-step bound, while a substantial subset has tiny final gradients. A bounded longer-solve diagnostic would distinguish remaining optimization error from the chosen objective; new frame or overlap controls are needed for seams. Complete insertion timing remains a separate measurement, reported above as it becomes available.', '']
        lines += ['The recovery improvement also reduces zero-B15 failures: attraction within3D lowers their rate by13.940pp [12.378,15.454] in OpenAlex and9.717pp [8.374,11.060] in MONET. Mean source-distance excess falls by0.0332 [0.0316,0.0348] and0.0629 [0.0594,0.0666] cosine-distance units. These are useful improvements alongside the B2000 loss.', '',
            'Coverage is a separate limit that neither dimension nor the arrival objective changes here. The source windows contain only55.858%/54.321% of source15 mass on average in OpenAlex/MONET. Half-source recovery is impossible for43.164%/47.778% of queries under these fixed memberships, regardless of longer point optimization. The separately tested overview windows raise mean coverage to61.551%/73.885%, but still exclude source neighbors. The separately registered [adjacent-window diagnostic](overlap-coverage.md) tests how much of that exclusion is locally recoverable before admitting expensive new layouts. It measures a coverage ceiling; achieved ranking and seamless placement remain separate questions.', '']
    lines += ['Validity, mechanism, utility and promotion remain separate. The original exploratory effect/harm margins are unchanged; the interaction has no promotion gate. Missing or cost-limited comparisons remain unresolved. Within a frozen version, later arrivals leave previous coordinates unchanged. Switching the placement rule is a version change. Raw local frames do not define one unrestricted global distance.','']
    (DOCS/'anchor-dimension.md').write_text('\n'.join(lines))
    return events
