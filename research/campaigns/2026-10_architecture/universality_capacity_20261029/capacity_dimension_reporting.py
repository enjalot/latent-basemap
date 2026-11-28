"""Living, unbound presentation of the global width/dimension follow-up."""
from .common import *


def interval(ci,i):
    lo,hi=ci['ci95_percentile'][i]
    return f"{100*ci['mean'][i]:+.3f} [{100*lo:+.3f}, {100*hi:+.3f}]"


def refresh():
    reg=ROOT/'registrations/capacity-dimension-v1.json'
    if not reg.exists():return []
    r=read(reg);events=[]
    lines=['# Does width change the useful native3D operating range?', '',
        f'[Frozen registration]({reg}) · [Scientific rationale](capacity-dimension-plan.md) · [Resources](resource-accounting.md)', '',
        'Two new width2048/native3D/four-million-support fits complete a width1024/2048 by dimension2/3 comparison in OpenAlex and MONET. Retained2D and smaller3D controls supply the other cells. The maps remain frozen as unseen points arrive. This is independent of the hierarchy/window experiments.', '',
        'Support, source graph, seed, sampling recipe, successful-update clock and650,874-update schedule are fixed within each space. Both323,102 and650,874 checkpoints are evaluated. Width changes parameters and compute; dimension changes the output head. Equal updates are not equal FLOPs or elapsed time. All inference uses the original canonical arithmetic and arrival invariance checks.', '',
        'The1M primary profile uses the exposed development role. The separate density comparison uses1024 fixed density-dev queries, CPU-FP32 coordinates, CPU-FP64 source truth, and clean1M/4M reference prefixes. Current and original1M targets remain separate. Neither population establishes full-corpus capacity. Confirmation and sealed reserves stay closed.', '',
        f"New-stage bounds: {r['forecasts']['new_gpu_stage_hours_bound']:.3f} GPU-stage hours and {r['forecasts']['new_cpu_core_hours_bound']:.3f} CPU-core hours. Complete enrolled forecast at admission: {r['forecasts']['campaign_gpu_stage_hours_full_enrolled_bound']:.3f}/24 GPU-stage hours and {r['forecasts']['campaign_cpu_core_hours_full_enrolled_bound']:.3f}/232 CPU-core hours before the closeout reserve. Storage release and its availability tradeoffs are bound in the registration.", '']
    for ds in ('openalex','monet'):
        name=f'{ds}-A4000000-w2048-d3-s42';fp=SECONDARY/'fits'/name/'fit.json'
        lines+=['## '+ds, '']
        if fp.exists():
            f=read(fp);lines+=[f"Fit complete at {f['successful_updates']:,} successful updates; {f['parameter_count']:,} parameters. [Exposure, learning curves, gradient diagnostics and model identities]({fp}).",'']
        else:lines+=['Fit pending or running; no scientific outcome yet.','']
        lines+=['| Updates / paired contrast | B15 change, pp [95% CI] | B250 | B2000 | Zero-B15 change | Evidence |','|---|---|---|---|---|---|']
        for u in (323102,650874):
            p=ROOT/'reports'/f'capacity-factorial-{ds}-u{u}.json'
            if not p.exists():continue
            v=read(p)
            for c in v['comparisons']:
                ci=c['groups']['dev'];label=c['name']
                lines.append(f'| {u:,} / {label} | {interval(ci,0)} | {interval(ci,1)} | {interval(ci,2)} | {interval(ci,6)} | [All features and source regions]({p}) |')
                events.append((str(p)+':'+label,f"### {ds} — global capacity/dimension, {label}, {u:,} updates\n\n**What did we test?** {label} in the registered four-cell width/dimension comparison. **What changed?** The named factor or paired interaction, with support and successful-update history fixed. **What did we learn?** B15 {interval(ci,0)}pp; B250 {interval(ci,1)}pp; B2000 {interval(ci,2)}pp. **How certain?** Conditional paired family intervals on the existing development role, with one fit per cell; no fit/draw or simultaneous inference. **Unanswered:** Whether this changes the dense-population operating range and broad structure at a useful cost. **Distinguishing observation:** The same effect on fixed targets under more competitors, with zero/tail and multiscale profiles retained. [Evidence]({p}).\n"))
        lines+=['','| Clean references / target / contrast | B15 change, pp [95% CI] | B250 | B2000 | Evidence |','|---|---|---|---|---|']
        for n in (1000000,4000000):
            p=ROOT/'reports'/f'capacity-density-factorial-{ds}-r{n}.json'
            if not p.exists():continue
            v=read(p)
            for target,rows in v['readouts'].items():
                for c in rows:
                    ci=c['paired'];lines.append(f"| {n:,} / {target} / {c['name']} | {interval(ci,0)} | {interval(ci,1)} | {interval(ci,2)} | [Full density factorial]({p}) |")
            events.append((str(p),f"### {ds} — capacity/dimension at {n:,} clean references\n\n**Test:** The same four frozen models under denser competition. **Changed:** Reference population, with current and original1M source targets both retained. **Learned:** [The complete paired factorial]({p}) distinguishes width, dimension and interaction at every budget. **Certainty:** Conditional family intervals for the1024 fixed density-development queries. **Unanswered:** Full-corpus width behavior and fit variation remain untested. **Distinguishing observation:** A registered larger population with the same fixed targets and absolute tail profile.\n"))
        p=ROOT/'reports'/f'capacity-geometry-{ds}.json'
        if p.exists():lines+=['',f'[Broad geometry, five neighborhood scales, paired interactions and same-dimensional frame movement]({p}). Existing control measurements are reused with exact ID/value checks; only the new map is measured.','']
        lines+=['','Individual endpoint profiles retain absolute recovery and uncertainty, six budgets, zero fractions, inverse-budget reachability/tails, source excess, source-region cohorts and collisions:','']
        for u in (323102,650874):
            p=ROOT/'scores'/f'{name}-u{u}.json'
            if p.exists():lines.append(f'- [{ds}, {u:,} updates]({p})')
    if (ROOT/'reports/capacity-density-factorial-openalex-r4000000.json').exists():
        lines+=['','## OpenAlex interpretation','',
            'At650,874 common-schedule updates, widening the3D network improves clean1M B15 by1.377pp [1.107,1.650], B250 by3.866pp [3.343,4.386], and B2000 by0.757pp [0.234,1.265]. B15 rises from4.757% to6.134%; broad gains do not imply that fine detail is solved. The width/dimension interaction is positive at B15 (+0.626pp [0.309,0.955]), unresolved at B250, and negative at B2000. This is a scale-dependent interaction, not an unrestricted amplification of3D by width.','',
            'At4M clean references on the separate1,024-query density role, the3D width gain remains positive: B15+0.521pp [0.163,0.892], B250+4.154pp [3.053,5.299], B2000+2.682pp [1.529,3.874]. It also helps the original1M targets under the larger competition. Absolute B15 is nevertheless2.669%, and72.656% of queries recover no source15 neighbor among their first15 map neighbors. This extends the measured operating profile; it does not establish reliable fine recovery at the full corpus.','',
            'The separate16,384-point geometry panel shows a broader tradeoff. The3D width change has unresolved RNX effects at all five measured scales; at4,096 neighbors, continuity falls0.489pp [0.258,0.721]. The similarity-aligned width-version displacement is0.467map RMS on the held-out alignment role. These are changes between fitted map versions, not drift caused by later arrivals. More recovered nearest neighbors does not establish improved geometry at every scale.','',
            'The wider model has12,597,763 parameters versus3,546,371. Its recorded fit took10,348s versus4,050s for the smaller3D model, about2.56 times as long on this shared workstation; these are observed costs, not isolated hardware benchmarks. Broad geometry and movement remain linked above. This paragraph concerns OpenAlex; the separate MONET comparison is required for a cross-space interpretation.','']
    if (ROOT/'reports/capacity-density-factorial-monet-r4000000.json').exists():
        lines+=['','## MONET interpretation','',
            'At 650,874 updates, widening the 3D network improves primary one-million-reference B15 by 1.852pp [1.499,2.214] and B250 by 3.050pp [2.539,3.563]. B2000 changes +0.407pp [−0.020,0.854], unresolved. The width/dimension interaction is unresolved at all three budgets at this final horizon, despite positive B15/B250 interaction at the earlier checkpoint. That limits a claim that width generally amplifies the benefit of 3D.','',
            'At four million clean references on the separate density role, width within 3D improves current-target B15 by 0.736pp [0.169,1.270], B250 by 4.961pp [3.828,6.198] and B2000 by 1.901pp [0.944,2.904]. The original one-million-target B15 effect remains unresolved (+0.345pp [−0.085,0.749]); its B250 and B2000 effects are positive. Absolute wide3D recovery is 6.309% / 45.059% / 80.033% at B15/B250/B2000, with 52.148% of queries recovering no source15 neighbor at B15. Relative gains still leave substantial fine-detail failure.','',
            'The broad panel exposes a cost in geometry: at 4,096 neighbors, widening 3D lowers RNX by 1.001pp [0.641,1.363], trustworthiness by 0.758pp [0.498,1.018] and continuity by 0.359pp [0.139,0.575]. Continuity also falls at 1,024 neighbors. Similarity-aligned displacement between the two width versions is 0.783 map RMS. These version changes are separate from arrival invariance. The wider fit took 10,352s versus 4,073s for the smaller 3D model, about 2.54 times as long.','',
            'Across both datasets, wider 3D improves tight and intermediate recovery at the measured populations while increasing fit cost and exposing broader structural losses. This supports a measured capacity/detail tradeoff, not uniform improvement of the map. Hierarchy, local geometry and arrival-rule studies remain independent ways to investigate the remaining limits. Full-population width claims require the separately linked completed profiles; a cost-limited full projection remains unresolved.','']
    lines+=['','Validity, mechanism, utility and promotion remain separate. The original useful-effect and harm margins are unchanged. A failed cost gate, unfinished fit or inconclusive interval remains unresolved. Promotion is not assessed; neither a negative interaction nor a failed usefulness margin rejects an entire technique family.','']
    (DOCS/'capacity-dimension.md').write_text('\n'.join(lines))
    return events
