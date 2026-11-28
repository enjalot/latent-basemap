"""Unbound living account of the full-population width comparison."""
from .common import *


def interval(ci,i):
    lo,hi=ci['ci95_percentile'][i]
    return f"{100*ci['mean'][i]:+.3f} [{100*lo:+.3f}, {100*hi:+.3f}]"


def refresh():
    reg=ROOT/'registrations/capacity-full-corpus-v1.json'
    if not reg.exists():return []
    r=read(reg);f=r['forecasts'];events=[]
    lines=['# Does wider3D help at the largest unseen populations?', '',
        f'[Scientific plan](capacity-full-corpus-plan.md) · [Frozen registration]({reg}) · [Width/dimension at1M/4M](capacity-dimension.md) · [Resources](resource-accounting.md)', '',
        'The four fitted models stay unchanged. Two existing2D profiles and the existing smaller3D profile supply each full-population control. Only the width2048/native3D coordinates and scores are new. The clean population excludes the frozen union of proposed training and query families; the serving population may include fitted records. These populations answer different questions and are never pooled.', '',
        'Both use the same1,024 exposed density-development query families, canonical CPU-FP32 coordinates and inherited CPU-FP64 source truth. Current nearest neighbors and original1M targets remain separate. Conditional family intervals describe these fixed models and queries, with no fit/draw replication, fresh confirmation or simultaneous inference.', '',
        f"New-stage bounds:{f['new_cpu_core_hours_bound']:.3f} CPU-core hours,0 GPU-stage hours and1.39GiB. Complete enrolled CPU forecast at admission:{f['campaign_cpu_core_hours_full_enrolled_bound']:.3f}/232 hours before the8-hour closeout reserve. Post-capacity storage forecast:{f['post_capacity_peak_gib']:.3f}/6GiB. Both wide-fit archives must finish first. Projection and individual score gates use timing only; a resource-limited cell remains unresolved.", '']
    for ds,counts in r['reference_counts'].items():
        original=ROOT/'capacity-full-corpus'/ds
        successor=original/'stream-execution-v2'
        out=successor if (successor/'projection-cost.json').exists() else original
        lines+=['## '+{'openalex':'OpenAlex','monet':'MONET'}[ds],'']
        if out==successor:
            timing=original/'stream-timing-v1.json';v=read(timing)
            lines += [f"The original sparse-prefix forecast remains cost-limited and its seven unstarted stages remain retired. A separately registered early/middle/late stream diagnostic predicts{v['predicted_projection_seconds']:.1f}s,within the unchanged21,600s bound. A new execution now uses the same scientific models/roles/scoring with complete reservations. [Cost hypothesis and retained original history](full-monet-cost-diagnostic.md) · [Timing evidence]({timing}). The tables below show the successor’s gates and eventual outcomes.",'']
        lines += [f"Full eligible clean population:{counts['clean']:,}; full eligible serving population:{counts['serving']:,}. These are the actual frozen eligible counts, not the raw corpus size.", '',
            '| Cost decision | Forecast, seconds | Stage bound, seconds | State |', '|---|---|---|---|']
        for label in ('projection','clean','serving'):
            p=out/(label+'-cost.json')
            if p.exists():
                v=read(p);lines.append(f"| {label} | {v['predicted_seconds']:.1f} | {v['bound_seconds']:,} | [{v['status']}]({p}) |")
            else:lines.append(f'| {label} | — | — | Awaiting archive/calibration dependencies |')
        p=out/'verified.json'
        if p.exists():lines+=['',f'[Full source-stream identity, all-query/all4M overlap parity and finite-coordinate validation]({p}) passed. The old smaller3D coordinate cache remains retired; its retained manifest and scores supply the needed evidence.','']
        elif (out/'unstarted-cost-closure-v1.json').exists():
            closure=out/'unstarted-cost-closure-v1.json';c=read(closure)
            lines+=['',f"**Unresolved under the registered projection cost gate.** The full MONET projection forecast exceeded its six-hour bound. Seven unstarted dependent queue entries were retired with their specs and cost decisions preserved, releasing {c['released_cpu_core_hours_bound']:.3f} CPU-core hours of future reservations. No completed artifact was deleted and no physical storage was reclaimed. Admitted individual score gates do not supply the missing full coordinates. [Explicit cost closure]({closure}). A new execution would require a distinct registered cost hypothesis and complete forecast; this result does not reject width or 3D.",'']
            events.append((str(closure),f"### MONET — full-width comparison remains cost-limited\n\n**Test:** The registered full-population CPU projection forecast. **Changed:** No map, source truth or quality gate. **Learned:** The forecast was28,716s against21,600s; the full comparison was not numerically executed. **Certainty:** Cost-only admission evidence, not a scientific negative. **Unanswered:** Wider3D at69.7M clean/92.7M serving references. **Distinguishing observation:** A separately registered timing diagnostic that separates sparse-source reads from contiguous full-population inference, followed only by a feasible unchanged-arithmetic execution. [Preserved gate and unstarted-stage closure]({closure}).\n"))
        else:lines+=['','Full-corpus projection and its overlap/source-stream validation are pending.','']
        lines+=['| Population / model | B15 recovery, % | B250, % | B2000, % | Zero-B15, % | Evidence |', '|---|---|---|---|---|---|']
        completed=0
        for policy,n in counts.items():
            p=ROOT/'density-scores'/f'{ds}-A4000000-w2048-d3-s42-{policy}-r{n}.json'
            if p.exists():
                completed+=1
                v=read(p);s=v['readouts']['current'];means=s['recall_uncertainty']['mean']
                lines.append(f"| {policy} / wide3D | {100*means[0]:.3f} | {100*means[1]:.3f} | {100*means[2]:.3f} | {100*s['zero_recovery_fraction'][0]:.3f} | [Absolute intervals, six budgets, tails, coverage, density and source cohorts]({p}) |")
        if not completed:lines.append('| Unresolved / pending | — | — | — | — | No new full-population quality outcome; see cost state above |')
        lines+=['','| Population / target / contrast | B15 change, pp [95% CI] | B250 | B2000 | Zero-B15 change | Evidence |', '|---|---|---|---|---|---|']
        completed=0
        for policy,n in counts.items():
            p=out/(policy+'-factorial.json')
            if not p.exists():continue
            completed+=1
            v=read(p)
            for target,rows in v['readouts'].items():
                for c in rows:
                    ci=c['paired'];lines.append(f"| {policy} / {target} / {c['name']} | {interval(ci,0)} | {interval(ci,1)} | {interval(ci,2)} | {interval(ci,6)} | [Paired factorial]({p}) |")
            c=next(v['paired'] for v in v['readouts']['current'] if v['name']=='width_3d')
            events.append((str(p),f"### {ds} — width/dimension at the full {policy} population\n\n**What did we test?** The same four frozen maps at{n:,} references. **What changed?** Only the candidate population for this follow-up; no new fit. **What did we learn?** Widening3D changes B15 {interval(c,0)}pp, B250 {interval(c,1)}pp and B2000 {interval(c,2)}pp. **How certain?** Conditional paired family intervals for1,024 exposed density-development queries, not fit or draw variability. **What remains unanswered?** Reliable fine detail, the complete cost/quality tradeoff and other populations. **Distinguishing observation:** The absolute zero/tail profile, dimension/width interaction and fixed-target competition separate a relative gain from useful full-population resolution. [Full evidence]({p}).\n"))
        if not completed:lines.append('| Unresolved / pending | — | — | — | — | No new full-population contrast; see cost state above |')
        lines+=['']
        p=out/'clean-density-response.json'
        if p.exists():
            v=read(p);lines+=['','| Clean density change / wide3D target | B15 change, pp [95% CI] | B250 | B2000 |', '|---|---|---|---|']
            for c in v['comparisons']:
                if c['model']=='w2048_d3':lines.append(f"| {c['from_references']:,}→{c['to_references']:,} / {c['target']} | {interval(c['paired'],0)} | {interval(c['paired'],1)} | {interval(c['paired'],2)} |")
            lines+=['',f'[All four model trajectories and fixed-target monotonicity checks]({p}). Original targets can only lose recovery at fixed candidate budgets as competitors are added; current targets and corpus-fraction budgets change their estimand.','']
    lines+=['Validity, mechanism, utility and promotion remain separate. Full eligible density is measured only when its projection, identity checks and score complete. Timing gates and all original scientific margins stay fixed. An unfinished or cost-limited comparison is unresolved, and budget exhaustion does not reject model width or native3D.','']
    (DOCS/'capacity-full-corpus.md').write_text('\n'.join(lines))
    return events
