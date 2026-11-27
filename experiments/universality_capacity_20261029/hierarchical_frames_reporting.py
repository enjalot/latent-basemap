"""Unbound H29 scientific interpretation and full-profile navigation."""
from .common import *
import statistics


def interval(g, i):
    m=g['mean'][i]
    a,b=g['ci95_percentile'][i]
    return f'{m:+.4f} [{a:+.4f}, {b:+.4f}]'


def refresh():
    reg=ROOT/'registrations/hierarchy-parent-frames-v1.json'
    if not reg.exists():return []
    r=read(reg);f=r['forecasts'];events=[]
    lines=['# Fine-chart frames aligned with their 3D parents','',
        f'[Design](parent-frames-plan.md) · [Registration]({reg}) · [Existing chart quality](finer-support.md) · [Synthesis](window-synthesis.md)','',
        'H29 changes the display frames of existing fine3D charts. The baseline aligns them with the flat overview. Two new controls align them with their actual3D parent: proper rotation and translation at fixed scale, or the same transform with a positive uniform scale. Both preserve each chart’s shape; the rigid arm also preserves its absolute internal distances. Reflections are disallowed.','',
        'Raw local lookup coordinates, overview, ownership, insertion and candidate visibility remain exact. Retrieval continues to use those original raw coordinates, so its H24 quality profile is inherited. This study makes no claim about ranking a union of several charts in the transformed display frame. Only the original65k training correspondences fit the new frames.','',
        f"Full bounds: {f['new_cpu_core_hours_bound']:.3f} CPU-core hours, zero GPU-stage hours, {f['new_retained_gib_bound']:.3f} GiB. CPU frame-parameter workers honor the earlier fit cutoff.",'']
    if (DOCS/'figures/parent-frames.svg').exists():lines += ['![Parent alignment reduces local discrepancies while increasing distance from the overview](figures/parent-frames.svg)','']
    for ds,title in [('openalex','OpenAlex'),('monet','MONET')]:
        p=ROOT/'hierarchy'/ds/'parent-frames-v1/frames.json';lines+=['## '+title,'']
        if not p.exists():lines+=['Pending bounded measurement.',''];continue
        v=read(p)
        if v['scientific_status']!='complete':lines += [f"**Unresolved:** {v.get('reason','See linked receipt')}. [Evidence]({p}).",''];continue
        lines+=['All distances below are normalized by the same fixed overview RMS.','',
            '| Display frame | Parent/child | Overview/child | Fine sibling | Version movement |',
            '|---|---:|---:|---:|---:|']
        old=v['baseline_groups']['all']['mean_intervals']['mean']
        lines.append('| Existing overview frame | '+' | '.join(f'{x:.4f}' for x in old)+' |')
        for a in v['arms']:
            mean=a['groups']['all']['mean_intervals']['mean'];lines.append('| '+a['arm']+' | '+' | '.join(f'{x:.4f}' for x in mean)+' |')
        lines+=['','| Change from existing frame | Parent/child [95% CI] | Overview/child | Fine sibling | Version movement |','|---|---|---|---|---|']
        for a in v['arms']:
            g=a['paired_change_groups']['all']['mean_intervals'];lines.append('| '+a['arm']+' | '+' | '.join(interval(g,i) for i in range(4))+' |')
        lines+=['',f'[Full absolute and paired intervals, tails, original boundary cohorts, training/support diagnostics and transform records]({p}).','']
        for a in v['arms']:
            timings={n:statistics.median(x['seconds'] for x in a['frame_application_ordered_timings'] if x['batch']==n)*1e6 for n in (1,1024)}
            lines += [f"{a['arm']}: frame fitting {a['fitting_seconds']:.4f}s; transform parameters {a['transform_bytes']:,} bytes. Scale min/p10/median/p90/max: {', '.join(f'{x:.3f}' for x in a['scale_quantiles'])}. Frame application singleton/batch1024 ordered medians: {timings[1]:.2f}/{timings[1024]:.2f}μs. These omit source access and chart insertion.",'']
        effect='; '.join(a['arm']+' parent/child '+interval(a['paired_change_groups']['all']['mean_intervals'],0)+', overview/child '+interval(a['paired_change_groups']['all']['mean_intervals'],1)+', sibling '+interval(a['paired_change_groups']['all']['mean_intervals'],2) for a in v['arms'])
        events.append((str(p),f"### {title} — parent-aligned fine-chart frames\n\n**What did we test?** Display alignment of existing fine3D charts to existing coarse3D parents. **What changed?** Proper rigid or uniform-similarity frames, fitted on the sameold65k training correspondences. **What did we learn?** Paired changes in overview RMS: {effect}. **How certain?** Qualified transform algebra, unchangedraw lookup coordinates, request/reload invariance and conditional intervals on1024exposedfamilies. **What remains unanswered?** Continuous transitions, cross-parent boundaries, naturalnavigation and learnedparameter sharing. **Distinguishing observation:** Rigid versus similarity separates rotation/translation alignment from uniformscale; jointroot/sibling/parent profiles distinguish useful agreement from relocating disagreement. [Evidence]({p}).\n"))
    lines+=['Validity is checked separately from utility: frame algebra and unchanged raw retrieval do not establish a perceptually smooth interface. No new perceptual acceptance threshold or promotion was registered. All paired intervals condition on the fixed native charts and1,024 exposed families.','',
        'Sibling comparisons use the original32fine sibling pairs within coarse parents. They do not cover every adjacency or cross-parent seam. Version movement is a change between display configurations, not movement of old points as arrivals are inserted. These are sampled same-point comparisons, not continuous path bounds.','',
        'Posthoc alignment does not share learned parameters between scales. Training-correspondence error, other native-fitted support and unseen-query movement remain separate. Existing quality, density and coverage profiles stay available in [H24](finer-support.md); whole source-to-coordinate costs remain there as well.','']
    (DOCS/'parent-frames.md').write_text('\n'.join(lines));return events
