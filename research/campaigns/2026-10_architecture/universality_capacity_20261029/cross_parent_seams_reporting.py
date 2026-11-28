"""Unbound H30 question report."""
from .common import *


def interval(g,i=0):
    lo,hi=g['ci95_percentile'][i]
    return f"{g['mean'][i]:+.4f} [{lo:+.4f}, {hi:+.4f}]"


def refresh():
    reg=ROOT/'registrations/hierarchy-cross-parent-seams-v1.json'
    if not reg.exists():return []
    r=read(reg);f=r['forecasts'];events=[]
    lines=['# Parent alignment and cross-parent seams','',
        f'[Design](cross-parent-seams-plan.md) · [Registration]({reg}) · [Parent frames](parent-frames.md) · [Synthesis](window-synthesis.md)','',
        'H30 tests whether H29’s within-parent improvement extends across parent boundaries. The same exposed query is evaluated in its owner and one neighboring fine chart. The alternate chart is selected by the nearest shared face in the fixed2D overview, separately within and across parents; corner-only contacts are excluded. No new fit, transform or reference population is introduced.','',
        'The three display versions are the original overview frame and H29’s frozen rigid/similarity frames. Raw owner fine and parent coordinates reproduce their retained snapshots exactly. Owner lookup, quality, coverage and density stay unchanged. Off-owner discrepancies are counterfactual same-point measurements, not observed navigation jumps or continuity bounds.','',
        f"Full bounds: {f['new_gpu_stage_hours_bound']:.3f} GPU-stage hours, {f['new_cpu_core_hours_bound']:.3f} CPU-core hours and {f['new_retained_gib_bound']:.3f} GiB. CPU analysis proceeds independently after each placement worker.",'']
    repair=ROOT/'registrations/hierarchy-cross-parent-seams-family-v2.json'
    if repair.exists():
        lines += ['**Family-label correction:** the original coordinate archive retained all 5,120 family labels beside the 1,024 selected query coordinates. The first analysis used the prefix labels. Both label sets have 1,024 distinct families, so point measurements, means, tails and unit counts are unchanged. The separate CPU analysis selects the correct labels and recomputes the same bootstrap intervals; original intervals are superseded. No coordinates or fits are repeated. [Repair registration]('+str(repair)+').','']
    figure='cross-parent-seams-family-v2.svg' if repair.exists() else 'cross-parent-seams.svg'
    if (DOCS/'figures'/figure).exists():lines += [f'![Frame alignment reduces within-parent discrepancies and increases cross-parent discrepancies](figures/{figure})','']
    for ds,title in [('openalex','OpenAlex'),('monet','MONET')]:
        folder='cross-parent-seams-family-v2' if repair.exists() else 'cross-parent-seams-v1'
        p=ROOT/'hierarchy'/ds/folder/'seams.json';lines+=['## '+title,'']
        if not p.exists():lines+=['Pending bounded analysis.',''];continue
        v=read(p)
        if 'adjacency_classes' not in v:lines += [f"Unresolved: {v.get('reason','See receipt')}. [Evidence]({p}).",''];continue
        findings=[]
        for c in v['adjacency_classes']:
            lines += [f"### {c['kind'].replace('_',' ')}",'',f"Eligible: {c['eligible_queries']}/{c['total_queries']} exposed families. Distances use the same fixed overview RMS.",'']
            if c['scientific_status']!='complete':lines+=[c['reason'],''];continue
            lines += ['| Frame | Fine-chart discrepancy | Parent discrepancy | Owner child/parent | Alternate child/parent | Change in fine discrepancy [95% CI] |','|---|---:|---:|---:|---:|---|']
            for a in c['arms']:
                m=a['groups']['all']['mean_intervals']['mean'];g=a['paired_change_groups']['all']['mean_intervals']
                lines.append('| '+a['arm']+' | '+' | '.join(f'{x:.4f}' for x in m[:4])+' | '+interval(g)+' |')
            rigid=next(a for a in c['arms'] if a['arm']=='rigid')
            findings.append(c['kind']+' rigid change '+interval(rigid['paired_change_groups']['all']['mean_intervals']))
            lines += ['',f"Near/far face-distance quartile cutoffs: {c['near_far_quartile_cutoffs_rms'][0]:.4f}/{c['near_far_quartile_cutoffs_rms'][1]:.4f} overview RMS. Full records include both proximity cohorts, original boundary cohorts, tails, per-parent groups, eligible fractions and exact chart-pair counts.",'']
        lines += [f'[Full absolute/paired uncertainty, residuals, movement and source artifacts]({p}). The parent jump is invariant across display arms. The fine-jump vector decomposes into the parent-jump vector plus child/parent residual difference; their norms cannot be added as causal contributions.','']
        events.append((str(p),f"### {title} — cross-parent seam scope\n\n**What did we test?** The existing parent-aligned frames across actual shared-face fine-chart adjacencies. **What changed?** Only the named display frame, on the same eligible queries; nearest-face neighbor selection uses fixed overview geometry. **What did we learn?** {'; '.join(findings)} overview RMS. **How certain?** Exact owner/parent replay, qualified adjacency/insertion and conditional paired family intervals. **What remains unanswered?** Natural traversals, continuous boundaries, all adjacent pairs and learned scale sharing. **Distinguishing observation:** Parent disagreement versus child/parent residuals shows whether improved local alignment propagates differences between the parent maps. [Evidence]({p}).\n"))
    lines += ['Validity, mechanism, utility and promotion remain separate. No perceptual threshold or promotion was registered. The unchanged [H24 quality and insertion costs](finer-support.md) remain applicable to raw owner lookup. These results concern one nearest adjacent chart per class/query, not all boundary interactions.','']
    (DOCS/'cross-parent-seams.md').write_text('\n'.join(lines));return events
