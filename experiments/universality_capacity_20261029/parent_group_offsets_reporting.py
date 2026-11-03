"""Unbound question report for whole-parent display translations."""
from .common import *
from .cross_parent_seams_reporting import interval


def refresh():
    reg=ROOT/'registrations/hierarchy-parent-group-offsets-v1.json'
    if not reg.exists():
        return []
    r=read(reg);f=r['forecasts'];events=[]
    lines=['# Can parent-group translations remove the remaining seams?', '',
        f'[Design](parent-group-offsets-plan.md) · [Frozen registration]({reg}) · [Corrected boundary evidence](cross-parent-seams.md) · [Synthesis](window-synthesis.md)', '',
        'H34 moves each native 3D parent and all four of its children by the same fixed translation. One training-only control minimizes disagreement between parents; the other minimizes disagreement between children across parent boundaries. Both use an exact zero-mean solution, with no tunable penalty. The baseline is H29’s frozen rigid frame.', '',
        'These translations preserve every within-parent and child-to-parent vector. They can change cross-parent agreement and placement relative to the fixed overview. Raw chart coordinates, routing and owner-window lookup remain the same; this is a display-frame intervention, not learned sharing across scales.', '',
        f"Full bounds: {f['new_gpu_stage_hours_bound']:.3f} GPU-stage hours, {f['new_cpu_core_hours_bound']:.3f} CPU-core hours and {f['new_retained_gib_bound']:.3f} GiB. [Actual charges](resource-accounting.md).", '']
    if (DOCS/'figures/parent-group-offsets-v2.svg').exists():
        lines += ['![Cross-parent seams and overview agreement](figures/parent-group-offsets-v2.svg)', '']
    for ds,title in [('openalex','OpenAlex'),('monet','MONET')]:
        out=ROOT/'hierarchy'/ds/'parent-group-offsets-v1';lines+=['## '+title,'']
        p=out/'fit.json'
        if p.exists():
            v=read(p);rms2=v['root_rms']**2
            lines+=['| Fitting target | Training MSE before | After | Within-edge variance | Cycle residual |', '|---|---:|---:|---:|---:|']
            for arm,d in v['arms'].items():
                lines.append('| '+arm+' | '+' | '.join(f'{d[k]/rms2:.4f}' for k in ('baseline_mse','fitted_mse','within_edge_variance_lower_bound','graph_cycle_residual'))+' |')
            lines+=['',f'[Training fit and complete offsets]({p}). Squared units are overview RMS². The residual decomposes into variation within a face and inconsistency around graph cycles. This bounds only constant group translations, with equal face weights; it is not a limit on rotations or jointly learned geometry.','']
        p=out/'seams.json'
        if not p.exists():
            lines+=['Pending bounded evaluation.',''];continue
        v=read(p)
        if 'adjacency_classes' not in v:
            lines += [f"Unresolved: {v.get('reason')}. [Receipt]({p}).",''];continue
        finding=[]
        for c in v['adjacency_classes']:
            lines+=['### '+c['kind'].replace('_',' '),'',f"Eligible queries: {c['eligible_queries']}/{c['total_queries']}. All distances use the unchanged overview RMS.",'']
            if c['scientific_status']!='complete':
                lines+=[c['reason'],''];continue
            lines+=['| Fit target | Fine seam | Parent seam | Owner/overview | Owner movement | Change in fine seam [95% CI] |','|---|---:|---:|---:|---:|---|']
            for a in c['arms']:
                g=a['groups']['all']['mean_intervals'];d=a['paired_change_groups']['all']['mean_intervals'];m=g['mean']
                lines.append('| '+a['arm']+' | '+' | '.join(f'{m[i]:.4f}' for i in (0,1,4,8))+' | '+interval(d)+' |')
                if c['kind']=='cross_parent' and a['arm']!='baseline':
                    finding.append(a['arm']+' target: fine seam change '+interval(d)+', owner/overview '+f'{m[4]:.4f}')
            lines+=['', 'Within-parent differences at about 10⁻¹⁹ are floating-point roundoff. The preserved geometry is checked directly; it is not an estimated improvement.', ''] if c['kind']=='within_parent' else ['']
        lines += [f'[Full paired/absolute intervals, tails, face-distance cohorts, parent groups and preservation checks]({p}). Query coordinates and corrected family identities replay the H30 baseline exactly.','']
        events.append((str(p),f'### {title} — whole-parent group translations\n\n**What did we test?** Whether training-only offsets shared by each parent and its children remove cross-parent seams. **What changed?** Sixteen display translations, fitted separately to parent or child boundary differences. **What did we learn?** {"; ".join(finding)} overview RMS. **How certain?** Exact quadratic solver, unchanged raw geometry, direct within-group preservation and conditional intervals on the original exposed families. **What remains unanswered?** Whether useful global overview placement and small seams can be achieved together without large version movement. **Distinguishing observation:** A jointly constrained hierarchy must retain the seam improvement while reducing overview displacement under a separately registered control. [Evidence]({p}).\n'))
    lines += ['Training correspondence roles are disjoint from the exposed evaluation families. Equal face weights in fitting differ from query weights in evaluation. Conditional family intervals do not measure fit variation. No continuous-seam, natural-navigation, mixed-chart retrieval or promotion claim is made. The full [H24 quality, coverage, density and insertion costs](finer-support.md) remain applicable to the unchanged raw lookup.', '']
    (DOCS/'parent-group-offsets.md').write_text('\n'.join(lines))
    return events
