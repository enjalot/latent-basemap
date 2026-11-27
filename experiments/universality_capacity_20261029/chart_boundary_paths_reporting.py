"""Unbound narrative for finite internal boundary crossings."""
from .common import *


def refresh():
    reg=ROOT/'registrations/hierarchy-chart-boundary-paths-v1.json'
    if not reg.exists(): return []
    r=read(reg); events=[]
    lines=['# What happens when a new point crosses an internal chart boundary?', '',
        '[Prospective design](chart-boundary-paths-plan.md) · [Internal function locality](chart-piecewise.md) · [Movement synthesis](window-synthesis.md)', '',
        'H44 follows finite source-vector paths through the actual frozen router. It compares the native teacher, H25 baseline, deeper H37 and internally piecewise H39 maps. All remain inside the same visible parent chart, with the same native coordinate frame. No model is fitted.', '',
        'For each of32 sibling-leaf pairs, the closest pair in source distance is selected from the existing1,024 exposed development queries. A33-node grid identifies a crossing, followed by at most24 bisections. Empty groups, detours and finite-precision stops are retained. The original endpoints exactly reproduce all four existing maps before any synthetic path outcome is interpreted.', '',
        f'[Registration]({reg}). Full bounds: {r["forecasts"]["new_gpu_stage_hours_bound"]:.4f} GPU-stage hours, {r["forecasts"]["new_cpu_core_hours_bound"]:.4f} CPU-core hours and {r["forecasts"]["new_retained_gib_bound"]:.3f} GiB. [Charges](resource-accounting.md).', '']
    for ds,title in [('openalex','OpenAlex'),('monet','MONET')]:
        out=ROOT/'hierarchy'/ds/'chart-boundary-paths-v1'; p=out/'analysis.json'; lines+=['## '+title,'']
        if not p.exists():
            lines+=['Bounded path evaluation or analysis is pending.','']; continue
        v=read(p)
        if v['scientific_status']!='complete':
            lines += [f'**Unresolved:** {v.get("reason","See trace")}. [Record]({p}).','']; continue
        s=v['summary']; n=s['completed_paths']; selected=s['selected_paths']
        lines += [f'**{n}/{selected} selected paths** reached the registered bisection bound or float32 resolution. There are32 possible sibling pairs. [Endpoint selection]({out/"prepare.json"}) records empty groups; [all traces]({p}) retain detours and unsuccessful paths.','']
        if n:
            distance=s['input_distance_quantiles'][2]; contraction=s['input_contraction_quantiles'][2]
            lines += [f'The median final input gap is **{distance:.3g}**, or **{contraction:.3g}** times the initial grid-bracket gap. These are descriptive medians across selected paths.','',
                '| Frozen function | Final parent-normalized RMS gap, median [10th,90th percentile] |','|---|---:|']
            for name in ('teacher','baseline','depth','piecewise'):
                q=s['final_gap_quantiles'][name];lines.append(f'| {name} | {q[2]:.6g} [{q[1]:.6g}, {q[3]:.6g}] |')
            q=s['forced_piecewise_gap_quantiles'];lines += ['',
                f'Forcing both piecewise heads on the **identical midpoint** gives a median normalized disagreement of **{q[2]:.6g}** [{q[1]:.6g},{q[3]:.6g} at the10th/90th percentiles]. This removes input movement from that comparison. Root-neighbor membership is unchanged across {s["unchanged_root_neighbor_paths"]}/{n} final brackets; local teacher-neighbor membership is unchanged across {s["unchanged_local_neighbor_paths"]}/{n}. Neighbor order, coordinates and each path remain in the trace.','']
            learned='; '.join(name+' '+f'{s["final_gap_quantiles"][name][2]:.6g}' for name in ('baseline','depth','piecewise'))
            events.append((str(p),f'### {title} — finite crossings of internal chart boundaries\n\n**What did we test?** Fixed source paths through the actual internal router, with four existing maps. **What changed?** Inputs approach a selected boundary; weights and visible parent stay fixed. **What did we learn?** {n}/{selected} selected paths completed; median final input gap {distance:.3g}. Median normalized output gaps: {learned}. Identical-midpoint piecewise disagreement is {q[2]:.6g}. **How certain?** Exact endpoint and request parity, full finite traces and descriptive selected-path quantiles. **What remains unanswered?** Natural arrival frequency, semantic path meaning, cross-parent behavior and a mathematical zero-distance limit. **Distinguishing observation:** Persistent same-input head disagreement with vanishing single-function changes identifies internal function mismatch; changing native neighbors identifies a separate insertion mechanism. [Evidence]({p}).\n'))
        lines += [f'[Source vectors, grids, bracket coordinates and neighbors]({out/"paths.json"}).','']
    lines += ['The overview can also jump when its selected anchor set changes. This is separate from the identical-input learned-head mismatch. [Precision and cutoff diagnostic](root-cutoff-diagnostic-plan.md) tests that mechanism under a new identity.','']
    figure=DOCS/'figures/chart-boundary-paths-v1.svg'
    if figure.exists():lines+=['![Finite path output gaps](figures/chart-boundary-paths-v1.svg)','']
    lines += ['**Validity:** exact original coordinates and bounded routing checks. **Mechanism:** finite seam behavior, with same-input head comparisons and native anchor identities. **Utility:** diagnostic only; existing source-quality, coverage, density, movement and cost profiles remain authoritative. **Promotion:** not assessed.','',
        'These interpolated vectors can leave the data manifold. Paths may share endpoints or families, and selection favors available crossings. Quantile bands are not confidence intervals or population estimates. Finite float32 probes neither prove mathematical discontinuity nor establish continuity.','']
    (DOCS/'chart-boundary-paths.md').write_text('\n'.join(lines));return events
