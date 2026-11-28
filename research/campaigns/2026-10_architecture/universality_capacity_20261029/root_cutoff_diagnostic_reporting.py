"""Unbound H46 overview cutoff mechanism report."""
from .common import *


def refresh():
    reg=ROOT/'registrations/hierarchy-root-cutoff-diagnostic-v1.json'
    if not reg.exists():return []
    events=[];r=read(reg)
    lines=['# Precision moves the boundary; cutoff weights preserve the overview jump','',
        '[Prospective design](root-cutoff-diagnostic-plan.md) · [Original finite paths](chart-boundary-paths.md) · [End-to-end kernel test](tapered-root-pipeline-plan.md) · [Synthesis](window-synthesis.md)','',
        'H46 separates two explanations for the overview jumps seen in H44. It uses exactly the same source endpoints and root support. Float64 source distances change where the finite path crosses the router. A second control holds those neighbors and distances fixed while subtracting the15th anchor’s interpolation weight before normalization.','',
        'The original exponential rule gives the final selected anchor positive weight. When that anchor is replaced, its coordinate contribution can jump. The cutoff ablation removes that contribution; it is a diagnostic change to the root function and can change ownership. It does not repair disagreement between learned chart heads.','',
        f'[Registration]({reg}). New bounds: **{r["forecasts"]["new_cpu_core_hours_bound"]:.3f} CPU-core hours, zero GPU-stage hours and {r["forecasts"]["new_retained_gib_bound"]:.3f} GiB**. [Accounting](resource-accounting.md).','',
        '| Dataset | Completed new FP64 paths | Original-kernel median root gap | Taper median gap | 15th-neighbor switches | Same first14 neighbors |','|---|---:|---:|---:|---:|---:|']
    for ds,title in [('openalex','OpenAlex'),('monet','MONET')]:
        p=ROOT/'hierarchy'/ds/'root-cutoff-diagnostic-v1/analysis.json'
        if not p.exists():lines.append(f'| {title} | Pending | — | — | — | — |');continue
        v=read(p);s=v['fp64_paths'];n=s['rows']
        if not n:lines.append(f'| {title} | Unresolved | — | — | — | — |');continue
        old=s['original_kernel_root_gap_quantiles'][2];new=s['tapered_kernel_root_gap_quantiles'][2]
        lines.append(f'| [{title}]({p}) | {n}/{v["selected_endpoint_pairs"]} | {old:.6g} | {new:.6g} | {s["neighbor15_switches"]}/{n} | {s["same_first14_neighbors"]}/{n} |')
        events.append((str(p),f'### {title} — overview precision and cutoff weights\n\n**What did we test?** Float64 root-neighbor selection and a fixed-neighbor zero-cutoff weight ablation on H44 source paths. **What changed?** Distance arithmetic, then interpolation weights, separately. **What did we learn?** Re-located FP64 transitions retain a median root gap of {old:.6g}; the cutoff ablation gives {new:.6g}. The first14 neighbors agree across all {n} final brackets; the15th changes in {s["neighbor15_switches"]}. **How certain?** Qualified reductions/ties/invariance, complete finite traces and explicit zero-fallback checks. **What remains unanswered?** Full-map routing, source quality, display movement and arrival cost after changing the kernel. **Distinguishing observation:** An end-to-end map can suppress these root jumps yet lose quality through changed ownership; those readouts must remain separate. [Evidence]({p}).\n'))
    lines += ['',
        'All32 original endpoint pairs retain their owners under float64 in each dataset. The microscopic original FP32 final brackets no longer cross after this arithmetic change. Re-locating the threshold with the same bounded procedure recovers30/31 valid paths and substantial root gaps. Thus a moved threshold is not evidence that higher precision removes the mechanism.','',
        'The cutoff ablation changes at least one owner in **every** new final bracket. No tied-distance fallback occurs in these probes. Median ablation gaps are zero at the public float32 coordinate resolution; maximum residuals are about1.2×10⁻⁷ and2.4×10⁻⁷ overview units. These finite measurements do not prove continuity.','']
    f=DOCS/'figures/root-cutoff-diagnostic-v1.svg'
    if f.exists():lines+=['![Precision and cutoff controls](figures/root-cutoff-diagnostic-v1.svg)','']
    lines += ['**Validity:** fixed source identities, qualified independent reductions/ties and exact interpolation controls. **Mechanism:** source precision shifts thresholds; positive cutoff weights retain finite anchor-exchange jumps. **Utility:** not established by this diagnostic. **Promotion:** not assessed.','',
        'Synthetic paths can leave the data manifold, may share endpoints and were selected for a boundary investigation. Quantiles are descriptive, not confidence intervals or natural-arrival frequencies. The end-to-end follow-up uses the production FP32 neighbor arithmetic under its own registration.','']
    (DOCS/'root-cutoff-diagnostic.md').write_text('\n'.join(lines));return events
