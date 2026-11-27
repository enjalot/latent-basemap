"""Unbound explanation of the H41 loss-scale failure."""
from .common import *


def refresh():
    reg=ROOT/'registrations/hierarchy-chart-objective-scale-v1.json'
    if not reg.exists():return []
    lines=['# Why did the direct ordering recipe contract the maps?','',
        '[Prospective diagnostic](chart-objective-scale-plan.md) · [Original objective experiment](chart-neighbor-objective.md) · [Scientific synthesis](window-synthesis.md)','',
        'This is an explicitly post-exposure diagnosis of H41. It tests the loss scale and a uniform-scaling control without changing any trained model or original gate. A constant output has pair BCE equal to log2 regardless of the teacher probabilities. Its coordinate MSE is computed at the training-teacher centroid in each parent.','',
        'A positive uniform scale within a parent preserves Euclidean neighbor ordering. Consequently, contraction by itself cannot explain the observed source-quality loss. The matched-scaling control below distinguishes a change in overall size from additional coordinate distortion.','']
    events=[]
    for ds,title in [('openalex','OpenAlex'),('monet','MONET')]:
        p=ROOT/'hierarchy'/ds/'chart-objective-scale-v1/diagnostic.json';lines+=['## '+title,'']
        if not p.exists():lines+=['Pending or unresolved.',''];continue
        v=read(p)
        if v.get('scientific_status')!='complete':lines += [f'Unresolved: {v.get("reason","see attempt")}. [Record]({p}).',''];continue
        e=v['training_equal_parent_mean'];lines+=['| Full training bank, equal mean over parents | Coordinate MSE | Pair BCE | MSE +0.01×BCE |','|---|---:|---:|---:|']
        for name,m,b,o in [('H25','baseline_MSE','baseline_BCE','baseline_combined'),('H41','candidate_MSE','candidate_BCE','candidate_combined'),('Best constant per parent','best_constant_MSE','constant_BCE','constant_combined')]:
            lines.append(f'| {name} | {e[m]:.6f} | {e[b]:.6f} | {e[o]:.6f} |')
        lines += ['', f'The constant beats H25 under this diagnostic objective in **{e["constant_preferred_to_baseline_parents"]}/16 parents**. The aggregate coefficient where they tie is **{e["constant_baseline_crossover_coefficient"]:.8g}**, versus the tested0.01. The teacher-probability entropy lower bound is **{e["teacher_entropy_lower_bound"]:.6f}**; this is a mathematical lower bound, not proof the function class can attain it.','',
            f'H25 orders the selected positive before the negative in **{100*e["baseline_positive_closer_fraction"]:.3f}%** of pairs; H41 does so in **{100*e["candidate_positive_closer_fraction"]:.3f}%**. This modest ordering change accompanies the much larger BCE change. Parent results and ties remain in the linked evidence.','']
        ratios=[x['candidate_over_baseline_radius'] for x in v['reference_spread']]
        lines += [f'Across the16 parents, candidate reference RMS radius is **{min(ratios):.3f}–{max(ratios):.3f}× H25**. [Per-parent spread, collisions and all training readouts]({p}).','',
            '| Fixed query coordinate MSE | Mean |','|---|---:|']
        for label,m in zip(('H25','H41','H25 uniformly scaled to H41 reference RMS'),v['query_mean_intervals']['mean']):lines.append(f'| {label} | {m:.6f} |')
        d=v['candidate_minus_matched_uniform'];ci=d['ci95_percentile'][0]
        lines += ['',f'H41 minus the matched uniform-scaling control: **{d["mean"][0]:.6f} [{ci[0]:.6f}, {ci[1]:.6f}]** MSE, conditional95% family interval. The analytical uniform control keeps H25 neighbor ordering; it is not a new projected float32 map or a promoted placement method.','']
        events.append((str(p),f'### {title} — loss scale and contraction\n\n**What did we test?** Constant-output and matched-uniform-scaling diagnostics after H41 exposure. **What changed?** No fit or gate; we evaluated a new registered explanatory control. **What did we learn?** A constant beats H25 under the0.01objective in{e["constant_preferred_to_baseline_parents"]}/16parents; the equal-parent crossover coefficient is{e["constant_baseline_crossover_coefficient"]:.8g}. H41 queryMSE exceeds matcheduniform scaling by{d["mean"][0]:.6f}[{ci[0]:.6f},{ci[1]:.6f}]. **How certain?** Fullfixedtrainingbank algebra andconditionalqueryfamilyintervals. **What remains unanswered?** Whether a prospective training-only scale calibration can preserve usefulgeometry whileimprovingordering; theuniqueoptimizationpath andotherlossfamilies. **Distinguishing observation:** A separatelyregistered change ofloss scale withallotherrecipecomponents fixed wouldtest theincentive explanation; uniformshrinkalone cannotchangewithinparent ranks. [Evidence]({p}).\n'))
    lines += ['**Validity:** exact existing training/query roles and qualified constant/entropy/crossover/scale algebra. **Mechanism:** the loss strongly rewards avoiding large local-order logits; output contraction accompanies additional geometric distortion. This identifies an incentive, not a unique optimizer trajectory. **Utility:** the original H41 quality result remains negative under its unchanged gates. **Promotion:** not assessed.','',
        'The full-bank diagnostic uses float64 public coordinates and stored float32 teacher probabilities; it is not exactly the optimized float32 minibatch objective. The RMS-matched control is exploratory and matched to an exposed result. No fresh confirmation, fit replication, coefficient adjustment or new GPU work occurred in H42.','']
    (DOCS/'chart-objective-scale.md').write_text('\n'.join(lines));return events
