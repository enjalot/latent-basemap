"""Unbound H45 matched global/window comparison report."""
from .common import *
from .chart_resolution_depth_reporting import interval


def refresh():
    reg=ROOT/'registrations/hierarchy-global-window-bridge-v1.json'
    if not reg.exists():return []
    r=read(reg);events=[]
    lines=['# Global and local maps on the same unseen population','',
        '[Prospective design](global-window-bridge-plan.md) · [Full-population global results](capacity-full-corpus.md) · [Native local results](local-support.md) · [Synthesis](window-synthesis.md)','',
        '**Population scope update:** the later [matched4M/full comparison](global-window-full.md) finds that MONET’s broad window penalty becomes unresolved at69.72M, while OpenAlex retains a resolved broad loss. The visibility-only mechanism below remains specific to1M; it does not establish a universal system ranking.','',
        'H45 creates a paired comparison at one million unseen references using exactly the same1,024 exposed query families, source targets and evaluation arithmetic. The global map is the existing full-horizon width2048 3D function trained on4M examples. Local maps use the existing262k native support,16/64 windows and fixed overview. This compares systems with different training and serving costs.','',
        'The three new evaluations reuse identical global coordinates: all references, only the16-window candidates, and only the64-window candidates. Native profiles are reused after exact identity checks. Restricting global candidates isolates visibility. Replacing those coordinates with native charts then changes fitting, support, geometry and insertion together. Each per-query decomposition is checked.','',
        f'[Registration]({reg}). New work is CPU-only, bounded by **{r["forecasts"]["new_cpu_core_hours_bound"]:.3f} CPU-core hours and {r["forecasts"]["new_retained_gib_bound"]:.3f} GiB**, with no fitting or coordinate reconstruction. [Actual and inherited costs](resource-accounting.md).','']
    for ds,title in [('openalex','OpenAlex'),('monet','MONET')]:
        out=ROOT/'hierarchy'/ds/'global-window-bridge-v1';p=out/'contrasts.json';lines+=['## '+title,'']
        if not p.exists():lines+=['CPU evaluation or comparison pending.',''];continue
        v=read(p)
        lines+=['| Map / visible references | B15, % | B250, % | B2000, % | Coverage, % | Zero B15, % |','|---|---:|---:|---:|---:|---:|']
        for name in ('global_all','global_16','native_16','global_64','native_64'):
            if name not in v['profiles']:continue
            binding=v['profiles'][name];g=read(checked(binding))['groups']['all'];m=g['recall_uncertainty']['mean']
            lines.append(f'| [{name}]({binding["path"]}) | {100*m[0]:.3f} | {100*m[1]:.3f} | {100*m[2]:.3f} | {100*g["coverage_uncertainty"]["mean"][0]:.3f} | {100*g["zero_recovery_fraction"][0]:.3f} |')
        lines+=['','| Paired change | B15, pp [95% CI] | B250 | B2000 |','|---|---|---|---|']
        for c in v['comparisons']:lines.append('| '+c['name']+' | '+' | '.join(interval(c['groups']['all'],i) for i in range(3))+' |')
        lines+=['',f'[All paired cohorts, original utility guards and exact decomposition checks]({p}). Every linked profile retains the full six-budget/tail/zero/coverage/excluded/missed/inverse/source-excess/density/collision assessment. Fractions use the full declared reference population and are clipped by eligibility.','']
        findings='; '.join(c['name']+' B15 '+interval(c['groups']['all'],0)+'pp, B2000 '+interval(c['groups']['all'],2)+'pp' for c in v['comparisons'] if c['primary'])
        guards=['; '.join(k+': '+('passed' if ok else 'not passed') for k,ok in c['registered_utility'].items()) for c in v['comparisons'] if c['primary']]
        lines+=['Primary guard results: '+' / '.join(guards)+'.','']
        events.append((str(p),f'### {title} — matched global and window maps\n\n**What did we test?** Existing wide global3D and native16/64-window maps at identical1M references, source targets and exposed families. **What changed?** A pure candidate-visibility control separates exclusion from the remaining bundled local-map difference. **What did we learn?** {findings}. **How certain?** Exact identity checks, full64-region dense rank witnesses, paired conditional family intervals and per-query decomposition. **What remains unanswered?** Matched full populations, equal training/serving cost, fit robustness and cross-scale sharing. **Distinguishing observation:** A local method that improves tight detail without sacrificing retained broad recovery or boundary coverage would change the present tradeoff. [Evidence]({p}).\n'))
    figure=DOCS/'figures/global-window-bridge-v1.svg'
    if figure.exists():lines+=['![Matched visibility and local geometry effects](figures/global-window-bridge-v1.svg)','']
    lines+=['**Validity:** same query/family/reference/source-target identities, qualified exact ranks and eligibility controls. **Mechanism:** visibility is isolated; native geometry remains a system bundle. **Utility:** modest tight-detail gains can coexist with large broader-neighborhood losses. **Promotion:** not assessed.','',
        'This result uses retained canonical GPU-FP32 global coordinates at1M. It does not turn earlier unmatched full-population means into paired evidence. Existing global and native performance reports have different timing scopes; no causal speed ratio is inferred. Coordinates remain fixed, and no displacement between unrelated coordinate frames is compared.','',
        'Intervals condition on fixed fits and exposed development families. No seed/draw replication, confirmation, transfer or universality claim is made. A failed guard does not reject local layouts as a family.','']
    (DOCS/'global-window-bridge.md').write_text('\n'.join(lines));return events
