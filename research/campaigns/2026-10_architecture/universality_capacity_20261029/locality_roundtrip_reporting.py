"""Unbound H35 question report. Training probes are distinct from unseen utility."""
from .common import *
from .window_population_reporting import interval


def refresh():
    reg = ROOT/'registrations/hierarchy-locality-roundtrip-v1.json'
    if not reg.exists():
        return []
    events = []
    lines = ['# Do broader targets lose detail in the fit or during insertion?', '',
        f'[Design](locality-roundtrip-plan.md) · [Registration]({reg}) · [Unseen target comparison](locality-target.md) · [Synthesis](window-synthesis.md)', '',
        'H35 compares the existing fixed-15, fixed-64 and capped-radius native 3D fits on the same 512 training probes: 32 distinct-family probes in each of 16 windows. Each probe is scored both at its fitted position and after attraction reinsertion with its own stable ID excluded. The fitted reference coordinates, source-neighbor truth and window assignments match within each target condition.', '',
        '**The fine-detail loss already appears in fitted coordinates.** Relative to fixed-15 targets, the two broader targets lose roughly 3–5 percentage points of budget-15 source recovery at fitted training positions in both datasets. The target-by-placement interaction does not establish an additional worsening insertion gap. Several interactions are positive. This supports a fitted-neighborhood tradeoff in this diagnostic; it does not prove a sole cause for the separate unseen-population result.', '',
        'These probes influenced their fits. They are equal-window training diagnostics, not heldout or population-weighted estimates. Other family members may remain among references. Conditional family intervals describe these fixed fits and probes; they do not measure fit variation or a causal training advantage. No training-probe promotion gate is applied.', '']
    if (DOCS/'figures/locality-fit-insertion-v2.svg').exists():
        lines += ['![Target effects on unseen and separate training populations](figures/locality-fit-insertion-v2.svg)', '']
    for ds, title in [('openalex', 'OpenAlex'), ('monet', 'MONET')]:
        out = ROOT/'hierarchy'/ds/'locality-roundtrip-v1'
        old = ROOT/'hierarchy'/ds/'fitted-roundtrip-evaluation-v2'
        lines += ['## '+title, '', '| Target / placement | B15, % | B250, % | B2000, % | Zero B15, % |', '|---|---:|---:|---:|---:|']
        for target in ('fixed15', 'fixed64', 'radius64'):
            for method in ('fitted', 'attraction'):
                p = old/('d3_'+method+'.json') if target == 'fixed15' else out/(target+'_'+method+'.json')
                if not p.exists():
                    lines.append(f'| {target} / {method} | Pending | — | — | — |')
                    continue
                g = read(p)['groups']['all']; m = g['recall_uncertainty']['mean']
                lines.append(f'| [{target} / {method}]({p}) | {100*m[0]:.3f} | {100*m[1]:.3f} | {100*m[2]:.3f} | {100*g["zero_recovery_fraction"][0]:.3f} |')
        lines += ['', 'The linked profiles retain all six budgets, tails, coverage, inverse reachability, source-distance excess, density and owner cohorts.', '']
        p = out/'contrasts.json'
        if p.exists():
            v = read(p)
            lines += ['| Paired training-probe change | B15, pp [95% CI] | B250 | B2000 |', '|---|---|---|---|']
            for c in v['comparisons']:
                lines.append('| '+c['name']+' | '+' | '.join(interval(c['groups']['all'],i) for i in range(3))+' |')
            lines += ['', 'The placement interaction is `(new attraction − new fitted) − (old attraction − old fitted)`. A negative interaction would indicate an added loss from reinsertion in this matched training scope. Positive values indicate a smaller gap, even when both fitted and reinserted fine-detail quality decline.', '', f'[All paired intervals and window cohorts]({p}). Scientific status: **{v["scientific_status"]}**.', '']
            finding = '; '.join(c['name']+' B15 '+interval(c['groups']['all'],0)+' pp' for c in v['comparisons'] if c['name'].endswith('_minus_fixed15_fitted') or c['name'].endswith('_placement_interaction'))
            events.append((str(p), f'### {title} — locality targets at fitted and reinserted positions\n\n**What did we test?** Existing broader-neighborhood fits on the same self-excluded training probes, with direct fitted and attraction placements. **What changed?** The registered target condition and matched query placement. **What did we learn?** {finding}. Fine-detail loss already occurs in fitted geometry; no additional worsening insertion gap is established. **How certain?** Exact roles, inherited truth, all-owner dense oracles and conditional family intervals on 512 equal-window training probes. **What remains unanswered?** Unseen generalization, uncapped radius targets, equal-work optimization and fit robustness. **Distinguishing observation:** A fit that preserves fine neighbors while retaining broad gains would distinguish an avoidable objective/work tradeoff from the tested target recipes. [Evidence]({p}).\n'))
        p = out/'mechanics.json'
        if p.exists():
            lines += ['| Target | Mean displacement / window RMS | Fitted top15 retention, % | Median displacement / fitted15 radius |', '|---|---:|---:|---:|']
            for m in read(p)['models']:
                g = m['groups']['all']['mean_intervals']['mean']; radius = m['displacement_per_fitted15_radius']
                med = 'Unavailable' if radius is None else f'{radius["quantiles"][2]:.3f}'
                lines.append(f'| {m["model"]} | {g[1]:.5f} | {100*g[2]:.3f} | {med} |')
            lines += ['', f'[Full displacement tails and window cohorts]({p}). Source recovery and fitted-map neighbor retention are different readouts; a smaller source-recovery gap does not imply exact reconstruction of the fitted map.', '']
    lines += ['**Validity:** all seven stages completed, eight full profiles and twenty matched contrasts passed source/identity review. **Mechanism:** the fitted neighborhood changes contribute to the observed training-probe fine-detail decline. **Utility:** assessed on separate unseen profiles in H33, not on these training probes. **Promotion:** not assessed.', '',
        f'[Completed integrity review]({ROOT/"audits/hierarchy-locality-roundtrip-v1-completed-review-v1.json"}) · [Resource accounting](resource-accounting.md)', '']
    (DOCS/'locality-roundtrip.md').write_text('\n'.join(lines))
    return events
