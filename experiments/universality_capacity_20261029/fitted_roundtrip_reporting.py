"""Unbound H32 report with the training-only scope stated at every comparison."""
from .common import *
from .window_population_reporting import interval


def refresh():
    reg=ROOT/'registrations/hierarchy-fitted-roundtrip-v1.json'
    if not reg.exists():return []
    r=read(reg);events=[]
    repair=ROOT/'registrations/hierarchy-fitted-roundtrip-evaluation-v2.json'
    lines=['# Can insertion reconstruct fitted chart geometry?','',
        f'[Design](fitted-roundtrip-plan.md) · [Registration]({reg}) · [Unseen insertion comparison](local-affine.md) · [Synthesis](window-synthesis.md)','',
        'H32 compares direct native fitted query coordinates with self-excluded barycentric, attraction and affine reinsertion. Every condition uses the same 262,144 fitted reference coordinates and 16 window owners. Both datasets and native 2D/3D were registered together. No new fit or graph is introduced.','',
        '**Scope:** the 512 training probes influenced their native fits. Each query excludes its own stable ID, but other members of its family may remain among references. This is an equal-window insertion/geometry compatibility diagnostic, not heldout generalization or a causal fitted advantage. The roster has 32 distinct-family probes per window, plus two separate cost-only probes per window.','',
        'Complete source15 targets use all fitted support, retain every exact cutoff tie and keep out-of-window target mass in the denominator. Linked profiles preserve all six budgets, conditional family intervals, tails, zero recovery, coverage, inverse reachability, source excess and fitted-reference density. No training-point promotion gate is applied.','']
    if repair.exists():
        lines += [f'**Scoring repair:** the original CPU adapters compared unsigned role-ID hashes with the target builder’s signed 64-bit ID hashes and stopped before any quality profile. The separately registered [v2 adapter]({repair}) verifies exact integer values/order, converts IDs losslessly to the canonical type, and reuses the unchanged targets, roster and placements. Numerical formulas, gates and original score bounds are unchanged; failed attempts remain charged. [Source-difference review]({ROOT/"audits/fitted-roundtrip-evaluation-prospective-review-v2.json"}).','']
    if (DOCS/'figures/local-insertion-compatibility.svg').exists():
        lines += ['![Unseen insertion quality and separate fitted-point compatibility](figures/local-insertion-compatibility.svg)','']
    for ds,title in [('openalex','OpenAlex'),('monet','MONET')]:
        original=ROOT/'hierarchy'/ds/'fitted-roundtrip-v1'
        out=ROOT/'hierarchy'/ds/('fitted-roundtrip-evaluation-v2' if repair.exists() else 'fitted-roundtrip-v1');lines+=['## '+title,'']
        for dim in (2,3):
            lines += [f'### Native {dim}D','',
                '| Query placement | B15, % | B250, % | B2000, % | Zero B15, % | Coverage, % |',
                '|---|---:|---:|---:|---:|---:|']
            for method in ('fitted','bary','attraction','affine'):
                p=out/f'd{dim}_{method}.json'
                if not p.exists():lines.append('| '+method+' | Pending or unresolved | — | — | — | — |');continue
                g=read(p)['groups']['all'];m=g['recall_uncertainty']['mean']
                lines.append(f'| [{method}]({p}) | {100*m[0]:.3f} | {100*m[1]:.3f} | {100*m[2]:.3f} | {100*g["zero_recovery_fraction"][0]:.3f} | {100*g["coverage_uncertainty"]["mean"][0]:.3f} |')
            lines+=['']
        p=out/'contrasts.json'
        if p.exists():
            v=read(p);lines+=['| Matched training-query change | B15, pp [95% CI] | B250 | B2000 |','|---|---|---|---|']
            for c in v['comparisons']:
                lines.append('| '+c['name']+' | '+' | '.join(interval(c['groups']['all'],i) for i in range(3))+' |')
            lines += ['',f'[All paired and per-window intervals]({p}). Status: **{v["scientific_status"]}**. Unavailable comparisons remain unresolved. These intervals are conditional on the fixed equal-window probe set and fixed fits.','']
            finding='; '.join(c['name']+' B15 '+interval(c['groups']['all'],0)+' pp' for c in v['comparisons'] if c['name'].startswith('d3_') and c['name'].endswith('_minus_fitted'))
            events.append((str(p),f'### {title} — fitted geometry and self-excluded reinsertion\n\n**What did we test?** Direct native fitted query positions versus three self-excluded insertion rules, against identical fitted references in 2D/3D. **What changed?** Only query placement within each dimension. **What did we learn?** {finding or "No valid matched comparison; see bounded validity/cost attempts."} **How certain?** Frozen training probes, exact self exclusion/graph replay, complete source targets, all-owner dense rank oracles and conditional family intervals. **What remains unanswered?** Unseen-reference generalization, a causal fitted advantage and different local objectives. **Distinguishing observation:** Source reconstruction can improve while native coordinate reconstruction or fitted-map neighbor retention worsens; that supports a local geometry mismatch within this training-only scope. [Evidence]({p}).\n'))
        p=out/'mechanics.json'
        if p.exists():
            v=read(p);lines+=['| Dimension / insertion | Mean displacement / window RMS | Fitted-map top15 overlap, % | Median displacement / fitted15 radius |','|---|---:|---:|---:|']
            for m in v['methods']:
                g=m['groups']['all']['mean_intervals']['mean'];radius=m['displacement_per_fitted15_radius'];med='Unavailable' if radius is None else f'{radius["quantiles"][2]:.3f}'
                lines.append(f'| {m["dimension"]}D / {m["method"]} | {g[1]:.5f} | {100*g[2]:.3f} | {med} |')
            lines += ['',f'[Displacement intervals/tails, zero-radius scope, per-window summaries and affine reconstruction statistics]({p}). Neighbor overlap uses the same stable-ID choice at coordinate ties. It is a fitted-map fidelity diagnostic, separate from source-neighbor recovery.','']
        for name in ('projection-attempt.json','score-attempt.json'):
            p=(original if name=='projection-attempt.json' else out)/name
            if p.exists() and read(p).get('scientific_status')!='complete':
                v=read(p);lines += [f'Bounded attempt: **{v.get("scientific_status")}**, {v.get("reason","inspect individual cost gates")}. [Evidence]({p}).','']
    lines += ['Validity, mechanism, utility and promotion remain separate. Scientific seed/draw replication and confirmation are not part of this diagnostic.','']
    (DOCS/'fitted-roundtrip.md').write_text('\n'.join(lines));return events
