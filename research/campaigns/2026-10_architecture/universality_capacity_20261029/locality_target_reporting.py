"""Unbound reporting for the registered native-chart locality pilot."""
from .common import *
from .window_population_reporting import interval


def refresh():
    reg = ROOT/'registrations/hierarchy-locality-target-v1.json'
    if not reg.exists():
        return []
    r = read(reg)
    f = r['forecasts']
    events = []
    lines = ['# Does the native training neighborhood limit useful detail?', '',
        f'[Design](locality-target-plan.md) · [Frozen registration]({reg}) · [Support controls](local-support.md) · [Synthesis](window-synthesis.md)', '',
        'H33 holds the 262,144 support points, 16 windows, native 3D optimizer, initialization, overview, arrival rule and evaluation roles fixed. It compares the inherited 15-neighbor target with a 64-neighbor target and a bounded radius target. The radius is each training point’s 15th-neighbor distance in the old 65,536-point support; its new degree is bounded between 15 and 64.', '',
        'All source neighborhoods, radii and degrees are constructed and hashed before fitting. The radius target uses the standard fuzzy membership calculation within each degree group. This changes both the neighborhood target and optimization work; it is not an equal-work or pure-capacity comparison. It is a native-chart pilot for the original locality question, not completion of the planned neural variable-radius controls.', '',
        f"Full new bounds: {f['new_gpu_stage_hours_bound']:.3f} GPU-stage hours, {f['new_cpu_core_hours_bound']:.3f} CPU-core hours and {f['new_retained_gib_bound']:.3f} GiB. [Measured accounting](resource-accounting.md).", '',
        'Only the new native charts, query/frame arrays and detailed profiles are retained. Complete graphs and reference coordinates are constructed in RAM, with identities and numerical witnesses recorded. The entire GPU lease includes dependent fitting and scoring time. No new whole-request latency claim is made.', '']
    qual = ROOT/'reports/hierarchy-locality-target-qualification-v1.json'
    if qual.exists():
        lines += [f'**Implementation qualification: {read(qual)["status"]}.** Uniform-degree controls must reproduce the pinned standard graph, initial coordinates and native optimizer output exactly. The variable-degree graph has an independent weight oracle. [Qualification]({qual}).', '']
    if (DOCS/'figures/locality-fit-insertion-v2.svg').exists():
        lines += ['![Separate unseen and fitted training target effects](figures/locality-fit-insertion-v2.svg)', '']
    for ds, title in [('openalex', 'OpenAlex'), ('monet', 'MONET')]:
        out = ROOT/'hierarchy'/ds/'locality-target-v1'
        lines += ['## '+title, '']
        target = out/'targets.json'
        if target.exists():
            ts = read(target)['windows']
            n = sum(x['rows'] for x in ts)
            mean = sum(sum(i*c for i, c in enumerate(x['degree_histogram'])) for x in ts)/n
            cap = sum(x['cap_rows'] for x in ts)/n
            floor = sum(x['floor_rows'] for x in ts)/n
            lines += [f'**Radius intervention:** mean directed degree {mean:.2f}; {100*cap:.2f}% of points reach the 64-neighbor cap and {100*floor:.2f}% reach the 15-neighbor floor. A capped target need not preserve the entire old source radius. [All 16 degree distributions, source-radius ratios and exact graph witnesses]({target}).', '']
        fit = out/'fit.json'
        if fit.exists():
            v = read(fit)
            lines += [f'Native fits completed in {v["fit_seconds"]:.2f} seconds, following {v["graph_seconds"]:.2f} seconds of measured neighborhood construction. These are components of the charged stage, not its total cost. All original native initializations match exactly. [Graphs, fuzzy weights, connectivity and fit identities]({fit}).', '']
        for pop, label in [('1000000', 'One million'), ('4000000', 'Four million'), ('4000000-fixed1000000', 'Four million, fixed old one-million targets')]:
            lines += ['### '+label, '', '| Training target | B15, % | B250, % | B2000, % | Zero B15, % | Coverage, % |', '|---|---|---|---|---|---|']
            paths = [('Fixed 15', checked(r['inputs'][ds]['baseline_profiles'][pop])), ('Fixed 64', out/(pop+'-fixed64.json')), ('Bounded radius', out/(pop+'-radius64.json'))]
            for name, p in paths:
                if not p.exists():
                    lines.append(f'| {name} | Pending or unresolved | — | — | — | — |')
                    continue
                g = read(p)['groups']['all']
                m = g['recall_uncertainty']['mean']
                lines.append(f'| [{name}]({p}) | {100*m[0]:.3f} | {100*m[1]:.3f} | {100*m[2]:.3f} | {100*g["zero_recovery_fraction"][0]:.3f} | {100*g["coverage_uncertainty"]["mean"][0]:.3f} |')
            lines += ['', 'Linked profiles retain all six budgets, conditional uncertainty, tails, zero recovery, inverse budgets, source excess, density/collisions and original cohorts.', '']
        p = out/'contrasts.json'
        if p.exists():
            v = read(p)
            lines += ['| Population / change | B15, pp [95% CI] | B250 | B2000 | Registered guards |', '|---|---|---|---|---|']
            for c in v['comparisons']:
                g = c['groups']['all']
                gate = ', '.join(k+': '+('passed' if x else 'not passed') for k, x in c['registered_utility'].items())
                lines.append('| '+c['population']+' / '+c['name']+' | '+' | '.join(interval(g, i) for i in range(3))+' | '+gate+' |')
            lines += ['', f'[All paired contrasts, fixed-target competition and target replacement]({p}). Scientific status **{v["scientific_status"]}**. Intervals condition on these fixed maps and 1,024 exposed families; they do not include fit variation or simultaneous inference.', '']
            finding = '; '.join(c['name']+' B15 '+interval(c['groups']['all'], 0)+' pp, B2000 '+interval(c['groups']['all'], 2)+' pp' for c in v['comparisons'] if c['population']=='4000000')
            events.append((str(p), f'### {title} — native locality targets\n\n**What did we test?** Fixed 15, fixed 64 and a training-calibrated bounded radius on identical native 3D support and windows. **What changed?** The fuzzy training neighborhoods and resulting optimization work. **What did we learn?** {finding or "No valid four-million contrast; the bounded attempt remains unresolved."} **How certain?** Qualified graph arithmetic, fixed roles, exact initialization and prefix checks, and conditional family intervals. **What remains unanswered?** Other radius caps, equal-work effects, neural objectives and fit robustness. **Distinguishing observation:** Compare fixed 64 with the radius arm alongside the degree/cap distributions to separate broader support from this particular locality rule. [Evidence]({p}).\n'))
        p = out/'movement.json'
        if p.exists() and 'models' in read(p):
            v = read(p)
            lines += ['| Training target | Overview discrepancy | Sibling discrepancy | Movement from fixed 15 | Reflected chart frames |', '|---|---|---|---|---|']
            for a in v['models']:
                lines.append('| '+a['model']+' | '+' | '.join(f'{x:.4f}' for x in a['groups']['all']['mean_intervals']['mean'])+f' | {a["reflected_charts"]} |')
            lines += ['', f'[Movement intervals, tails and frame scales]({p}). All frames use the same old training correspondences and overview RMS. These are sampled same-point disagreements and version changes, not continuous seams or arrival drift.', '']
        p = out/'run-attempt.json'
        if p.exists():
            v = read(p)
            lines += [f'**Bounded execution: {v.get("scientific_status", v.get("status"))}.** {v.get("reason", "")} [Attempt receipt]({p}).', '']
    lines += ['Validity, mechanism, utility and promotion remain separate. No promotion or confirmation is assessed. A failed utility guard applies to the tested recipe; a resource limit leaves the comparison unresolved.', '']
    (DOCS/'locality-target.md').write_text('\n'.join(lines))
    return events
