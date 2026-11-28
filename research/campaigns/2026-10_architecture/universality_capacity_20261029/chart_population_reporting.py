"""Unbound H40 scientific report and result journal entries."""
from .common import *
from .chart_resolution_depth_reporting import interval


def refresh():
    reg=ROOT/'registrations/hierarchy-chart-population-v1.json'
    if not reg.exists():return []
    r=read(reg);f=r['forecasts'];events=[]
    lines=['# Do frozen learned charts tolerate more unseen points?','',
        '[Design, roles and stopping rules](chart-population-plan.md) · [Depth/objective controls](chart-resolution-depth.md) · [Internal function locality](chart-piecewise.md) · [Scientific synthesis](window-synthesis.md)','',
        'H40 grows the clean reference population from one million to four million without changing any learned function, coordinate frame, overview or visible window. It includes H25, the deeper H37 function and the piecewise H39 function in both datasets. The matched native teacher profiles already exist. Original one-million coordinate hashes and all 5,120 query coordinates must reproduce exactly before new outcomes are scored.','',
        'Current targets ask how much of the four-million source neighborhood the map recovers. Fixed-original targets hold the old one-million source neighbors constant while adding competitors. Their difference separates target replacement from crowding. Both readouts retain the same 16 visible parent charts. Internal routing never removes candidates.','',
        f'[Frozen registration]({reg}). Full new bounds: **{f["new_gpu_stage_hours_bound"]:.3f} GPU-stage hours, {f["new_cpu_core_hours_bound"]:.3f} CPU-core hours, {f["new_retained_gib_bound"]:.3f} GiB**. Reconstruction of previously retired student reference arrays is newly charged. All four-million arrays stay in RAM; exact hashes and per-query statistics are retained. [Accounting](resource-accounting.md).','']
    if (DOCS/'figures/chart-population-v2.svg').exists():
        lines += ['![Frozen maps under more candidate competition and changed source targets](figures/chart-population-v2.svg)', '', '[Figure sources and plotted values](figures/chart-population-v2.sources.json). Absolute per-cell intervals are distinct from the paired contrasts below.', '']
    for ds,title in [('openalex','OpenAlex'),('monet','MONET')]:
        out=ROOT/'hierarchy'/ds/'chart-population-v1';lines+=['## '+title,'']
        p=out/'attempt.json'
        if p.exists():
            v=read(p);lines += [f'Execution: **{v["scientific_status"]}** — {v["reason"]}. [Attempt and dependency costs]({p}).','']
        else:lines += ['Execution pending or active. A missing outcome remains unresolved.','']
        lines+=['| Map | Population / source targets | B15, % | B250, % | B2000, % | Zero B15, % | Coverage, % |','|---|---|---:|---:|---:|---:|---:|']
        for c in ('teacher','baseline','depth','piecewise'):
            for pop,label in [('1000000','1M / current'),('4000000','4M / current'),('4000000-fixed1000000','4M / original1M')]:
                p=Path(r['teacher_profiles'][ds][pop]['path']) if c=='teacher' else Path(r['one_million'][ds][c]['profile']['path']) if pop=='1000000' else out/f'{pop}-{c}.json'
                if not p.exists():lines.append(f'| {c} | {label} | Pending / unresolved | — | — | — | — |');continue
                g=read(p)['groups']['all'];m=g['recall_uncertainty']['mean']
                lines.append(f'| [{c}]({p}) | {label} | {100*m[0]:.3f} | {100*m[1]:.3f} | {100*m[2]:.3f} | {100*g["zero_recovery_fraction"][0]:.3f} | {100*g["coverage_uncertainty"]["mean"][0]:.3f} |')
        lines += ['', 'The linked profiles retain all six budgets, tail and zero-recovery distributions, coverage, inverse reachability, source excess, density/collisions and owner/boundary cohorts. Sixteen visible windows impose the same source coverage on every function at a given population/target definition.','']
        p=out/'contrasts.json'
        if p.exists():
            v=read(p);lines+=['| Current4M contrast | B15, pp [95% CI] | B250 | B2000 | Original utility guards |','|---|---|---|---|---|']
            for c in v['comparisons']:
                if not c['primary']:continue
                gate=', '.join(k+': '+('passed' if passed else 'not passed') for k,passed in c['registered_utility'].items())
                lines.append('| '+c['cell']+' − '+c['control']+' | '+' | '.join(interval(c['groups']['all'],i) for i in range(3))+' | '+gate+' |')
            lines+=['','| Map / population mechanism | B15 change, pp [95% CI] | B250 | B2000 |','|---|---|---|---|']
            for c in v['density']:
                lines.append('| '+c['cell']+' / '+c['name']+' | '+' | '.join(interval(c['groups']['all'],i) for i in range(3))+' |')
            lines+=['','| Change in candidate-minus-H25 advantage, 4M versus1M | B15, pp [95% CI] | B250 | B2000 |','|---|---|---|---|']
            for c in v['interactions']:
                lines.append('| '+c['cell']+' / '+c['population']+' | '+' | '.join(interval(c['groups']['all'],i) for i in range(3))+' |')
            lines+=['',f'[All registered contrasts, conditional cohorts and unresolved cells]({p}). Scientific status: **{v["scientific_status"]}**. Primary usefulness and teacher preservation are separate; density interactions have no added gate.','']
            findings='; '.join(c['cell']+' minus H25 at4M: B15 '+interval(c['groups']['all'],0)+'pp, B2000 '+interval(c['groups']['all'],2)+'pp' for c in v['comparisons'] if c['primary'] and c['control']=='baseline')
            events.append((str(p),f'### {title} — frozen learned charts at four million unseen points\n\n**What did we test?** H25, depth and piecewise placement with1M→4M references at unchanged16visiblewindows. **What changed?** Candidatepopulation and, in a separate readout, the source targets; functions and all old coordinates remain exact. **What did we learn?** {findings or "No valid primary comparison after bounded attempts."}. Fixed-original targets separate competition from changed source neighbors. **How certain?** Synthetic and all-owner full-reference oracles plus conditional family intervals on fixed fits/development roles. **What remains unanswered?** Full-corpus learned-map behavior, new distributions, fit robustness, direct neighborhood losses and shared learned scales. **Distinguishing observation:** The registered difference between current and fixed targets, and candidate-minus-baseline advantages at each population, identifies whether crowding changes the architecture tradeoff. [Evidence]({p}).\n'))
        p=out/'projection.json'
        if p.exists():
            v=read(p);lines += [f'**New shared reconstruction:** source reads {v["source_read_seconds"]:.2f}s; prediction for all three frozen functions {v["prediction_seconds"]:.2f}s. [Every full/prefix/query identity and query coordinates]({p}). Whole worker occupancy also includes qualification, scoring and output; this streaming cost is not a request-latency estimate.','']
    lines += ['**Validity:** exact original coordinates, roles and qualified exhaustive ranks. **Mechanism:** candidate competition and changed targets under fixed functions. **Utility:** original usefulness/preservation guards with the complete quality and cost profiles. **Promotion:** not assessed.','',
        'The two datasets have separate fitted functions. Conditional intervals do not cover new fits, new query draws, simultaneous comparisons or cross-dataset transfer. The prior one-million movement/fidelity and request costs still apply to the same functions; no new four-million teacher-coordinate fidelity is claimed. Missing or cost-limited comparisons remain unresolved.','']
    (DOCS/'chart-population.md').write_text('\n'.join(lines));return events
