"""Report paired density effects and interactions without changing their estimands."""
from .common import *
import numpy as np


def estimate(e,percent=True):
    factor=100 if percent else 1;lo,hi=e['ci95_percentile']
    return f"{factor*e['mean_change']:+.3f} [{factor*lo:+.3f}, {factor*hi:+.3f}]"


def plot(r):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size':10,'svg.fonttype':'none'})
    fig,axes=plt.subplots(2,2,figsize=(10,7),constrained_layout=True);tiers=r['reference_tiers']
    for ax,name in zip(axes.flat,['width_at_1m','width_at_4m','support_at_1024','support_at_2048']):
        for label,readout in r['readouts'].items():
            es=[readout['tiers'][str(n)]['contrasts'][name]['recall:B250'] for n in tiers]
            mean=np.array([e['mean_change'] for e in es])*100;ci=np.array([e['ci95_percentile'] for e in es])*100
            ax.plot(tiers,mean,marker='o',label=label.replace('_',' '));ax.fill_between(tiers,ci[:,0],ci[:,1],alpha=.12)
        ax.set_xscale('log');ax.axhline(0,color='.5',linewidth=.8);ax.set_title(name.replace('_',' '));ax.set_xlabel('Eligible reference records');ax.set_ylabel('Paired B250 change (percentage points)');ax.grid(alpha=.2);ax.legend(fontsize=8)
    fig.suptitle(f"{r['dataset'].title()} / {r['reference_policy']}: capacity and support under density\nSame1,024 development queries; conditional paired family intervals")
    path=DOCS/'figures'/f"density-paired-{r['dataset']}-{r['reference_policy']}.svg";fig.savefig(path);plt.close(fig);return bind(path)


def refresh():
    reports=[(p,read(p)) for p in sorted((ROOT/'reports').glob('density-paired-*-v1.json')) if read(p).get('status')=='complete']
    statep=ROOT/'density-paired-report-state.json';prior=read(statep) if statep.exists() else {};seen=prior.get('seen',[]);figures=dict(prior.get('figures',{}));changed=[(p,r) for p,r in reports if str(p) not in seen]
    for p,r in changed:figures[r['dataset']+'-'+r['reference_policy']]=plot(r)
    lines=['# Does the capacity or support benefit persist under density?','',f'Updated {now()}. [Campaign](README.md) · [Density endpoint profiles](density-report.md) · [Register](register.md)','',
        f'**{len(reports)}/4 complete space/policy ladders.** These paired analyses reuse all four full-horizon2D maps, every frozen reference tier and the same1,024 development-density queries. They add no fits, projection or source search. Partial density outcomes had already been exposed when this interpretation was registered, so the results remain exploratory.','',
        'Current-neighbor recovery uses the source15 targets recomputed at each reference density. Fixed-target recovery instead follows the original1M source neighbors among increasingly many competitors. These answer different questions. The clean ladder excludes the entire reserved training-family union; the serving ladder permits training members. The two populations remain separate.','',
        'All comparisons use the same qualified CPU projection/source-truth arithmetic. Each ladder verifies query pairing and exact within-tier targets. Fixed-target B15/250/2000 must not improve as nested competitors are added; inverse candidate requirements must not decrease. Fractional candidate budgets grow with population and are not subject to that monotonic rule.','']
    for p,r in reports:
        lines += [f"## {r['dataset'].title()} / {r['reference_policy']}",'',f"![Paired density effects](figures/density-paired-{r['dataset']}-{r['reference_policy']}.svg)",'',
            'All entries below are paired changes at the largest eligible tier, with95% query-family intervals. Recovery and zero fractions use percentage points; mean inverse90% requirement uses candidate counts. These are mean changes, not paired changes in tail quantiles.','',
            '| Target readout / contrast | B15 change [CI] | B250 change [CI] | B2000 change [CI] | Zero at B250 change [CI] | Mean inverse90% change [CI] |','|---|---|---|---|---|---|']
        largest=str(max(r['reference_tiers']))
        for label,rr in r['readouts'].items():
            for name in ['width_at_1m','width_at_4m','support_at_1024','support_at_2048','width_support_interaction']:
                e=rr['tiers'][largest]['contrasts'][name];lines.append(f"| {label} / {name} | "+' | '.join(estimate(e[k]) for k in ['recall:B15','recall:B250','recall:B2000','zero:B250'])+' | '+estimate(e['inverse:0.9'],False)+' |')
        lines+=['','The next table asks how the same benefit changed from1M competitors to the largest tier. A negative entry means that this specific mean benefit is smaller at greater density; it does not imply that the larger model or support policy is worse in absolute terms.','',
            '| Target readout / change of contrast | B15 change of effect (pp) [CI] | B250 change of effect (pp) [CI] | B2000 change of effect (pp) [CI] |','|---|---|---|---|']
        for label,rr in r['readouts'].items():
            for name in ['width_at_1m','width_at_4m','support_at_1024','support_at_2048']:
                e=rr['tiers'][largest]['contrasts']['density_change_of_'+name];lines.append(f"| {label} / {name} | "+' | '.join(estimate(e[k]) for k in ['recall:B15','recall:B250','recall:B2000'])+' |')
        lines+=['',f"Eligible tiers: {', '.join(f'{n:,}' for n in r['reference_tiers'])}. All per-model density changes, all six budgets, zero rates, mean inverse targets and source-distance severity changes remain in [the immutable result]({p}) (gsv). Endpoint tails, coverage, collisions, inverse quantiles and actual costs remain in the linked source profiles.",'']
    lines+=['','Intervals resample query families jointly across paired models/tiers. They condition on fixed fitted models, the frozen query role and finite reference populations; they do not estimate fit/draw variation, reference uncertainty or simultaneous coverage. Source-distance excess uses each readout\'s declared target cutoff. No new acceptance threshold, model selection or promotion claim is introduced.','',
        'The independent native16D comparison now has a [cost-gated RAM evaluation](dimension-density-report.md), with explicit admitted and unexecuted tiers. Wider-map density remains unrun. A benefit on1M references does not establish that it survives the largest eligible population. [Costs and remaining plan](plan-coverage.md).']
    (DOCS/'density-paired-report.md').write_text('\n'.join(lines)+'\n')
    with (DOCS/'density-report.md').open('a') as f:f.write('\n[Paired capacity/support effects across the full density ladder](density-paired-report.md) separates endpoint changes, density interactions and fixed-target competition with conditional uncertainty.\n')
    with (DOCS/'report.md').open('a') as f:f.write('\n[Paired density effects](density-paired-report.md) measures whether the same width/support benefit changes as competitors are added.\n')
    if changed:
        with (DOCS/'journal.md').open('a') as f:
            f.write('\n## '+now()+' — Paired density interpretation\n\n**What did we test?** Full paired width/support contrasts and their density changes on all frozen tiers, with current and fixed targets separate. **What changed?** New complete space/policy ladders are available. **How certain?** Exact identity and fixed-target monotonic controls passed; intervals are conditional paired family bootstraps, without fit/draw or simultaneous coverage.\n\n')
            for p,r in changed:
                largest=str(max(r['reference_tiers']));e=r['readouts']['current']['tiers'][largest]['contrasts']['width_at_4m']['recall:B250']
                f.write(f"- **Learned:** {r['dataset']} / {r['reference_policy']}, largest R={int(largest):,}: width benefit at4M support on current-target B250 is {estimate(e)}pp. All contrasts and adverse profiles remain in [the report](density-paired-report.md).\n")
            f.write('\n**Unanswered:** Whether a wider or native16D representation changes the full-density limitation, and whether effects survive independent fits. **Distinguishing observation:** A cost-admitted density evaluation of those representations on the same frozen queries and targets.\n')
    with (DOCS/f'daily-{now()[:10]}.md').open('a') as f:f.write(f'\nPaired density interpretation: {len(reports)}/4 complete space/policy ladders. [Capacity/support effects, density interactions and uncertainty](density-paired-report.md); no new fits or selection.\n')
    evidence=read(DOCS/'evidence/manifest.json');evidence['density_paired_reports']=[bind(p) for p,r in reports];evidence['density_paired_figures']=figures;write(DOCS/'evidence/manifest.json',evidence)
    write(statep,dict(updated_utc=now(),seen=[str(p) for p,r in reports],figures=figures))


if __name__=='__main__':refresh()
