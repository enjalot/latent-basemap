"""Portable interpretation of the registered observational cohort outputs."""
from .common import *
import numpy as np


def ci(entry,index):
    a,b=entry['ci95_percentile'][index]
    return f"{100*entry['mean'][index]:.3f} [{100*a:.3f}, {100*b:.3f}]"


def plot(r):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'svg.fonttype':'none','font.size':9})
    fig,axes=plt.subplots(2,2,figsize=(10,8),constrained_layout=True);stride=len(r['features_per_model'])
    for j,((n,w),ax) in enumerate(zip(r['cells'],axes.ravel())):
        regions=r['supported_regions'];counts=np.asarray(r['supervision'][f'n{n}-w{w}']['training_rows']);x=counts[regions]/n
        y=np.asarray([r['estimates'][f'region_{k}']['mean'][j*stride] for k in regions])*100
        interval=np.asarray([r['estimates'][f'region_{k}']['ci95_percentile'][j*stride] for k in regions])*100
        ax.errorbar(x,y,yerr=np.maximum(0,np.stack([y-interval[:,0],interval[:,1]-y])),fmt='o',markersize=3,alpha=.65,color='#2166ac',elinewidth=.6)
        ax.set_xscale('log');ax.set_ylim(bottom=0);ax.set_title(f'{n//1000000}M support · width {w}')
        ax.set_xlabel('Training fraction in source region');ax.set_ylabel('Mean region B15 recovery (%)');ax.grid(alpha=.2)
        ax.axhline(100*r['estimates']['natural']['mean'][j*stride],color='#555555',linestyle='--',label='Natural dev mean');ax.legend(fontsize=8)
    fig.suptitle(r['dataset'].title()+': quality versus training prevalence in fixed geometric regions\nConditional query-family intervals; associations do not establish a sampling effect')
    p=DOCS/'figures'/f'cohort-quality-{r["dataset"]}.svg';fig.savefig(p);plt.close(fig)
    return bind(p)


def refresh():
    data=[(p,read(p)) for p in sorted((ROOT/'reports').glob('cohort-profiles-*-v1.json')) if read(p).get('status')=='complete']
    statep=ROOT/'cohort-report-state.json';previous=read(statep) if statep.exists() else {};changed=[(p,r) for p,r in data if str(p) not in previous.get('seen',[])]
    figures=dict(previous.get('figures',{}))
    for p,r in changed:figures[r['dataset']]=plot(r)
    lines=['# Source-region coverage and conditional failures','',f'Updated {now()}. [Campaign](README.md) · [Question report](report.md) · [Register](register.md)','',
        'The64 regions were fitted on calibration source vectors before model outcomes. This analysis uses the four full-horizon support/width models in each space, identical4096 development queries, and clean1M references. It is an exposed observational analysis. No fixed-size coverage-policy or withheld-group intervention has been executed. Geometric regions do not certify rare semantic classes.','',
        'Natural means weight observed queries equally. Equal-region means give each region with at least30 development queries equal weight. Smaller-region counts remain visible and unresolved. The shared global family bootstrap preserves family dependence across regions, recomputes each region mean, and then recomputes its equal-region average. Intervals are conditional on these fitted models and this fixed supported-region set, and are not simultaneous.','',
        '| Space / support / width | Natural B15 % [95% CI] | Equal-region B15 % [95% CI] | Natural B250 % [95% CI] | Equal-region B250 % [95% CI] |','|---|---|---|---|---|']
    for p,r in data:
        stride=len(r['features_per_model'])
        for j,(n,w) in enumerate(r['cells']):
            a,b=r['estimates']['natural'],r['estimates']['equal_region'];i=j*stride
            lines.append(f"| {r['dataset']} / {n//1000000}M / {w} | {ci(a,i)} | {ci(b,i)} | {ci(a,i+1)} | {ci(b,i+1)} |")
    if not data:lines+=['| Pending the four matched full-horizon endpoints in each space | — | — | — | — |']
    lines+=['','## Conditional capacity/support changes','',
        '| Space / contrast | Natural B15 change (pp) [95% CI] | Equal-region B15 change (pp) [95% CI] |','|---|---|---|']
    for p,r in data:
        for name,a in r['paired_contrasts']['natural'].items():lines.append(f"| {r['dataset']} / {name} | {ci(a,0)} | {ci(r['paired_contrasts']['equal_region'][name],0)} |")
    lines+=['','Counts, all six budgets, zero-recovery changes, source-distance excess, actual positive endpoint events, family counts and each region’s conditional contrast are retained. Additional common strata use calibration-only quartiles of source-centroid distance and baseline region prevalence. Centroid distance is a coarse proxy and is **not** exact distance to training support.','']
    for p,r in data:
        lines += [f"{r['dataset'].title()}: {len(r['supported_regions'])}/64 regions meet the query-count condition, covering {100*r['supported_query_fraction']:.2f}% of the development queries. [Portable region table](cohort-profile-{r['dataset']}.csv) · [Exact results and examples]({p}) (gsv).",'',f"![Region prevalence and quality](figures/cohort-quality-{r['dataset']}.svg)",'']
    lines+=['## Fixed failure illustrations','',
        'An illustrative adverse region has at least30 queries and baseline1M-small mean B15 below half the baseline’s natural mean. This is an exploratory example-selection rule, not a significance gate. The query nearest that region’s baseline median B15 is shown, with stable-ID tie breaking. The identical query is retained under all four models; examples are not prevalence estimates. Complete weighted source targets, map-neighbor IDs, rank intervals, coordinates and source-excess values are in the exact records.','',
        '| Space / region / query ID | 1M small B15 % | 1M medium B15 % | 4M small B15 % | 4M medium B15 % |','|---|---:|---:|---:|---:|']
    for p,r in data:
        for e in r['failure_examples']:
            values=[f"{100*e['models'][f'n{n}-w{w}']['recall'][0]:.3f}" for n,w in r['cells']]
            lines.append(f"| {r['dataset']} / {e['region']} / {e['query_id']} | "+' | '.join(values)+' |')
    lines+=['','These measurements can expose a poor region hidden by an average, but cannot attribute it to random sampling or prove that balancing training would help. Fixed-size coverage replacements, withheld-group conditions, exact support-distance measurements and much finer rare-group studies remain separate unrun investigations. No promotion is assessed.']
    (DOCS/'cohort-report.md').write_text('\n'.join(lines)+'\n')
    with (DOCS/'report.md').open('a') as f:f.write('\n[Source-region quality, actual exposure and fixed failure examples](cohort-report.md) keep observational cohort evidence separate from the unrun sampling interventions.\n')
    if changed:
        with (DOCS/'journal.md').open('a') as f:
            f.write('\n## '+now()+' — New source-cohort evidence\n\n**What did we test?** The frozen region-level capacity/support profiles, natural versus equal-region averages, and supervision counts. **What changed?** Completed matched models now have paired region intervals and fixed cross-model failure illustrations. **How certain?** Conditional query-family uncertainty only; no causal selection effect, fit/draw variation or semantic-group claim.\n\n')
            for p,r in changed:
                f.write(f"- **Learned:** {r['dataset']}: {len(r['supported_regions'])} sufficiently populated regions cover {100*r['supported_query_fraction']:.2f}% of dev queries; {len(r['failure_examples'])} baseline-adverse regions receive fixed illustrations. The natural/equal-region contrasts and their intervals are in [the cohort report](cohort-report.md).\n")
            f.write('\n**Unanswered:** Whether changed training coverage causes improvement, and whether sparse or withheld groups generalize. **Distinguishing observation:** A fixed-size coverage-policy or leave-group-out intervention on the same query/reference populations, plus exact support-distance diagnostics.\n')
    if data:
        with (DOCS/f'daily-{now()[:10]}.md').open('a') as f:f.write('\nSource-cohort analysis now covers '+', '.join(r['dataset'] for _,r in data)+'. [Natural versus equal-region quality and fixed examples](cohort-report.md); causal coverage/withheld-group fits remain unrun.\n')
    evidence=read(DOCS/'evidence/manifest.json');evidence['observational_cohort_reports']=[bind(p) for p,_ in data];evidence['cohort_figures']=figures;write(DOCS/'evidence/manifest.json',evidence)
    write(statep,dict(updated_utc=now(),seen=[str(p) for p,_ in data],figures=figures))


if __name__=='__main__':refresh()
