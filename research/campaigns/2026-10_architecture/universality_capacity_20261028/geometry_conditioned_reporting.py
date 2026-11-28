"""Keep every predeclared source stratum and distinct intervention visible."""
from .common import *
import csv
import numpy as np


def plot(r):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size':8,'svg.fonttype':'none'})
    fig,axes=plt.subplots(2,4,figsize=(13,7),constrained_layout=True)
    keys=list(r['quartile_interactions'])
    labels=['Small 2D','Small 16D'] if r['block']=='dimension' else ['Medium 2D','Large 2D']
    for ax,key in zip(axes.ravel(),keys):
        groups=r['results'][key]
        for j,label in enumerate(labels):
            x=[];y=[];ci=[]
            for level in range(4):
                v=groups[str(level)]
                if not v['reported']:continue
                s=v['endpoint_profiles'][j];x.append(level+1);y.append(100*s['budgets']['B15']['mean_recall']);ci.append(np.asarray(s['recall_uncertainty']['ci95_percentile'][0])*100)
            if x:
                c=np.asarray(ci);ax.plot(x,y,marker='o',label=label);ax.fill_between(x,c[:,0],c[:,1],alpha=.12)
        ax.set_title(key);ax.set_xticks([1,2,3,4]);ax.set_xlabel('Frozen source quartile');ax.set_ylabel('Dev B15 recovery (%)');ax.grid(alpha=.2);ax.legend(fontsize=7)
    context='A4M / small body / full horizon' if r['block']=='dimension' else 'A1M / 2D / Wshort'
    fig.suptitle(f"{r['dataset']}: {r['block']} comparison within source strata\n{context}; 4,096 dev queries against clean1M references")
    p=DOCS/'figures'/f"geometry-conditioned-{r['dataset']}-{r['block']}.svg";fig.savefig(p);plt.close(fig);return bind(p)


def refresh():
    reports=[(p,read(p)) for p in sorted((ROOT/'reports').glob('geometry-conditioned-effect-*-v1.json')) if read(p).get('status')=='complete']
    statep=ROOT/'geometry-conditioned-report-state.json';prior=read(statep) if statep.exists() else {};seen=prior.get('seen',[]);new=[(p,r) for p,r in reports if str(p) not in seen];figures=dict(prior.get('figures',{}))
    for p,r in new:figures[r['dataset']+'-'+r['block']]=plot(r)
    lines=['# Do width and native dimension help the same source groups?','',f'Updated {now()}. [Campaign](README.md) · [Source geometry](local-dimension-report.md) · [Nearest support](support-distance-report.md) · [Plan coverage](plan-coverage.md)','',
        f'**{len(reports)}/4 registered blocks complete.** All source labelings were fixed before the new large-width and native16D endpoint quality outcomes. Earlier 2D and source-covariate results were already exposed; this is exploratory analysis, not confirmation.','',
        'The native-dimension comparison holds the width-1024 body, A4M support and 650,874-update policy fixed, with 14,350 additional output parameters. The width comparison is 4096 versus 2048 at A1M and the common 323,102-update prefix. Their support and work differ, so they are separate interventions; their effects are not pooled into a shared width-versus-dimension estimate. Actual adaptive sample paths can also differ under the same policy.','',
        'Every block uses the same 4,096 development queries and clean1M reference/target frame. Stratification reuses six local-dimension labelings (two source panels × three neighbor counts), both A1M/A4M nearest-support quartiles, and all64 source regions. All cutpoints came from source-only calibration. Undefined and small groups remain counted. No favorable scale or stratum is selected.','',
        '## Paired effect on the complete development population','',
        '| Space | Intervention | B15 change (pp; conditional 95% CI) | B250 change | B2000 change |','|---|---|---|---|---|']
    def f(v):
        ci=v['ci95_percentile'];return f"{100*v['mean_change']:+.3f} [{100*ci[0]:+.3f}, {100*ci[1]:+.3f}]"
    for p,r in reports:
        e=r['results']['all_queries']['0']['paired_effect'];lines.append(f"| {r['dataset']} | {r['block']} | "+' | '.join(f(e['recall:'+b]) for b in ['B15','B250','B2000'])+' |')
    if not reports:lines+=['| Pending producer fits/profiles | — | — | — | — |']
    lines+=['','## Does the model effect differ between source quartiles?','',
        'Each row subtracts the paired model effect in the lowest source quartile from the effect in the highest. Positive values mean a larger gain (or smaller loss) in the highest group. This does not mean the highest group has better absolute quality. The family bootstrap jointly resamples the whole development population, retaining any family shared across strata and both model outcomes.','',
        '| Space / intervention | Source labeling | High-minus-low B15 effect (pp; conditional 95% CI) | B250 | B2000 |','|---|---|---|---|---|']
    for p,r in reports:
        for key,v in r['quartile_interactions'].items():
            fields=[f(v['high_minus_low_effect']['recall:'+b]) for b in ['B15','B250','B2000']] if v['reported'] else ['Insufficient group coverage']*3
            lines.append(f"| {r['dataset']} / {r['block']} | {key} | "+' | '.join(fields)+' |')
    for key in figures:lines+=['',f'![{key} source-stratified endpoints](figures/geometry-conditioned-{key}.svg)']
    rows=[]
    for p,r in reports:
        for partition,groups in r['results'].items():
            for group,v in groups.items():
                if v['reported']:
                    for feature,effect in v['paired_effect'].items():
                        ci=effect['ci95_percentile'];rows.append(dict(dataset=r['dataset'],block=r['block'],partition=partition,group=group,queries=v['queries'],query_fraction=v['query_fraction'],reported=True,feature=feature,mean_change=effect['mean_change'],ci95_low=ci[0],ci95_high=ci[1],source_report=str(p)))
                else:rows.append(dict(dataset=r['dataset'],block=r['block'],partition=partition,group=group,queries=v['queries'],query_fraction=v['query_fraction'],reported=False,feature='',mean_change=None,ci95_low=None,ci95_high=None,source_report=str(p)))
    cp=DOCS/'geometry-conditioned-effects.csv'
    if rows:
        with cp.open('w',newline='') as out:
            w=csv.DictWriter(out,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
        lines+=['','[All paired source-region/quartile effects and coverage](geometry-conditioned-effects.csv) include six recovery and zero axes, five mean inverse budgets and mean source-distance excess. The source artifacts retain both endpoints’ complete tails, coverage, severity and inverse-budget distributions, plus per-query arrays.']
    lines+=['','## Interpretation limits','',
        'A larger native16D benefit in a high-estimate group is compatible with a local-complexity explanation, but source density, support distance, representation effects and estimator scale remain competing explanations. A width effect can also vary by these covariates. No interaction identifies true corpus dimension, an irreducible 2D limit or causal coverage.','',
        'Intervals condition on the fitted models, fixed reference population and source labels. They omit fit/draw, calibration-cut, source-panel and simultaneous uncertainty. All registered labelings and all groups remain visible; regional extrema are descriptive. No acceptance gate changes and **promotion is not assessed**. Pending or cost-limited producer comparisons remain unresolved.','']
    for p,r in reports:lines.append(f'- [{p.stem}]({p}) (gsv): inputs, source labels, controls, full profiles, paired changes, arrays and actual CPU time.')
    (DOCS/'geometry-conditioned-report.md').write_text('\n'.join(lines)+'\n')
    with (DOCS/'report.md').open('a') as out:out.write('\n[Source-stratified width and native-dimension effects](geometry-conditioned-report.md) retain every prespecified geometry/support group and separate the two support/work contexts.\n')
    if new:
        with (DOCS/'journal.md').open('a') as out:
            out.write('\n## '+now()+' — New source-stratified intervention profiles\n\n**What did we test?** Native16D and large-width effects within frozen local-dimension, nearest-support and source-region strata. **What changed and what did we learn?**\n\n')
            for p,r in new:
                e=r['results']['all_queries']['0']['paired_effect'];out.write(f"- {r['dataset']} / {r['block']}: all-dev B15 change "+f(e['recall:B15'])+' percentage points. All eight quartile interactions and all64 region profiles are retained in [the report](geometry-conditioned-report.md).\n')
            out.write('\n**How certain?** Conditional paired family intervals; no fit/draw, label-boundary or simultaneous uncertainty. **Unanswered:** Whether any heterogeneity identifies causal complexity versus correlated support/density. **Distinguishing observation:** A fixed-size coverage or target/sampler intervention could change one explanation while holding the others more nearly fixed. The width and dimension blocks use different support/work contexts and are not a direct pooled comparison.\n')
    manifest=read(DOCS/'evidence/manifest.json');manifest['geometry_conditioned_effects']=[bind(p) for p,r in reports];manifest['geometry_conditioned_figures']=figures
    if rows:manifest['geometry_conditioned_table']=bind(cp)
    write(DOCS/'evidence/manifest.json',manifest);write(statep,dict(updated_utc=now(),seen=[str(p) for p,r in reports],figures=figures))


if __name__=='__main__':refresh()
