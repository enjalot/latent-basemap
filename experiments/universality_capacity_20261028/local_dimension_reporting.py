"""Keep local-dimension scale dependence and undefined coverage visible."""
from .common import *
import numpy as np


def plots(feature,quality):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size':10,'svg.fonttype':'none'});ds=feature['dataset'];fig,ax=plt.subplots(figsize=(6,4),constrained_layout=True)
    for n in feature['reference_sizes']:
        qs=[feature['distributions'][f'n{n}-k{k}']['dev']['dimension_estimate_quantiles'] for k in feature['ks']]
        if all(v is not None for v in qs):
            q=np.asarray(qs);ax.plot(feature['ks'],q[:,3],marker='o',label=f'{n:,} references');ax.fill_between(feature['ks'],q[:,1],q[:,5],alpha=.12)
    ax.set_xscale('log');ax.set_xlabel('Neighbor count k');ax.set_ylabel('Local dimension estimate');ax.set_title(ds.title()+': source-panel estimates\nMedian and 10th–90th percentiles across dev queries');ax.grid(alpha=.2);ax.legend()
    p=DOCS/'figures'/f'local-dimension-{ds}.svg';fig.savefig(p);plt.close(fig);out={'distribution':bind(p)}
    if quality:
        fig,axes=plt.subplots(2,3,figsize=(12,7),constrained_layout=True)
        for ni,n in enumerate(feature['reference_sizes']):
            for ki,k in enumerate(feature['ks']):
                ax=axes[ni,ki];groups=quality['results'][f'n{n}-k{k}']['groups']
                for model,c in enumerate(quality['cells']):
                    x=[];y=[];ci=[]
                    for quartile in range(4):
                        g=groups[f'quartile{quartile}']
                        if not g['reported']:continue
                        s=g['models'][model]['profile'];x.append(quartile+1);y.append(100*s['budgets']['B15']['mean_recall']);ci.append(np.asarray(s['recall_uncertainty']['ci95_percentile'][0])*100)
                    if x:
                        a=np.asarray(ci);ax.plot(x,y,marker='o',label=f"{c['training_n']//1000000}M / w{c['width']}");ax.fill_between(x,a[:,0],a[:,1],alpha=.08)
                ax.set_title(f'{n:,} source references / k{k}');ax.set_xticks([1,2,3,4]);ax.set_xlabel('Calibration-defined dimension quartile');ax.set_ylabel('Dev B15 recovery (%)');ax.grid(alpha=.2)
                if ax.lines:ax.legend(fontsize=7)
        fig.suptitle(ds.title()+': quality by source geometry\nDifferent strata contain different queries; model comparisons within a stratum are paired')
        p=DOCS/'figures'/f'local-dimension-quality-{ds}.svg';fig.savefig(p);plt.close(fig);out['quality']=bind(p)
    return out


def refresh():
    features=[];quality=[]
    for ds in ['monet','openalex']:
        for prefix,target in [('local-dimension',features),('local-dimension-profiles',quality)]:
            p=ROOT/'reports'/f'{prefix}-{ds}-v1.json'
            if p.exists() and read(p).get('status')=='complete':target.append((p,read(p)))
    statep=ROOT/'local-dimension-report-state.json';prior=read(statep) if statep.exists() else {};seen=prior.get('seen',[]);allreports=features+quality
    new=[(p,r) for p,r in allreports if str(p) not in seen];figures=dict(prior.get('figures',{}))
    for ds in sorted(set(r['dataset'] for p,r in new)):
        f=next((r for p,r in features if r['dataset']==ds),None);q=next((r for p,r in quality if r['dataset']==ds),None)
        if f:figures[ds]=plots(f,q)
    lines=['# Does local source geometry describe difficult queries?','',f'Updated {now()}. [Campaign](README.md) · [Register](register.md) · [Exact support distance](support-distance-report.md)','',
        f'**{len(features)}/2 source diagnostics and {len(quality)}/2 quality analyses complete.** Both spaces use the same 1,024 calibration and 4,096 development queries. Reference panels are the first 8,192 and all 16,384 frozen calibration vectors. Stable-ID self matches are excluded; development families are disjoint from this panel.','',
        '## Measurement and scope','',
        'We use the original local estimator in equation 8 of [Levina and Bickel (2004)](https://www.stat.berkeley.edu/~bickel/mldim.pdf): `(k−1) / sum(log(T_k / T_j), j=1…k−1)`. Distances are Euclidean chord lengths between FP64-renormalized canonical source vectors. The estimates are reported separately at k=15, 64 and 256; no scale is selected from quality outcomes.','',
        'The estimator assumes approximately constant local density. Finite sample, curvature, boundaries, noise and neighborhood size can bias it. These panel estimates are explanatory covariates, with no claim to recover a true corpus dimension, required training size or minimum output dimension. The original k−1 normalization is retained; finite-sample unbiasedness is not assumed.','',
        'Zero radii or nonpositive log-ratio sums make a query/scale undefined. Those cases remain visible; neighbors are never removed to redefine k. Exact kth-radius ties, defined coverage and numerical witnesses are retained. The radius-squaring control detects the factor-of-two error that would arise from using squared distances in this formula.','',
        '## Scale and reference-panel sensitivity','',
        '| Space | Source references | k | Defined dev (%) | Estimate: p10 / median / p90 | Calibration quartile cuts |','|---|---:|---:|---:|---|---|']
    for p,r in features:
        for n in r['reference_sizes']:
            for k in r['ks']:
                key=f'n{n}-k{k}';g=r['distributions'][key]['dev'];v=g['dimension_estimate_quantiles'];cuts=r['calibration_quartile_cuts'][key]
                summary=' / '.join(f'{v[i]:.2f}' for i in [1,3,5]) if v else 'undefined';cs=' / '.join(f'{x:.2f}' for x in cuts) if cuts else 'insufficient defined calibration'
                lines.append(f"| {r['dataset']} | {n:,} | {k} | {100*g['defined_fraction']:.3f} | {summary} | {cs} |")
    if not features:lines+=['| Pending bounded source computations | — | — | — | — | — |']
    for ds in figures:lines+=['',f'![{ds} local dimension scale sensitivity](figures/local-dimension-{ds}.svg)']
    lines+=['','## Association with support distance and recovery','',
        'Correlations below are descriptive Spearman coefficients on the defined development subset. The source references are much smaller than the 1M clean population used to measure map quality. The geometry and retrieval populations therefore have different roles and scales.','',
        '| Space | Source references / k | With exact A1M support distance | With B15: 1M small / medium / 4M small / medium |','|---|---|---:|---|']
    for p,r in quality:
        for key,g in r['results'].items():
            def fmt(v):return f'{v:+.3f}' if v is not None else 'undefined'
            lines.append(f"| {r['dataset']} | {key} | {fmt(g['source_support_distance_spearman'])} | "+' / '.join(fmt(v) for v in g['model_B15_spearman'])+' |')
    if not quality:lines+=['| Pending paired quality profiles | — | — | — |']
    for ds,v in figures.items():
        if 'quality' in v:lines+=['',f'![{ds} map quality by local dimension strata](figures/local-dimension-quality-{ds}.svg)']
    lines+=['','The plots use source-only calibration quartiles, fixed before the development-stratum analysis. All four full 2D support/width cells appear. Shading shows conditional family intervals for each mean. Different strata contain different queries; changes across models within each stratum are paired. Groups below 30 queries and undefined estimates retain counts but no quality interval.','',
        'The complete artifacts retain every stratum’s query coverage, all six budgets, tails, zero/coverage/loss profiles, severity, inverse-budget distributions and paired support/width/interaction changes. These observational associations cannot distinguish intrinsic complexity from density, coverage, representation artifacts or changed training targets. A controlled intervention or a matched dimension-effect analysis would be needed for that explanation.','',
        'This continuation follows exposed core development results and is exploratory. Intervals condition on fixed fitted models, fixed reference panels and source-defined strata; they omit fit/reference-draw variation and simultaneous coverage. Full-population dimension, semantic rarity and causal coverage remain unresolved. Promotion is not assessed.','']
    for p,r in allreports:lines.append(f'- [{p.stem}]({p}) (gsv): identities, controls, arrays, estimator coverage, full profiles and costs.')
    (DOCS/'local-dimension-report.md').write_text('\n'.join(lines)+'\n')
    with (DOCS/'report.md').open('a') as f:f.write('\n[Local source dimension at multiple scales](local-dimension-report.md) reports panel sensitivity, undefined coverage and exploratory quality associations.\n')
    with (DOCS/f'daily-{now()[:10]}.md').open('a') as f:f.write(f'\nLocal source dimension: {len(features)}/2 source diagnostics and {len(quality)}/2 quality analyses complete. [Scale, coverage and conditional associations](local-dimension-report.md); no universal dimension claim.\n')
    if new:
        with (DOCS/'journal.md').open('a') as f:
            f.write('\n## '+now()+' — Local source dimension diagnostics\n\n**What did we test?** A fixed local distance-growth estimator at three neighbor counts and two nested source-panel sizes. **What changed?** New source estimates or quality-stratum analyses completed. **How certain?** Numerical/radius controls and role identities passed; finite-panel estimator bias and source-panel uncertainty remain.\n\n')
            for p,r in new:
                f.write(f"- **Learned:** {r['dataset']} / {p.stem}: complete scales, coverage and any quality associations are in [the report](local-dimension-report.md).\n")
            f.write('\n**Unanswered:** Whether geometry causes the difficult-query pattern, and whether native dimension or a controlled coverage policy changes it. **Distinguishing observation:** Matched dimension/intervention effects within the same frozen source strata, with larger-panel sensitivity retained.\n')
    manifest=read(DOCS/'evidence/manifest.json');manifest['local_dimension_diagnostics']=[bind(p) for p,r in allreports];manifest['local_dimension_figures']=figures;write(DOCS/'evidence/manifest.json',manifest)
    write(statep,dict(updated_utc=now(),seen=[str(p) for p,r in allreports],figures=figures))


if __name__=='__main__':refresh()
