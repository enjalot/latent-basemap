"""Portable readout for exact nearest-training-support diagnostics."""
from .common import *
import numpy as np


def ci(e,k):
    lo,hi=e['ci95_percentile'][k]
    return f"{100*e['mean'][k]:.3f} [{100*lo:.3f}, {100*hi:.3f}]"


def plot(r):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'svg.fonttype':'none','font.size':10})
    fig,ax=plt.subplots(figsize=(8,5),constrained_layout=True);stride=len(r['features_per_model'])
    for i,(n,w) in enumerate(r['cells']):
        keys=[f'support1000000_distance{k}' for k in range(4)]
        if any(k not in r['estimates'] for k in keys):continue
        points=np.asarray([r['estimates'][k]['mean'][i*stride] for k in keys])*100
        interval=np.asarray([r['estimates'][k]['ci95_percentile'][i*stride] for k in keys])*100
        ax.errorbar(np.arange(4)+(i-1.5)*.035,points,yerr=np.maximum(0,np.stack([points-interval[:,0],interval[:,1]-points])),
            marker='o',capsize=3,label=f'{n//1000000}M support, width {w}')
    ax.set_xticks(range(4),['1: nearest','2','3','4: farthest'])
    ax.set_xlabel('Exact distance to A1M training support: calibration-defined quartiles')
    ax.set_ylabel('Mean B15 recovery (%)');ax.set_ylim(bottom=0);ax.grid(alpha=.2);ax.legend(fontsize=8)
    ax.set_title(r['dataset'].title()+': support distance and map detail\nConditional query-family intervals; observational association')
    path=DOCS/'figures'/f'exact-support-distance-{r["dataset"]}.svg';fig.savefig(path);plt.close(fig);return bind(path)


def refresh():
    statep=ROOT/'support-distance-report-state.json';old=read(statep) if statep.exists() else {};seen=old.get('seen',[])
    reports=[(p,read(p)) for p in sorted((ROOT/'reports').glob('support-distance-profiles-*-v1.json')) if read(p).get('status')=='complete']
    changed=[(p,r) for p,r in reports if str(p) not in seen];figures=dict(old.get('figures',{}))
    for p,r in changed:figures[r['dataset']]=plot(r)
    lines=['# Exact distance to training support','',f'Updated {now()}. [Campaign](README.md) · [Cohort diagnosis](cohort-report.md) · [Register](register.md)','',
        'This diagnostic follows the exposed MONET observation that far-centroid queries recovered more detail than near-centroid queries. It measures exact nearest-source distance to frozen A1M/A4M training supports in both existing spaces. Source-centroid distance and nearest-support distance are different measurements. No new fit, confirmation, replication or sampling intervention is included.','',
        'All 1,024 calibration and 4,096 development queries retain their roles. Exhaustive FP64 source scans use qualified canonical FP32 vectors and independent full-support witnesses. Quartile thresholds use calibration only. Primary A1M-distance groups retain the same queries under all four full-horizon maps; A4M-distance groups are a separate secondary readout. Intervals are conditional within-stratum family bootstraps, not simultaneous or fit/draw uncertainty.','',
        '| Space | Timing pilot | Full exact scan | Quality associations |','|---|---|---|---|']
    for ds in ['openalex','monet']:
        def status(name):
            p=ROOT/'reports'/name
            return read(p)['status'] if p.exists() else 'pending'
        lines.append(f"| {ds} | {status('support-distance-pilot-'+ds+'-v1.json')} | {status('support-distance-'+ds+'-v1.json')} | {status('support-distance-profiles-'+ds+'-v1.json')} |")
    for p,r in reports:
        lines += ['',f'## {r["dataset"].title()}','',
            f"![Exact support distance and quality](figures/exact-support-distance-{r['dataset']}.svg)",'',
            '| A1M distance quartile / queries | Model | B15 % [95% CI] | B250 % [95% CI] | B2000 % [95% CI] |','|---|---|---|---|---|']
        stride=len(r['features_per_model'])
        for k in range(4):
            key=f'support1000000_distance{k}';e=r['estimates'].get(key)
            if e is None:continue
            for i,(n,w) in enumerate(r['cells']):
                lines.append(f"| {k+1} / {r['group_counts'][key]} | {n//1000000}M / {w} | {ci(e,i*stride)} | {ci(e,i*stride+1)} | {ci(e,i*stride+2)} |")
        lines += ['', 'The next table holds each A1M-distance group fixed and reports the paired4M-minus1M support change. It separates within-group changes from the overall mean; intervals are conditional and are not simultaneous.', '',
            '| A1M distance quartile | Width | B15 change (pp) [95% CI] | B250 change (pp) [95% CI] | B2000 change (pp) [95% CI] |','|---|---:|---:|---:|---:|']
        for k in range(4):
            e=r['estimates'].get(f'support1000000_distance{k}')
            if e is None:continue
            for width in [1024,2048]:
                offset=(len(r['cells'])+r['contrast_order'].index(f'support_at_{width}'))*stride
                lines.append(f'| {k+1} | {width} | {ci(e,offset)} | {ci(e,offset+1)} | {ci(e,offset+2)} |')
        delta=r['dev_support_distance_change'];dist=read(checked(r['distances']))
        lines += ['',f"Moving from A1M to A4M strictly reduces exact nearest distance for {100*delta['fraction_strictly_reduced']:.2f}% of development queries; mean cosine-distance change {delta['mean']:.6f}. Nested distances never increase. This geometric change alone is not evidence of a causal map-quality effect.",'',
            '| Support used for distance | Spearman with centroid distance | Model | Spearman with B15 |','|---|---:|---|---:|']
        for support,c in r['descriptive_correlations'].items():
            for model,value in c['with_model_B15'].items():lines.append(f"| {support} | {c['with_centroid_distance']:.4f} | {model} | {value:.4f} |")
        lines += ['', 'Correlation coefficients are descriptive point estimates without significance claims. Exact quartile cuts, secondary A4M strata, paired support/width contrasts, all budgets, tails, zero fractions, coverage, source-distance severity and inverse candidate requirements remain in the immutable result.', '',
            f"Full scan: {dist['source_rows']:,} support rows × {dist['query_count']:,} queries, {dist['elapsed_seconds']:.1f} elapsed seconds. Pilot and evaluation costs are separately charged. [Exact results]({p}) · [Scan and witnesses]({r['distances']['path']}) (gsv)."]
    lines += ['', 'These associations cannot establish that balancing training, adding support or withholding a group causes improvement. Exact support distance is also not a local intrinsic-dimension measurement. The registered conditional profiles guide subsequent interventions; no new promotion gate is introduced.']
    (DOCS/'support-distance-report.md').write_text('\n'.join(lines)+'\n')
    with (DOCS/'report.md').open('a') as f:f.write('\n[Exact nearest-training-support distance](support-distance-report.md) distinguishes a measured support-distance association from coarse centroid geometry and causal sampling effects.\n')
    if changed:
        with (DOCS/'journal.md').open('a') as f:
            f.write('\n## '+now()+' — Exact support-distance associations\n\n**What did we test?** Exhaustive nearest-source distances to nested training supports and all matched map profiles in fixed calibration-defined distance strata. **What changed?** New completed scans and quality associations are linked below. **How certain?** Numerical witnesses and nested-distance controls passed; query-family intervals are conditional, and correlations are descriptive.\n\n')
            for p,r in changed:
                x=r['descriptive_correlations']['1000000'];delta=r['dev_support_distance_change']
                f.write(f"- **Learned:** {r['dataset']}: A1M nearest distance versus centroid distance Spearman {x['with_centroid_distance']:.4f}; A4M reduces nearest distance for {100*delta['fraction_strictly_reduced']:.2f}% of dev queries. All four model associations are in [the question report](support-distance-report.md).\n")
            f.write('\n**Unanswered:** Whether a targeted coverage intervention causes better utility, and whether associations survive different fits or populations. **Distinguishing observation:** A frozen fixed-size support replacement or withheld-group fit with matched targets, work and full profiles.\n')
    with (DOCS/f'daily-{now()[:10]}.md').open('a') as f:
        f.write('\nExact nearest-training-support diagnosis: '+(', '.join(r['dataset'] for _,r in reports)+' complete' if reports else 'registered timing pilots/scans pending')+'. [Distances, conditional profiles and costs](support-distance-report.md); no causal sampling claim.\n')
    evidence=read(DOCS/'evidence/manifest.json');evidence['exact_support_distance_reports']=[bind(p) for p in sorted((ROOT/'reports').glob('support-distance-*-v1.json'))]
    evidence['exact_support_distance_figures']=figures;write(DOCS/'evidence/manifest.json',evidence)
    write(statep,dict(updated_utc=now(),seen=[str(p) for p,_ in reports],figures=figures))


if __name__=='__main__':refresh()
