"""Report the explicitly exploratory exact-support U7 continuation."""
from .common import *
from .artifact_audit import walk

KEYS=['existing_combined','nearest_support_only','combined_plus_support']


def plot(dataset,records):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size':10,'svg.fonttype':'none'})
    fig,axes=plt.subplots(2,2,figsize=(10,7),constrained_layout=True)
    cells=[(1000000,1024),(1000000,2048),(4000000,1024),(4000000,2048)]
    for ax,(n,w) in zip(axes.flat,cells):
        match=next((r for _,r in records if r['training_n']==n and r['width']==w),None)
        if match:
            for key in KEYS:
                curve=match['results'][key]['dev']['risk_coverage']
                ax.plot([v['actual_coverage'] for v in curve],[100*v['profile']['budgets']['B15']['mean_recall'] for v in curve],marker='o',label=key.replace('_',' '))
        ax.set_title(f'{n//1000000}M support, width{w}'+('' if match else ': pending'))
        ax.set_xlabel('Fraction of queries retained');ax.set_ylabel('Mean B15 recovery (%)');ax.grid(alpha=.2);ax.set_ylim(bottom=0)
    handles,labels=next((ax.get_legend_handles_labels() for ax in axes.flat if ax.get_legend_handles_labels()[0]),([],[]))
    fig.legend(handles,labels,loc='outside lower center',ncol=3,fontsize=8)
    fig.suptitle(dataset.title()+': information from exact training-support distance\nExploratory fixed-recipe predictors; source-search cost is additional')
    path=DOCS/'figures'/f'support-reliability-{dataset}.svg';fig.savefig(path);plt.close(fig);return bind(path)


def number(value):return 'undefined' if value is None else f'{value:.3f}'


def refresh():
    reports=[(p,read(p)) for p in sorted((ROOT/'support-reliability').glob('*.json')) if read(p).get('status')=='complete']
    statep=ROOT/'support-reliability-report-state.json';previous=read(statep) if statep.exists() else {};seen=previous.get('seen',[])
    changed=[(p,r) for p,r in reports if str(p) not in seen];figures=dict(previous.get('figures',{}))
    for ds in sorted({r['dataset'] for _,r in changed}):figures[ds]=plot(ds,[(p,r) for p,r in reports if r['dataset']==ds])
    for p,r in reports:
        # The frozen final evidence auditor scans reports/, so expose every
        # scientific input/output binding from this additional result folder.
        immutable(ROOT/'reports'/('support-reliability-evidence-'+p.stem+'-v1.json'),
                  dict(status='complete',result=bind(p),source_artifacts=[dict(path=b['path'],sha256=b['sha256']) for b in walk(r)]))
    lines=['# Does exact support distance improve failure warnings?','',f'Updated {now()}. [Campaign](README.md) · [Original reliability](reliability-report.md) · [Support-distance associations](support-distance-report.md)','',
        f'Completed cells: **{len(reports)}/8**. This fixed-recipe continuation addresses the plan\'s exact support-distance indicator. Original MONET development associations were already exposed when it was registered. The new outcomes are exploratory; no confirmation panel, promotion or fitted-map replication is involved.','',
        'Each model uses distance to its actual A1M or A4M training support. Both new predictors use the same512 calibration labels and ridge(alpha1) recipe as the original screen; a separate512-query check and all4096 development queries remain distinct. The existing combined predictor is reused without refitting, and its profiles must reproduce exactly. No feature or parameter sweep is admitted.','',
        '| Space / support / width | Predictor | Check zero-recovery AUC | Dev AUC | Dev AUC change from existing | Retained-half B15 % [95% CI] | Retained-half zero % |','|---|---|---:|---:|---:|---|---:|']
    for p,r in reports:
        baseline=r['results']['existing_combined']['dev']['zero_recovery_auc']
        for key in KEYS:
            d=r['results'][key]['dev'];check=r['results'][key]['calibration_check'];half=next(v for v in d['risk_coverage'] if v['requested_coverage']==.5)['profile']
            e=half['recall_uncertainty'];point=e['mean'][0];lo,hi=e['ci95_percentile'][0]
            delta=d['zero_recovery_auc']-baseline if baseline is not None and d['zero_recovery_auc'] is not None else None
            lines.append(f"| {r['dataset']} / {r['training_n']//1000000}M / {r['width']} | {key} | {number(check['zero_recovery_auc'])} | {number(d['zero_recovery_auc'])} | {number(delta)} | {100*point:.3f} [{100*lo:.3f}, {100*hi:.3f}] | {100*half['zero_recovery_fraction'][0]:.3f} |")
    if not reports:lines.append('| All registered cells pending | — | — | — | — | — | — |')
    lines+=['','AUC and its change are descriptive point estimates. Retained-subset intervals resample query families conditional on the fixed predictor and selection; they do not include predictor fitting or neural draw/seed variability, and are not simultaneous. Different predictors can retain different queries: their conditional means are not a paired policy-effect estimate. No fallback has supplied answers for rejected queries.','']
    for ds in ['monet','openalex']:
        if ds in figures:lines+=['',f'![Exact support-distance risk/coverage: {ds}](figures/support-reliability-{ds}.svg)']
    lines+=['','The immutable results retain all10/25/50/75/90/100-percent retention points, six retrieval budgets, zero fractions, tails, distance severity, coverage and inverse-budget requirements. Curves above show point means; the full conditional intervals remain in the result.','',
        '## Information has a source-search cost','',
        'The exact support distances come from already charged exhaustive scans over4M source vectors and5120 calibration/development queries, including the nested1M subset. Reuse here adds only predictor fitting and evaluation, not another source scan. These are batched offline measurements, not per-request latency. A deployed warning would need the corresponding source support/index or exact scan; substituting approximate distance needs its own qualification. RAM serialization timings from the native baseline do not measure disk access or a cold service.','',
        '| Space | Existing full-distance scan wall time (s) | Measured support rows | Evidence |','|---|---:|---:|---|']
    for ds in ['monet','openalex']:
        p=ROOT/'reports'/f'support-distance-{ds}-v1.json'
        if p.exists():
            d=read(p);lines.append(f"| {ds} | {d['elapsed_seconds']:.1f} | {d['source_rows']:,} | [Scan, witnesses and dependencies]({p}) |")
    lines+=['','[Measured CPU, conservative charges and inherited dependencies](resource-accounting.md). No full-service cost or successful fallback claim follows from a better risk ranking.','',
        '## Exact cell results','']+[f"- [{r['dataset']} / {r['training_n']//1000000}M / width{r['width']}]({p}) (gsv)" for p,r in reports]
    (DOCS/'support-reliability-report.md').write_text('\n'.join(lines)+'\n')
    with (DOCS/'report.md').open('a') as f:f.write('\n[Exact support-distance failure warnings](support-reliability-report.md) completes a bounded exploratory U7 feature comparison, with source-search costs kept explicit.\n')
    if changed:
        with (DOCS/'journal.md').open('a') as f:
            f.write('\n## '+now()+' — Exact-support reliability continuation\n\n**What did we test?** One exact-distance feature alone and added to the fixed original risk features, across all registered model cells. **What changed?** New calibration-fitted risk curves are available. **How certain?** Development results are exploratory; AUC changes are descriptive and retained-subset family intervals are conditional.\n\n')
            for _,r in changed:
                d=r['results'];old=d['existing_combined']['dev']['zero_recovery_auc'];new=d['combined_plus_support']['dev']['zero_recovery_auc']
                f.write(f"- **Learned:** {r['dataset']}, {r['training_n']//1000000}M / width{r['width']}: dev zero-recovery AUC {number(old)}→{number(new)} when exact support distance is added. All predictors and tradeoffs remain in [the report](support-reliability-report.md).\n")
            f.write('\n**Unanswered:** Whether the warning remains useful at a measured source-search cost, under approximate feature substitution, or after a real fallback. **Distinguishing observation:** Freeze an end-to-end policy with an explicit state/latency budget and assess complete quality and coverage; this diagnostic does not admit that service experiment.\n')
    with (DOCS/f'daily-{now()[:10]}.md').open('a') as f:f.write(f'\nExact support-distance reliability: {len(reports)}/8 cells complete. [Fixed predictors, risk/coverage and source-cost limits](support-reliability-report.md). Development remains exploratory.\n')
    evidence=read(DOCS/'evidence/manifest.json');evidence['exact_support_reliability']=[bind(p) for p,_ in reports];evidence['exact_support_reliability_figures']=figures;write(DOCS/'evidence/manifest.json',evidence)
    write(statep,dict(updated_utc=now(),seen=[str(p) for p,_ in reports],figures=figures))


if __name__=='__main__':refresh()
