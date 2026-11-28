"""Report fixed head-disagreement warnings and their regional calibration."""
from .common import *
import csv
import numpy as np

KEYS=['existing_combined','disagreement_only','combined_plus_disagreement','existing_exact_support']
LABELS=['Original combined','Disagreement only','Combined + disagreement','Combined + exact support']


def plots(records,ds):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size':9,'svg.fonttype':'none'})
    fig,axes=plt.subplots(2,2,figsize=(10,8),constrained_layout=True)
    for ax,(p,r) in zip(axes.ravel(),sorted(records,key=lambda v:(v[1]['training_n'],v[1]['width']))):
        for key,label in zip(KEYS,LABELS):
            bins=r['calibration'][key]['groups']['dev']['prediction_bins'];rows=[v for v in bins.values() if v['queries']]
            ax.plot([v['mean_prediction'] for v in rows],[v['mean_target'] for v in rows],marker='o',label=label)
        lo,hi=ax.get_xlim();yl,yh=ax.get_ylim();lo=min(lo,yl);hi=max(hi,yh)
        ax.plot([lo,hi],[lo,hi],color='black',ls='--',lw=.7);ax.set_xlim(lo,hi);ax.set_ylim(lo,hi)
        ax.set_xlabel('Mean predicted 1 − B15');ax.set_ylabel('Mean observed 1 − B15');ax.grid(alpha=.2)
        ax.set_title(f"{r['training_n']//1000000}M support / width {r['width']}");ax.legend(fontsize=7)
    for ax in axes.ravel()[len(records):]:ax.set_visible(False)
    fig.suptitle(ds.title()+': warning calibration on development queries\nPrediction bins fixed from calibration-fit predictions; unequal bin counts retained in CSV')
    path=DOCS/'figures'/f'disagreement-calibration-{ds}.svg';fig.savefig(path);plt.close(fig);return bind(path)


def refresh():
    reports=[(p,read(p)) for p in sorted((ROOT/'reports').glob('disagreement-reliability-*-v1.json')) if read(p).get('status')=='complete']
    sp=ROOT/'disagreement-report-state.json';previous=read(sp) if sp.exists() else {};seen=previous.get('seen',[])
    new=[(p,r) for p,r in reports if str(p) not in seen];figures=dict(previous.get('figures',{}));csvrows=[]
    for ds in sorted(set(r['dataset'] for p,r in new)):figures[ds]=plots([(p,r) for p,r in reports if r['dataset']==ds],ds)
    lines=['# Can disagreement between maps warn about unreliable queries?','',f'Updated {now()}. [Campaign](README.md) · [Exact support warning](support-reliability-report.md) · [Approximate source lookup](approx-support-report.md)','',
        f'**{len(reports)}/8 fixed cells complete.** Each full-horizon small or medium model uses the other width at the same support as its peer. Every cell in both spaces is reported. This exploratory continuation follows exposed development results; it is not confirmation.','',
        'The feature is one minus the overlap fraction of the two saved map top-15 lists, using their original exact map distances and stable-ID cutoff-tie selection. It measures disagreement between two operational candidate lists. Both a shared failure and a harmless geometric rearrangement can weaken its predictive value.','',
        'Disagreement alone and the original four features plus disagreement use the original fixed Ridge(alpha=1) recipe: standardize and fit on 512 calibration queries, check on the next 512, evaluate on 4,096 development queries. The original combined and exact-support predictors are reused unchanged and must reproduce their earlier profiles. There is no head-pair, feature-subset or threshold tuning.','',
        '## Warning ordering and retained-query utility','',
        'AUC below predicts whether B15 recovery is zero. These are descriptive point estimates, without AUC differences, calibration-fit or neural-fit uncertainty. AUC is distinct from prediction calibration and from practical fallback quality.','',
        '| Space | Support / width | Original AUC | Disagreement only | Combined + disagreement | Combined + exact support |','|---|---|---:|---:|---:|---:|']
    def f(v):return 'undefined' if v is None else f'{v:.4f}'
    for p,r in reports:
        lines.append(f"| {r['dataset']} | {r['training_n']//1000000}M / {r['width']} | "+' | '.join(f(r['results'][k]['dev']['zero_recovery_auc']) for k in KEYS)+' |')
    if not reports:lines+=['| Pending CPU analyses | — | — | — | — | — |']
    lines+=['','| Space | Support / width | Original / disagreement-only / combined+disagreement / exact-support B15 at 50% retention (%) | Same order: zero-B15 fractions (%) |','|---|---|---|---|']
    for p,r in reports:
        half=[next(v for v in r['results'][k]['dev']['risk_coverage'] if v['requested_coverage']==.5)['profile'] for k in KEYS]
        lines.append(f"| {r['dataset']} | {r['training_n']//1000000}M / {r['width']} | "+' / '.join(f"{100*v['budgets']['B15']['mean_recall']:.3f}" for v in half)+' | '+' / '.join(f"{100*v['zero_recovery_fraction'][0]:.2f}" for v in half)+' |')
    lines+=['','All six retained-query coverages retain six-budget recovery, lower tails, zero fractions, eligible/excluded coverage, source-distance excess and inverse-budget distributions. Each retained subset has conditional family intervals; subsets selected by different predictors are not a paired conditional-mean comparison. The 50% row is a fixed registered coverage, not a selected operating threshold.','',
        '## Calibration by prediction and source region','',
        'The regression target is **1 minus B15 recovery**, not a probability of zero recovery. Predictions remain unclipped. Five prediction-bin boundaries are frozen from the calibration-fit predictions. The 64 source regions were defined from source calibration vectors alone. Neither development bins nor regional outcomes are used to recalibrate a predictor.','',
        '| Space | Support / width | Predictor | Dev mean prediction / target | Signed bias (percentage points; conditional 95% interval) | MAE | Regions with ≥30 queries / covered dev queries |','|---|---|---|---|---|---:|---|']
    for p,r in reports:
        for key,label in zip(KEYS,LABELS):
            c=r['calibration'][key]['groups']['dev'];v=c['overall'];bias=v['signed_bias'];ci=bias['ci95_percentile'];qualified=[z for z in c['source_regions'].values() if z['interval_reported']]
            lines.append(f"| {r['dataset']} | {r['training_n']//1000000}M / {r['width']} | {label} | {v['mean_prediction']:.4f} / {v['mean_target']:.4f} | {100*bias['mean']:+.3f} [{100*ci[0]:+.3f}, {100*ci[1]:+.3f}] | {v['mae']:.4f} | {len(qualified)}/64 / {sum(z['queries'] for z in qualified)} |")
            for group,c in r['calibration'][key]['groups'].items():
                for kind,items in [('overall',{'all':c['overall']}),('prediction_bin',c['prediction_bins']),('source_region',c['source_regions'])]:
                    for label,v in items.items():
                        b=v.get('signed_bias',{});ci=b.get('ci95_percentile',[None,None])
                        csvrows.append(dict(dataset=r['dataset'],training_n=r['training_n'],width=r['width'],predictor=key,query_role=group,partition=kind,group=label,queries=v['queries'],interval_reported=v['interval_reported'],
                            mean_prediction=v.get('mean_prediction'),mean_target=v.get('mean_target'),mae=v.get('mae'),outside_unit_interval_fraction=v.get('outside_unit_interval_fraction'),signed_bias=b.get('mean'),ci95_low=ci[0],ci95_high=ci[1],source_report=str(p)))
    for ds in figures:lines+=['',f'![{ds} fixed prediction-bin calibration](figures/disagreement-calibration-{ds}.svg)']
    cp=DOCS/'disagreement-calibration.csv'
    if csvrows:
        with cp.open('w',newline='') as out:
            w=csv.DictWriter(out,fieldnames=list(csvrows[0]));w.writeheader();w.writerows(csvrows)
        lines+=['','[Every calibration-check and development bin/region](disagreement-calibration.csv) retains counts, mean prediction and target, MAE, out-of-range fractions and signed-bias intervals where at least 30 queries are available. Empty/small groups remain explicit.']
    lines+=['','Intervals condition on fixed models, predictors and group assignments. They exclude fit, calibration-fit, reference-draw and simultaneous uncertainty. Regional calibration is descriptive under the observed population; it does not establish reliability under shift.','',
        '## Cost and decision scope','',
        'The analysis reuses saved profiles, requiring no additional GPU inference or source lookup. Future operation needs two models and two map searches. Each artifact lists both serialized model sizes, two FP32 1M coordinate tables and one shared stable-ID table; this known-state subtotal excludes the two serving indexes, preprocessing and runtime overhead. Separate warm model timings do not establish joint per-query latency.','',
        'Validity checks align common targets, query/family identities, unique candidate lists, source regions and unchanged baseline profiles. Mechanism evidence concerns predictive information in disagreement. Utility requires considering both retained-query quality and extra dependencies. Actual fallback, shifted calibration and cold serving remain unmeasured. **Promotion is not assessed.**','']
    for p,r in reports:lines.append(f'- [{p.stem}]({p}) (gsv): fixed predictors, per-query arrays, full profiles, calibration partitions and costs.')
    (DOCS/'disagreement-report.md').write_text('\n'.join(lines)+'\n')
    with (DOCS/'report.md').open('a') as out:out.write('\n[Head disagreement and regional warning calibration](disagreement-report.md) tests the planned two-map indicator with fixed predictors and all cells retained.\n')
    if new:
        with (DOCS/'journal.md').open('a') as out:
            out.write('\n## '+now()+' — Head disagreement and warning calibration\n\n**What did we test?** Whether a fixed peer-map top-15 disagreement feature adds failure information, with regional calibration of all fixed predictors. **What changed and what did we learn?**\n\n')
            for p,r in new:
                vals=[r['results'][k]['dev']['zero_recovery_auc'] for k in KEYS]
                out.write(f"- {r['dataset']} / {r['training_n']//1000000}M / width{r['width']}: zero-recovery AUC original / disagreement-only / augmented / exact-support = "+' / '.join(f(v) for v in vals)+'. Full retained-query and regional profiles remain linked.\n')
            out.write('\n**How certain?** Fixed-fit AUC points are descriptive; conditional family intervals cover quality and signed bias, without fit or simultaneous uncertainty. **Unanswered:** Joint serving cost, shifted calibration and actual fallback. **Distinguishing observation:** A measured costed routing policy or a newly frozen shifted population could test whether this information makes a useful operational warning.\n')
    manifest=read(DOCS/'evidence/manifest.json');manifest['disagreement_reliability']=[bind(p) for p,r in reports];manifest['disagreement_figures']=figures
    if csvrows:manifest['disagreement_calibration_table']=bind(cp)
    write(DOCS/'evidence/manifest.json',manifest);write(sp,dict(updated_utc=now(),seen=[str(p) for p,r in reports],figures=figures))


if __name__=='__main__':refresh()
