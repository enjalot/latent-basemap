"""Nested-reference replication, all budgets, tails, costs and frozen forecasts."""
from .common import *
from . import query_racing_reference_ladder as study
import csv
import io
import numpy as np

LABELS=['B15','B250','B2000','fraction_0.01pct','fraction_0.1pct','fraction_1pct']
DISPLAY=['B15','B250','B2000','FFR 0.01%','FFR 0.1%','FFR 1%']


def run():
    inputs=[bind(study.INTENT),bind(study.QUAL),bind(study.MASTER)];states=[];metrics=[];effects=[];cohorts=[];inverse=[];work=[];costs=[];forecasts=[]
    methods={'four_start':study.parent.BASELINE,**study.METHODS}
    for n in study.COUNTS:
        c=study.case(n);g=read(c['gate']) if c['gate'].exists() else None
        if g:inputs.append(bind(c['gate']));assert g['master']==bind(study.MASTER)
        states.append(dict(reference_count=n,completed_shards=len(list(c['folder'].glob('part-*.json'))),
            assembled=(c['folder']/'placements.json').exists(),gate_complete=g is not None,
            gates=None if g is None else {v['arm']:v['gate_passed'] for v in g['records']}))
        for arm,method in methods.items():
            for view,path in [('global',study.score_path(n,method)),('tile',study.tile_path(n,method))]:
                if not path.exists():continue
                r=read(path);assert r['status']=='complete';inputs.append(bind(path))
                values=np.load(r['arrays']['recall']['path']);labels=np.load(r['arrays']['budget_labels']['path']);np.testing.assert_array_equal(labels,LABELS)
                metrics.append(dict(reference_count=n,source_support_rows=2000000,arm=arm,view=view,score=str(path),
                    **{label:float(values[:,j].mean()) for j,label in enumerate(LABELS)}))
                key=hashlib.sha256(str(path).encode()).hexdigest()[:24];ip=ROOT/'reports/recall-budgets'/key/'summary.json'
                if ip.exists():
                    inv=read(ip);assert inv['status']=='complete' and inv['input']['score']==bind(path);inputs.append(bind(ip))
                    for v in inv['descriptions']:
                        for j,q in enumerate(v['quantile_levels']):
                            inverse.append(dict(reference_count=n,arm=arm,view=view,target=v['target_recall'],quantile=q,
                                attainable_fraction=v['attainable_fraction'],unconditional_budget=v['unconditional_budget_quantiles'][j],
                                unconditional_full_reference_fraction=v['unconditional_fraction_quantiles'][j],report=str(ip)))
            pp=study.placement(n,method)
            if arm=='four_start' or not pp.exists():continue
            p=read(pp);assert p['nested_reference_registration']==bind(study.MASTER);inputs.append(bind(pp))
            work.append(dict(reference_count=n,arm=arm,source_proxy_before=p['source_proxy_before'],source_proxy_after=p['source_proxy_after'],
                mean_sweeps=p['mean_sweeps'],mean_proposals=p['mean_proposals'],cpu_seconds=p['method_cpu_seconds'],
                worker_wall_seconds=p['method_worker_wall_seconds'],request_cpu_median=p['method_cpu_quantiles'][1],
                request_cpu_p95=p['method_cpu_quantiles'][2],assembly_elapsed_seconds=p['elapsed_seconds'],
                timing_scope=p['timing_scope_adapter'],placement=str(pp)))
        for name in ['vs-four-start','vs-uniform6','uniform8-vs-race']:
            path=c['folder']/(name+'.json')
            if not path.exists():continue
            r=read(path);inputs.append(bind(path))
            for v in r['records']:
                for j,label in enumerate(DISPLAY):
                    effects.append(dict(reference_count=n,comparison=name,arm=v['name'],measure=label,
                        difference=v['differences'][j],ci95_low=v['ci95'][j][0],ci95_high=v['ci95'][j][1],report=str(path)))
                if name=='vs-four-start':
                    for cohort in v['cohorts']:
                        for j,label in enumerate(DISPLAY):
                            ci=cohort.get('B15_ci95' if j==0 else 'B2000_ci95' if j==2 else '',[None,None])
                            cohorts.append(dict(reference_count=n,arm=v['name'],field=cohort['field'],value=cohort['value'],
                                queries=cohort['queries'],families=cohort['families'],supported=cohort['supported'],measure=label,
                                difference=cohort['differences'][j],ci95_low=ci[0],ci95_high=ci[1]))
    forecast=read(study.FORECAST) if study.FORECAST.exists() else None
    check=read(study.CHECK) if study.CHECK.exists() else None
    decision=read(study.DECISION) if study.DECISION.exists() else None
    for path in [study.FORECAST,study.CHECK,study.DECISION]:
        if path.exists():inputs.append(bind(path))
    if forecast:
        for value in forecast['records']:
            observed=None if check is None else next(v for v in check['records'] if v['arm']==value['arm'])
            for model in ['linear','power','no_change']:
                pred=value['no_change_prediction'] if model=='no_change' else value['models'][model+'_prediction_bounded']
                raw=pred if model=='no_change' else value['models'][model+'_prediction_unbounded']
                for j,label in enumerate(DISPLAY):
                    err=None if observed is None else observed['errors'][model]
                    forecasts.append(dict(arm=value['arm'],model=model,measure=label,predicted_8m=pred[j],unbounded_prediction=raw[j],
                        observed_8m=None if observed is None else observed['observed_means'][j],
                        observed_minus_predicted=None if err is None else err['observed_minus_predicted'][j],
                        error_ci95_low=None if err is None else err['ci95'][0][j],error_ci95_high=None if err is None else err['ci95'][1][j]))
    for path in sorted((ROOT/'jobs').glob('r30-nested-*/receipt.json')):
        r=read(path);inputs.append(bind(path));costs.append(dict(job=path.parent.name,status=r['status'],wall_seconds=r['wall_seconds'],
            charged_cpu_seconds=r['charged_cpu_seconds'],gpu_stage_seconds=r['gpu_stage_seconds'],receipt=str(path)))
    tables={}
    for label,rows in [('metrics',metrics),('effects',effects),('cohorts',cohorts),('inverse-budgets',inverse),('work',work),('costs',costs),('forecasts',forecasts)]:
        buf=io.StringIO();w=csv.DictWriter(buf,fieldnames=list(dict.fromkeys(k for v in rows for k in v)) or ['status']);w.writeheader();w.writerows(rows)
        p=ROOT/'delivery'/('query-racing-reference-ladder-'+label+'.csv');p.write_text(buf.getvalue());tables[label]=bind(p)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(2,3,figsize=(12,7))
    colors={'four_start':'#777777','uniform6':'#a18045','halving8to4':'#277758','uniform8':'#577eb2'}
    for j,(label,title) in enumerate(zip(LABELS,DISPLAY)):
        ax=axes.ravel()[j]
        for arm,color in colors.items():
            rows=sorted([v for v in metrics if v['view']=='global' and v['arm']==arm],key=lambda v:v['reference_count'])
            if rows:ax.plot([v['reference_count']/1e6 for v in rows],[100*v[label] for v in rows],'o-',color=color,label=arm)
        ax.set(xscale='log',xticks=[1,2,4,8],xticklabels=['1M','2M','4M','8M'],title=title,ylabel='Global recall (%)',xlabel='Fitted nested references')
        ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
        ax.grid(alpha=.15)
    fig.legend(*axes[0,0].get_legend_handles_labels(),loc='upper center',bbox_to_anchor=(.5,.95),ncol=4,frameon=False)
    fig.suptitle('Fixed 2M support and original hierarchy; unchanged query-search allocations',y=.99)
    fig.subplots_adjust(left=.07,right=.985,bottom=.08,top=.83,hspace=.4,wspace=.29);figures=[]
    for ext in ['png','svg']:
        p=ROOT/'delivery'/('query-racing-reference-ladder.'+ext);fig.savefig(p,dpi=160,bbox_inches='tight');figures.append(bind(p))
    plt.close(fig)
    lines=['# Selective query search across nested reference counts','',f'Observed {now()}. This is a scale replication of the unchanged R30 search worker; no new reference fitting or source-vector lookup is introduced.','',
        'The original 2M teacher and its 256-to-512 hierarchy remain fixed while projection references grow through exact 1M, 2M, 4M and 8M prefixes. Each prefix already has its own fitted reference map. This differs from the direct512 matched 2M/4M support experiment and cannot be pooled with it as one scaling axis. Source-neighbor identities can change as the reference prefix grows.','',
        'Uniform6 gives six starts two sweeps each. Halving8to4 gives eight starts one sweep and the best four a second sweep. Uniform8 gives all eight starts both sweeps. Starts, source objectives, tie conventions, owner containment, the original single-start fallback and every numerical worker statement remain unchanged. The same [successive-halving literature connection](https://proceedings.mlr.press/v51/jamieson16.html) applies; no bandit convergence guarantee is transferred.','',
        'The primary halving method must pass the original B15 effect/paired-lower guards, all other five budget lower guards and tile-B15 guard at each of 1M, 2M and 4M. Only then can all three methods advance to 8M. Before any new 8M placement or score, the study freezes all six-budget linear-logN, log-power and no-change forecasts. Existing 8M four-start and base-map results were already public. The new-method scale is prospective; it is not a protected-query or unseen-map evaluation.','',
        '| References | Placement batches | Assembled | Gates |','|---:|---:|---|---|']
    if check:
        selected=next(v for v in check['records'] if v['arm']=='halving8to4');change=selected['four_to_eight_change'];ci=selected['four_to_eight_ci95']
        power=selected['errors']['power'];linear=selected['errors']['linear']
        lines[4:4]=[f"At8M references, halving reaches B15={100*selected['observed_means'][0]:.4f}% and FFR1={100*selected['observed_means'][5]:.4f}%. Relative to4M, B15 changes {100*change[0]:+.4f} percentage points (paired95% interval [{100*ci[0][0]:+.4f}, {100*ci[1][0]:+.4f}]); FFR1 changes {100*change[5]:+.4f} points ([{100*ci[0][5]:+.4f}, {100*ci[1][5]:+.4f}]). Larger candidate fractions and fixed candidate counts therefore give different scale conclusions.",'',
            f"The frozen power forecast's observed-minus-predicted error is {100*power['observed_minus_predicted'][0]:+.4f} points for B15 (interval [{100*power['ci95'][0][0]:+.4f}, {100*power['ci95'][1][0]:+.4f}]) and {100*power['observed_minus_predicted'][5]:+.4f} for FFR1 ([{100*power['ci95'][0][5]:+.4f}, {100*power['ci95'][1][5]:+.4f}]). The linear-log-count model also overpredicts FFR1 by {-100*linear['observed_minus_predicted'][5]:.4f} points. The forecasts remain frozen; no replacement model is selected from8M.",'']
    for v in states:
        state='Pending' if v['gates'] is None else '; '.join(k+': '+('pass' if b else 'fail') for k,b in v['gates'].items())
        lines.append(f"| {v['reference_count']:,} | {v['completed_shards']} / 8 | {'Yes' if v['assembled'] else 'No'} | {state} |")
    lines+=['','8M decision: '+('waiting for the three lower-scale results and frozen forecasts.' if decision is None else 'all three unchanged arms admitted.' if decision['extension_admitted'] else 'closed by the lower-scale primary guards.'),'',
        '![All six global recall budgets across nested references](query-racing-reference-ladder.png)','',
        'Only completed observations are drawn. The existing four-start control is visible at 8M before any new search result. Lines join observations; they do not establish a universal law.','',
        '| References | Method | B15 | B250 | B2000 | FFR 0.01% | FFR 0.1% | FFR 1% |','|---:|---|---:|---:|---:|---:|---:|---:|']
    for v in metrics:
        if v['view']=='global':lines.append(f"| {v['reference_count']:,} | {v['arm']} | "+' | '.join(f'{100*v[k]:.4f}%' for k in LABELS)+' |')
    lines+=['','The owner-window scores retain the full reference population as the fractional-budget denominator. Loading and reference density/shape/tissue stay unchanged within each prefix. Cross-prefix reference-density and radius diagnostics remain in the [original radius audit](nested-neighbor-radius-audit-v3.md). Query-only recall gains do not imply better reference geometry.','',
        'The inverse-budget export preserves unreachable targets and unconditional 5th/50th/90th/95th percentiles at 25%, 50%, 75% and 90% recall. It reads the existing qualified rank-inversion audit; candidate budgets are distinct from loading, index work and latency. Cohort exports retain every available comparison and mark groups too small for the original interval policy.','',
        '| References | Method | Search CPU seconds | p95 request CPU seconds | Mean sweeps | Mean proposals |','|---:|---|---:|---:|---:|---:|']
    for v in work:lines.append(f"| {v['reference_count']:,} | {v['arm']} | {v['cpu_seconds']:.3f} | {v['request_cpu_p95']:.5f} | {v['mean_sweeps']:.2f} | {v['mean_proposals']:.2f} |")
    lines+=['','Per-method timers cover the same independent query worker and rotate execution order by query row. They exclude reused source lookup and preparation. Each map runs in eight 512-query batches; the placement JSON elapsed field measures assembly only. Complete scheduler costs include batch preparation, replays and evaluation and are exported separately. No inherited four-start timer is mixed into the new-worker comparison.','',
        f"Completed incremental jobs account for {sum(v['charged_cpu_seconds'] for v in costs)/3600:.4f} charged CPU core-hours and {sum(v['gpu_stage_seconds'] for v in costs)/3600:.4f} GPU stage-hours.",'',
        'Forecast state: '+('not yet frozen; lower-scale outcomes are incomplete.' if forecast is None else 'frozen; new8M errors are unobserved.' if check is None else 'frozen predictions and paired8M errors are available for every method and budget.'),'',
        'The fitted models have only three lower scales. Their paired query-family intervals omit model-form, seed and adaptive-selection uncertainty; bounded predictions and their unbounded originals are retained. No model is selected after looking at8M. Every gate and failed comparison remains in the tables.','',
        '[All metrics](query-racing-reference-ladder-metrics.csv) · [Paired effects](query-racing-reference-ladder-effects.csv) · [Cohorts](query-racing-reference-ladder-cohorts.csv) · [Inverse budgets](query-racing-reference-ladder-inverse-budgets.csv) · [Method work](query-racing-reference-ladder-work.csv) · [Charged jobs](query-racing-reference-ladder-costs.csv) · [Forecasts and errors](query-racing-reference-ladder-forecasts.csv)','',
        '[Intent](../registrations/query-racing-nested-reference-intent-v1.json) · [Qualification](../reports/query-racing-reference-ladder-qualification-v1.json) · [Admission](../registrations/query-racing-reference-ladder-v1.json) · [Matched support experiment](query-racing.md)','']
    doc=ROOT/'delivery/query-racing-reference-ladder.md';doc.write_text('\n'.join(lines))
    write(ROOT/'reports/query-racing-reference-ladder-delivery-latest.json',dict(status='complete',source=bind(__file__),inputs=inputs,
        states=states,metric_rows=len(metrics),inverse_rows=len(inverse),forecast_records=len(forecasts),tables=tables,figures=figures,document=bind(doc),observed_utc=now()))
    print('Nested R30 delivery:',len(metrics),'metric rows;',len(inverse),'inverse-budget records; gates',sum(v['gate_complete'] for v in states),'of4.',flush=True)


if __name__=='__main__':run()
