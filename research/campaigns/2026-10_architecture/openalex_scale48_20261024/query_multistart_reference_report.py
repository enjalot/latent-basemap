"""Keep the matched-reference R19 ladder separate from its heldout1M screen."""
from .common import *
from . import query_multistart_reference_ladder as experiment
import csv
import io
import numpy as np


def run():
    reg=read(experiment.REG);inputs=[bind(experiment.REG)];rows=[];effects=[];states=[];forecasts=[];costs=[]
    prediction=read(experiment.FORECAST) if experiment.FORECAST.exists() else None
    if prediction:inputs.append(bind(experiment.FORECAST))
    check_path=experiment.BASE/'prospective8m-check.json';check=read(check_path) if check_path.exists() else None
    if check:inputs.append(bind(check_path))
    for n in experiment.COUNTS:
        c=experiment.case(n)
        gp=experiment.original.paths(4000000)[3] if n==4000000 else c['gate']
        g=read(gp) if gp.exists() else None
        states.append(dict(reference_rows=n,fit=c['fit'],gate_complete=g is not None,
            gate_passed=None if g is None else g.get('gate_passed',g.get('four_million_replication_gate'))))
        if g:
            inputs.append(bind(gp));record=g['primary_global']
            for label,delta,ci in zip(['B15','B250','B2000','FFR 0.01%','FFR 0.1%','FFR 1%'],record['differences'],record['ci95']):
                effects.append(dict(reference_rows=n,metric=label,difference=delta,ci95_low=ci[0],ci95_high=ci[1],gate_report=str(gp)))
        for method in [experiment.original.BASELINE,*experiment.original.METHODS]:
            p=experiment.score_path(n,method)
            if not p.exists():continue
            r=read(p);assert r['reference_count']==n and r['identity']['fit']==bind(c['fit']);inputs.append(bind(p))
            if n==8000000 and method in experiment.original.METHODS:
                assert prediction and prediction['extension_admitted'] and r['completed_utc']>prediction['completed_utc']
            labels=np.load(r['arrays']['budget_labels']['path'])
            row=dict(reference_rows=n,source_support_rows=2000000,reference_role='proj_8m',method=method,score=str(p))
            row.update({str(k):float(v) for k,v in zip(labels,r['global_recall'])});rows.append(row)
    if prediction:
        for r in prediction['records']:
            observed=next((v for v in check['records'] if v['method']==r['method']),None) if check else None
            for model in ['linear','power','no_change']:
                value=r['no_change_prediction'] if model=='no_change' else r['models'][model+'_prediction_bounded']
                interval=r['no_change_ci95'] if model=='no_change' else r['bootstrap_ci95'][model+'_prediction_bounded']
                for j,label in enumerate(prediction['budget_labels']):
                    forecasts.append(dict(method=r['method'],model=model,budget=label,prediction=value[j],
                        prediction_ci95_low=interval[0][j],prediction_ci95_high=interval[1][j],
                        observed=None if observed is None else observed['observed_means'][j],
                        observed_minus_predicted=None if observed is None else observed['errors'][model]['observed_minus_predicted'][j],
                        error_ci95_low=None if observed is None else observed['errors'][model]['ci95'][0][j],
                        error_ci95_high=None if observed is None else observed['errors'][model]['ci95'][1][j]))
    for p in (ROOT/'jobs').glob('r19-ladder-*/receipt.json'):
        r=read(p);costs.append(dict(id=p.parent.name,status=r['status'],wall_seconds=r['wall_seconds'],
            charged_cpu_seconds=r['charged_cpu_seconds'],gpu_stage_seconds=r['gpu_stage_seconds'],receipt=str(p)))
    tables={}
    for key,data in [('metrics',rows),('effects',effects),('forecasts',forecasts),('costs',costs)]:
        buffer=io.StringIO();fields=list(dict.fromkeys(k for row in data for k in row)) or ['status']
        w=csv.DictWriter(buffer,fieldnames=fields);w.writeheader();w.writerows(data)
        p=ROOT/'delivery'/('query-multistart-reference-'+key+'.csv');p.write_text(buffer.getvalue());tables[key]=bind(p)
    lines=['# Four-start insertion across one reference population','',
        'This scale replication holds the original 2M source teacher, nested 256-to-512 owners and 4,096 public query identities fixed. '
        'It uses 1M/2M/4M/8M prefixes of the same projection-reference population. The original successful 1M heldout-reference screen belongs to a different population and is excluded from this curve. All reference maps are reused unchanged.', '',
        'The existing 4M four-start result is reused. Missing 1M/2M projection comparisons run both line-search and multi-start checkpoints. '
        'The two new primary gates must pass the unchanged R19 thresholds before an 8M multi-start extension is admitted. '
        'Every initial result remains reported. This extends the existing farthest-first multi-start method; no new fitting rule or parameter is selected.', '',
        '| Projection references | Query rule | B15 | B250 | B2000 | FFR 0.01% | FFR 0.1% | FFR 1% |',
        '|---:|---|---:|---:|---:|---:|---:|---:|']
    labels=['B15','B250','B2000','fraction_0.01pct','fraction_0.1pct','fraction_1pct']
    for r in sorted(rows,key=lambda r:(r['reference_rows'],r['method'])):
        lines.append(f"| {r['reference_rows']:,} | {r['method']} | "+' | '.join(f'{100*r[k]:.4f}%' for k in labels)+' |')
    lines+=['','| Projection references | Primary gate |','|---:|---|']
    for r in states:lines.append(f"| {r['reference_rows']:,} | "+('Pending' if r['gate_passed'] is None else 'Pass' if r['gate_passed'] else 'Fail')+' |')
    if prediction:
        lines+=['','The 8M predictions are frozen. Conditional extension: '+('admitted.' if prediction['extension_admitted'] else 'closed by the initial gates.'), '',
            '| Four-start B15 model | 8M prediction | Prediction interval | Observed 8M |', '|---|---:|---|---:|']
        for r in forecasts:
            if r['method']!=experiment.original.PRIMARY or r['budget']!='B15':continue
            observed='Pending' if r['observed'] is None else f"{100*r['observed']:.4f}%"
            lines.append(f"| {r['model']} | {100*r['prediction']:.4f}% | [{100*r['prediction_ci95_low']:.4f}%, {100*r['prediction_ci95_high']:.4f}%] | {observed} |")
    else:lines+=['','The 8M forecast awaits the two lower-prefix comparisons. No new 8M multi-start placement or score is registered yet.']
    plots=[]
    if sum(r['method']==experiment.original.PRIMARY for r in rows)>=3:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        fig,axes=plt.subplots(2,3,figsize=(12,6.5),constrained_layout=True)
        for ax,key,title in zip(axes.flat,labels,['B15','B250','B2000','FFR 0.01%','FFR 0.1%','FFR 1%']):
            for method,label,color in zip([experiment.original.BASELINE,*experiment.original.METHODS],
                    ['Two sweeps','Two starts','Four starts'],['#737373','#dd8a16','#1f77b4']):
                lookup={r['reference_rows']:r[key] for r in rows if r['method']==method}
                ax.plot([1,2,4,8],[100*lookup.get(n,np.nan) for n in experiment.COUNTS],'o-',label=label,color=color)
            ax.set_xscale('log',base=2);ax.set_xticks([1,2,4,8],['1M','2M','4M','8M']);ax.set_xlim(.9,8.9)
            ax.set_title(title);ax.set_ylabel('Recall (%)');ax.grid(alpha=.2)
        handles,legend=axes[0,0].get_legend_handles_labels();fig.legend(handles,legend,loc='outside upper center',ncol=3,frameon=False)
        for suffix in ['png','svg']:
            p=ROOT/'delivery'/('query-multistart-reference-scaling.'+suffix);fig.savefig(p,dpi=160);plots.append(bind(p))
        plt.close(fig)
        lines+=['','![Matched projection-reference recall curves](query-multistart-reference-scaling.png)']
    if check:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        fig,axes=plt.subplots(1,2,figsize=(12,5),constrained_layout=True)
        for ax,method,title in zip(axes,experiment.original.METHODS,['Two starts','Four starts']):
            for offset,model,label,color in [(-.22,'linear','Linear in log₂ N','#1f77b4'),
                    (0.,'power','Power','#dd8a16'),(.22,'no_change','No change from 4M','#737373')]:
                selected=[next(r for r in forecasts if r['method']==method and r['model']==model and r['budget']==k) for k in labels]
                values=np.asarray([r['observed_minus_predicted'] for r in selected])*100
                lower=np.asarray([r['error_ci95_low'] for r in selected])*100
                upper=np.asarray([r['error_ci95_high'] for r in selected])*100
                # Plot endpoints directly: percentile intervals need not straddle the estimate.
                x=np.arange(6)+offset
                ax.vlines(x,lower,upper,color=color,linewidth=1.4)
                ax.scatter(x,values,s=28,label=label,color=color,zorder=3)
            ax.axhline(0,color='black',linewidth=.8);ax.set_title(title)
            ax.set_xticks(range(6),['B15','B250','B2000','FFR\n0.01%','FFR\n0.1%','FFR\n1%'])
            ax.set_ylabel('Observed 8M minus frozen prediction (pp)');ax.grid(axis='y',alpha=.2)
        handles,legend=axes[0].get_legend_handles_labels();fig.legend(handles,legend,loc='outside upper center',ncol=3,frameon=False)
        for suffix in ['png','svg']:
            p=ROOT/'delivery'/('query-multistart-reference-forecast-errors.'+suffix);fig.savefig(p,dpi=160);plots.append(bind(p))
        plt.close(fig)
        lines+=['','![All six prospective forecast errors](query-multistart-reference-forecast-errors.png)','',
            'Dots are observed-minus-predicted errors; bars are the paired pointwise 95% error intervals. '
            'A successful B15 prediction does not imply that the same model captures broader retrieval. '
            'The no-change description predicts the 4M value, so its errors also show the observed 4M-to-8M changes.']
    lines+=['','The forecast uses the registered linear-log-size, power and no-change descriptions on 1M/2M/4M means. '
        'Bounded and unbounded predictions, residuals, all six budgets and both multi-start checkpoints remain in the machine-readable record. '
        'Paired identity-family draws preserve covariance across scales. These are public-development intervals; they exclude optimizer seeds, adaptive-selection and model-form uncertainty.', '',
        'The new 8M query-placement outcomes are prospective relative to the frozen predictions. The 8M reference fit, base query rules and density results were already public. '
        'This is neither a protected-query holdout nor an unseen map. Larger reference populations also change source neighborhoods and fractional candidate budgets.', '',
        f"Completed extension work currently totals {sum(r['charged_cpu_seconds'] for r in costs)/3600:.4f} charged CPU core-hours and "
        f"{sum(r['gpu_stage_seconds'] for r in costs)/3600:.4f} GPU-stage hours. Existing parent maps, source anchors and 4M results retain their prior costs. These sums are not end-to-end query latency.", '',
        '[All retrieval metrics](query-multistart-reference-metrics.csv) · [Paired effects](query-multistart-reference-effects.csv) · '
        '[Forecasts and errors](query-multistart-reference-forecasts.csv) · [Extension costs](query-multistart-reference-costs.csv) · '
        '[Original heldout-to-projection transfer](round19-query-multistart.md) · [Metric definitions](metric-card.md)','']
    doc=ROOT/'delivery/query-multistart-reference-scaling.md';doc.write_text('\n'.join(lines))
    for r in states:r['fit']=str(r['fit'])
    stamp=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ');out=ROOT/'reports/query-multistart-reference-deliveries'/(stamp+'.json')
    immutable(out,dict(status='complete',registration=bind(experiment.REG),source=bind(Path(__file__)),inputs=inputs,
        states=states,metrics=rows,effects=effects,forecasts=forecasts,costs=costs,plots=plots,document=bind(doc),csv=tables,observed_utc=now()))
    write(ROOT/'reports/query-multistart-reference-delivery-latest.json',dict(report=bind(out),document=bind(doc),csv=tables))
    print('R19 nested reference delivery:',len(rows),'completed query conditions;',len(forecasts),'forecast cells.',flush=True)


if __name__=='__main__':run()
