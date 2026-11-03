"""Read-only 2M-to-4M metric changes and frozen support-forecast errors."""
from .common import *
from .canonical_scaling_report import NAMES, LABELS, COLORS
import csv
import io
import numpy as np


def table(path,rows):
    buf=io.StringIO();w=csv.DictWriter(buf,fieldnames=list(dict.fromkeys(k for row in rows for k in row)))
    w.writeheader();w.writerows(rows);path.write_text(buf.getvalue());return bind(path)


def plot(rows):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    plt.rcParams.update({'font.size':8,'axes.spines.top':False,'axes.spines.right':False,'svg.fonttype':'none'})
    measures=[('B15_change','B15 change (pp)',100,False),('FFR_0.1pct_change','FFR 0.1% change (pp)',100,False),
        ('density_spearman_change','Density correlation change',1,False),('broad_distance_spearman_change','Broad-distance correlation change',1,False),
        ('recall50_budget_p50_ratio','Median candidate-budget ratio',1,True),('recall50_budget_p95_ratio','95th-percentile budget ratio',1,True)]
    fig,axes=plt.subplots(1,6,figsize=(17,10),sharey=True)
    for ax,(field,label,mult,ratio) in zip(axes,measures):
        for index,row in enumerate(rows):
            value=row.get(field)
            if value is None:continue
            color=COLORS.get(row['method'],'#777777');interval=None
            if field in ['B15_change','FFR_0.1pct_change'] and row.get(field+'_ci_low') is not None:
                low=row[field+'_ci_low'];high=row[field+'_ci_high']
                ax.plot([mult*low,mult*high],[index,index],color=color,linewidth=1)
            ax.plot(mult*value,index,'o',markersize=3.8,color=color,
                markerfacecolor=color if row['paired_review_complete'] else 'white')
        ax.axvline(1 if ratio else 0,color='.65',linewidth=.8,linestyle='--')
        ax.grid(axis='x',alpha=.13);ax.set_xlabel(label)
        if ratio:ax.set_xscale('log')
        ax.set_title('Lower requires fewer candidates' if ratio else 'Positive means the metric rises',fontsize=8)
    axes[0].set_yticks(range(len(rows)),[NAMES[r['dataset']]+' / '+r['method'] for r in rows]);axes[0].invert_yaxis()
    for index in range(1,len(rows)):
        if rows[index]['dataset']!=rows[index-1]['dataset']:
            for ax in axes:ax.axhline(index-.5,color='.9',linewidth=.7)
    handles=[Line2D([0],[0],marker='o',color=color,label=method,linestyle='None') for method,color in COLORS.items()]
    handles.append(Line2D([0],[0],marker='o',color='.45',label='OpenAlex 3D',linestyle='None'))
    fig.legend(handles=handles,loc='upper center',ncol=4,bbox_to_anchor=(.55,.955),frameon=False)
    fig.suptitle('Doubling canonical training support: 2M → 4M, fixed 1M heldout references',fontsize=14,y=.995)
    fig.text(.17,.025,'All 26 conditions retained; 4,096 fixed public queries per dataset. Retrieval whiskers are pointwise paired query-family 95% intervals.\n'
        'Density, broad geometry and budget ratios are descriptive point estimates. All 26 condition reviews and paired checks are complete.\n'
        'Candidate budgets are exact rank requirements, not loaded tile counts or latency. Different panels use different units; no composite score.',fontsize=9,color='.3')
    fig.subplots_adjust(left=.17,right=.99,top=.90,bottom=.13,wspace=.32)
    result={}
    for extension in ['png','svg']:
        path=ROOT/'delivery'/('canonical-2m-to-4m-tradeoffs.'+extension);fig.savefig(path,dpi=160,bbox_inches='tight');result[extension]=bind(path)
    plt.close(fig);return result


def run():
    latest=read(ROOT/'reports/canonical-scaling-delivery-latest.json');source=read(latest['report']['path'])
    assert bind(latest['report']['path'])==latest['report'];cells={(r['dataset'],r['method'],r['training_rows']):r for r in source['rows']}
    rows=[];inputs=[latest['report']]
    scalar=['B15_zero_fraction','density_spearman','density_log_pearson','broad_triplet_agreement','broad_triplet_margin_1pct','broad_distance_spearman',
        'B15_region_agreement_ratio_256','B15_region_agreement_ratio_1024','recall50_attainable_fraction']
    ratios=['recall50_budget_p50','recall50_budget_p95','fit_seconds','positive_activations_per_point','negative_attempts_per_point','neural_positive_pairs_per_point']
    for after in source['rows']:
        if after['training_rows']!=4000000:continue
        ds,method=after['dataset'],after['method'];before=cells[(ds,method,2000000)]
        row=dict(dataset=ds,method=method,reference_rows=1000000,query_rows=4096,paired_review_complete=False)
        for field in [*LABELS,*scalar,*ratios]:
            a=before.get(field);b=after.get(field);row[field+'_2m']=a;row[field+'_4m']=b
            if field in ratios:row[field+'_ratio']=None if a is None or b is None or a==0 else b/a
            else:row[field+'_change']=None if a is None or b is None else b-a
        check=ROOT/'reports/benchmark-support-scaling'/(ds+'-'+method+'.json')
        if check.exists():
            paired=read(check);assert paired['status']=='complete' and paired['exact_source_truth_identical_across_scales']
            assert paired['scales'][-2:]==[2000000,4000000]
            assert bind(paired['four_million_review']['path'])==paired['four_million_review']
            assert read(paired['four_million_review']['path'])['status']=='passed'
            for j,field in enumerate(LABELS):
                np.testing.assert_allclose([before[field],after[field]],[paired['means'][-2][j],paired['means'][-1][j]],rtol=0,atol=2e-15)
                row[field+'_change_ci_low']=paired['paired_ci95'][0][j];row[field+'_change_ci_high']=paired['paired_ci95'][1][j]
            row['paired_review_complete']=True;inputs.append(bind(check))
        rows.append(row)
    assert len(rows)==26
    csv_path=ROOT/'delivery/canonical-2m-to-4m-tradeoffs.csv';csv_binding=table(csv_path,rows);images=plot(rows)
    registration=ROOT/'registrations/benchmark-bounded-odds-forecast-v1.json';reg=read(registration)
    forecasts=[]
    for item in reg['records']:
        p=ROOT/'reports/benchmark-bounded-odds-checks'/(item['dataset']+'-'+item['method']+'.json')
        if not p.exists():continue
        result=read(p);assert result['status']=='complete' and result['registration']==bind(registration)
        assert bind(item['historical_forecast']['path'])==item['historical_forecast'];old=read(item['historical_forecast']['path']);inputs.append(bind(p))
        for j,budget in enumerate(item['budget_labels']):
            observed=result['records'][j]['observed']
            for model in ['linear','power','unchanged','bounded_odds']:
                prediction=item['prediction'][j] if model=='bounded_odds' else old['models'][model+'_prediction_bounded'][j]
                forecasts.append(dict(dataset=item['dataset'],method=item['method'],budget=budget,model=model,
                    common_prospective=bool(item['prospective'] and old['prospective']),prediction=prediction,observed=observed,
                    observed_minus_predicted=observed-prediction,absolute_error=abs(observed-prediction)))
    fc=ROOT/'delivery/canonical-support-forecast-errors.csv';forecast_binding=table(fc,forecasts)
    aggregate=[]
    for budget in reg['records'][0]['budget_labels']:
        for model in ['linear','power','unchanged','bounded_odds']:
            selected=[r for r in forecasts if r['common_prospective'] and r['budget']==budget and r['model']==model]
            errors=np.asarray([r['absolute_error'] for r in selected]);signed=np.asarray([r['observed_minus_predicted'] for r in selected])
            aggregate.append(dict(budget=budget,model=model,common_prospective_conditions=len(selected),
                mean_absolute_error=None if not len(errors) else float(errors.mean()),median_absolute_error=None if not len(errors) else float(np.median(errors)),
                maximum_absolute_error=None if not len(errors) else float(errors.max()),mean_observed_minus_predicted=None if not len(errors) else float(signed.mean())))
    ag=ROOT/'delivery/canonical-support-forecast-errors-summary.csv';aggregate_binding=table(ag,aggregate)
    complete=sum(r['paired_review_complete'] for r in rows)
    lines=['# What changes when canonical training grows from 2M to 4M?','',
        f'Observed {now()}: {complete}/26 complete condition reviews and paired support comparisons. Every comparison keeps the same 1M heldout references and 4,096 public query identities within its dataset. These are canonical maps; reference-refitted tile results remain separate. Wikipedia retains its registered four-panel scope; the other conditions have six panels.','',
        '![Changes across retrieval, density, geometry and candidate-budget tails](canonical-2m-to-4m-tradeoffs.png)','',
        'Each metric answers a different question. B15 tests very local ordering; FFR tests a population-scaled candidate budget. Density correlations compare local source/map concentrations. Broad-distance agreement probes larger-scale geometry. Inverse budgets expose difficult-query tails. Source-region ratios compare label agreement with source-space agreement; a ratio above one can reflect excess separation. No metric is converted into a composite score.','',
        '| Method | Reviewed conditions | B15 paired lower bound > 0 | B15 paired upper bound < 0 | FFR 0.1% lower bound > 0 | FFR 0.1% upper bound < 0 |','|---|---:|---:|---:|---:|---:|']
    for method in ['N2','U2-d','U2-n60','N3','U3-d']:
        selected=[r for r in rows if r['method']==method and r['paired_review_complete']]
        counts=[sum(r[field+'_change_ci_'+side]>0 if side=='low' else r[field+'_change_ci_'+side]<0 for r in selected)
            for field,side in [('B15','low'),('B15','high'),('FFR_0.1pct','low'),('FFR_0.1pct','high')]]
        lines.append('| '+method+' | '+str(len(selected))+' | '+' | '.join(str(v) for v in counts)+' |')
    lines+=['','These are descriptive counts of pointwise intervals, with no multiplicity correction or assumption that datasets/methods are independent. Query-family uncertainty does not include optimizer seeds. Density and geometry changes have no newly estimated uncertainty in this report. The CSV retains all six retrieval budgets, zero-recall fractions, both source-region vocabularies, median/tail budget ratios and recorded fit/exposure ratios. Recorded fit-duration ratios are not hardware-normalized compute laws.','',
        '## Frozen forecasts at the held-out 4M scale','',
        'The models were fitted from 512K and 2M support, then evaluated at 4M. The original linear, power and no-change forecasts remain frozen. The bounded odds model is a later sensitivity model; the comparison below uses only conditions that were prospective for all four models. Fineweb U2-d and OpenAlex N2 stay in the complete error CSV but are excluded from this common prospective aggregate.','',
        '| Budget | Forecast | Complete common prospective conditions | Mean absolute error (pp) | Median absolute error (pp) | Maximum absolute error (pp) |','|---|---|---:|---:|---:|---:|']
    for r in aggregate:
        if r['budget'] not in ['B15','fraction_1pct']:continue
        fmt=lambda value:'Pending' if value is None else f'{100*value:.3f}'
        lines.append('| '+r['budget']+' | '+r['model']+' | '+str(r['common_prospective_conditions'])+' | '+' | '.join(fmt(r[k]) for k in ['mean_absolute_error','median_absolute_error','maximum_absolute_error'])+' |')
    lines+=['','Forecast errors are measured on the same outcomes and populations. The aggregate describes this roster; it does not create a new model-selection gate or estimate population-level model uncertainty. Two historical sizes cannot identify a free saturation floor/ceiling. Canonical optimization exposure also changes with support, so these comparisons do not isolate a fixed-compute data-size law.','',
        '[All 26 metric changes](canonical-2m-to-4m-tradeoffs.csv) · [Every model/budget error](canonical-support-forecast-errors.csv) · [All-budget error summary](canonical-support-forecast-errors-summary.csv) · [Original frozen forecast ledger](benchmark-forecast-ledger.md) · [All 76 scale conditions](canonical-scaling.md) · [Metric definitions](metric-card.md)','']
    doc=ROOT/'delivery/canonical-2m-to-4m-tradeoffs.md';doc.write_text('\n'.join(lines))
    report=ROOT/'reports/canonical-2m-to-4m-tradeoffs-latest.json'
    write(report,dict(status='complete' if complete==26 else 'partial',paired_comparisons_complete=complete,expected_comparisons=26,
        rows=rows,forecast_error_summary=aggregate,inputs=inputs,source=bind(__file__),document=bind(doc),csv=csv_binding,
        forecast_csv=forecast_binding,forecast_summary_csv=aggregate_binding,figures=images,observed_utc=now()))
    print('Canonical tradeoffs',complete,'/26 paired comparisons;',len(forecasts),'model-budget errors',flush=True)


if __name__=='__main__':run()
