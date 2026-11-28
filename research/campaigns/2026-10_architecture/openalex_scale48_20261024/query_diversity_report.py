"""All R49 source outcomes, scoped costs and unobserved frozen forecasts."""
from .common import *
from . import query_diversity_pilot as experiment
import csv
import io

LABELS=['B15','B250','B2000','FFR0.01%','FFR0.1%','FFR1%']


def run():
    r=read(experiment.OUT) if experiment.OUT.exists() else None
    forecast=read(experiment.FORECAST);inputs=[bind(p) for p in [experiment.INTENT,experiment.QUAL,experiment.REG,experiment.FORECAST]]
    rows=[] if r is None else r['records'];costs=[];predictions=[]
    if r:inputs.append(bind(experiment.OUT))
    for p in sorted((ROOT/'jobs').glob('r49-*/receipt.json')):
        value=read(p);inputs.append(bind(p));costs.append(dict(job=p.parent.name,status=value['status'],
            wall_seconds=value['wall_seconds'],charged_cpu_seconds=value['charged_cpu_seconds'],receipt=str(p)))
    for value in forecast['records']:
        for j,label in enumerate(LABELS):
            predictions.append(dict(case=value['case'],model=value['model'],measure=label,
                observed_four=value['observed_means'][0][j],observed_six=value['observed_means'][1][j],observed_eight=value['observed_means'][2][j],
                predicted_fifteen=value['prediction']['mean'][j],prediction_sampling_ci_low=value['prediction']['ci95'][0][j],
                prediction_sampling_ci_high=value['prediction']['ci95'][1][j],observed_fifteen=None,
                observation_state='Not admitted: source screen closed' if r and not r['full_initial_replication_admitted'] else 'Unobserved'))
    tables={}
    for name,values in [('source-pilot',rows),('costs',costs),('forecasts',predictions)]:
        buf=io.StringIO();w=csv.DictWriter(buf,fieldnames=list(dict.fromkeys(k for v in values for k in v)) or ['status'])
        w.writeheader();w.writerows(values);p=ROOT/'delivery'/('query-diversity-'+name+'.csv');p.write_text(buf.getvalue());tables[name]=bind(p)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np
    fig,axes=plt.subplots(2,2,figsize=(10,7))
    cases=list(dict.fromkeys(v['case'] for v in forecast['records']))
    for ax,case in zip(axes.ravel(),cases):
        values=[v for v in forecast['records'] if v['case']==case]
        observed=100*np.array(values[0]['observed_means'])[:,0]
        ax.plot([4,6,8],observed,'o-',color='#333333',label='Observed uniform starts')
        for value,color,offset in zip(values,['#43849b','#b57732'],[-.12,.12]):
            pred=value['prediction'];y=100*pred['mean'][0];ci=100*np.array(pred['ci95'])[:,0]
            ax.plot([8,15+offset],[observed[-1],y],':',color=color,alpha=.7)
            ax.errorbar(15+offset,y,yerr=[[y-ci[0]],[ci[1]-y]],marker='D',mfc='white',color=color,
                capsize=3,label=value['model']+' forecast; unobserved')
        ax.set(title=case.replace('support','').replace('-ref',' support / ').replace('m','M')+' references',
            xlabel='Uniform start count',ylabel='Global B15 recall (%)',xticks=[4,6,8,15],xlim=(3.5,16))
        ax.grid(alpha=.15)
    fig.legend(*axes[0,0].get_legend_handles_labels(),loc='upper center',bbox_to_anchor=(.5,.95),ncol=3,frameon=False,fontsize=9)
    fig.suptitle('Frozen start-count forecasts; the 15-start global outcome remains unobserved',fontsize=12,y=.99)
    fig.subplots_adjust(left=.08,right=.985,bottom=.08,top=.83,hspace=.38,wspace=.24)
    figures=[]
    for ext in ['png','svg']:
        p=ROOT/'delivery'/('query-diversity-forecasts.'+ext);fig.savefig(p,dpi=160,bbox_inches='tight');figures.append(bind(p))
    plt.close(fig)
    lines=['# More query starts and diversity among survivors','',
        f'Observed {now()}. The source-only pilot uses 128 frozen public queries at 2M support and 1M references.','',
        'The current eight-start halving search already improves independent-query B15 at all four matched scales. This follow-up expands its deterministic traversal to all fifteen source anchors and asks whether score-only or diversity-aware selection makes better use of four second passes. Every candidate remains inside the original owner; reference positions and all loaded windows stay fixed.','',
        'The unusual connection is the quality/diversity factorization in [Kulesza and Taskar (2012), section 3.1, equation 87](https://arxiv.org/pdf/1207.6083). Here we exhaustively maximize a regularized determinant proxy over the 1,365 possible four-start subsets. This is deterministic selection, not DPP sampling. It supplies no guarantee about independent-query recall.','',
        'All fifteen starts receive the unchanged first eight-direction sweep. Score-only selection keeps the four best first-pass source scores. Diversity selection maximizes `8 × sum(scores) + logdet(S + 1e-12 I)`, where `S` is an RBF similarity between first-pass endpoints and its scale is the median positive distance among the original source-anchor centers. Every first-pass candidate remains eligible for the final choice. Exact ties retain the baseline or earlier traversal position.','',
        'Both eligible policies retain the frozen halving coordinate as fallback. Uniform15 is an unpruned diagnostic and retains the original single-start baseline, keeping the previously observed four/six/eight-start series comparable. The two eight-start controls replay their original coordinates, proxy scores, proposals and survivor metadata.','',
        'The frozen source gate requires at least 0.005 mean owner-source B15 gain and at most twice the replayed halving CPU in additional search. Including the inherited halving fallback adds its separately measured CPU; the implied combined cap is three times halving search, before shared source lookup and original single-start work. Only an eligible pass would admit a full 4,096-query initial run. Independent global B15, all other five budgets, tile B15 and cost guards must then pass before all policies transfer to the other three matched cells.','',
        'Pilot state: '+('queued.' if r is None else 'source gate passes; independent retrieval remains unmeasured.' if r['full_initial_replication_admitted'] else 'closed by the original source-quality gate. No full-query run or 4M extension is admitted.'),'',
        '| Policy | Owner-source B15 | Gain over halving | Changed / 128 | Extra-search CPU ratio | CPU ratio including fallback | Gate |',
        '|---|---:|---:|---:|---:|---:|---|']
    for value in rows:
        state='Control / diagnostic' if not value['eligible'] else 'Pass' if value['source_gate_passed'] else 'Fail'
        lines.append(f"| {value['arm']} | {value['mean_owner_source_B15']:.6f} | {value['gain_over_halving']:+.6f} | {value['changed_queries']} | {value['incremental_search_cpu_ratio']:.3f} | {value['search_cpu_including_halving_fallback_ratio']:.3f} | {state} |")
    lines+=['','Search timers include the complete per-arm sweep and determinant work. They exclude shared preparation, reused source lookup and original baseline construction. The eligible policies’ inclusive columns add the separately replayed halving fallback cost. Full-job costs include preparation and three independent-request replays. These timings share a host and are not isolated end-to-end latency.','',
        '## Start-count scaling forecasts','',
        'Before any new 15-start source result, we froze two simple extrapolations of each six-budget uniform-start series: an intercept plus inverse start count, and an intercept plus log start count. Training counts are four, six and eight; the unseen target is fifteen. Both models and every matched support/reference cell remain in the export.','',
        '![Observed start-count results and explicitly unobserved forecasts](query-diversity-forecasts.png)','',
        'The intervals resample query families through the same fixed linear prediction estimator. They describe sampling variation, not model uncertainty, optimizer-seed variation or a validated scaling law. The source gate closed, so the independent 15-start outcome is deliberately unobserved. No forecast error or predictive success can be claimed. All six budgets, including FFR at 0.01%, 0.1% and 1%, are exported.','',
        'Qualification checked twelve independent determinant enumerations, thirty literal fractional-tie rank scores, eighteen exact four/six/eight-start optimizer replays, duplicate and zero-radius cases, bound endpoints, isolated spawned requests and thirty-two existing real controls. The complete pilot replays both old arms for all 128 queries. No global truth enters candidate selection. Source improvements are not independent retrieval scores; density, reference geometry, source coverage and point loading remain unchanged.','',
        '[Source screen](query-diversity-source-pilot.csv) · [All frozen forecasts](query-diversity-forecasts.csv) · [Charged work](query-diversity-costs.csv) · [Frozen intent](../registrations/round49-query-diversity-intent-v1.json) · [Qualification](../reports/query-diversity-pilot-qualification-v1.json) · [Parent search](query-racing.md)','']
    doc=ROOT/'delivery/query-diversity.md';doc.write_text('\n'.join(lines))
    write(ROOT/'reports/query-diversity-delivery-latest.json',dict(status='complete',inputs=inputs,source=bind(__file__),
        pilot_complete=r is not None,full_initial_replication_admitted=None if r is None else r['full_initial_replication_admitted'],
        tables=tables,figures=figures,document=bind(doc),observed_utc=now()))
    print('R49 delivered:',len(rows),'source policies and',len(predictions),'unobserved forecast records.',flush=True)


if __name__=='__main__':run()
