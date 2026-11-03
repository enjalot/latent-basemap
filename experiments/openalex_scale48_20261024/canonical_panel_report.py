"""All 150 actual-4M benchmark panels, preserving query and reference roles."""
from .common import *
from .canonical_scaling_report import NAMES,LABELS
import csv
import io
import numpy as np

PANELS=[('dev_queries','ref-heldout'),('train_512k','ref-heldout'),
    ('dev_queries','ref-train-4m'),('train_512k','ref-train-4m'),
    ('dev_queries','3x-train-4m'),('train_512k','3x-train-4m')]


def figures(rows,conditions):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size':9,'svg.fonttype':'none'})
    lookup={(r['dataset'],r['method'],r['query_role'],r['reference_panel']):r for r in rows}
    fig,axes=plt.subplots(1,2,figsize=(14,11.8),sharey=True)
    labels=['Dev\nheldout 1M','Fitted\nheldout 1M','Dev\ntraining 4M','Fitted\ntraining 4M','Dev\nunion 12M','Fitted\nunion 12M']
    for ax,metric,title in zip(axes,['B15','FFR_0.1pct'],['B15: same 15-candidate budget','FFR 0.1%: population-scaled budget']):
        values=np.full((len(conditions),len(PANELS)),np.nan)
        for i,c in enumerate(conditions):
            for j,panel in enumerate(PANELS):
                r=lookup.get((*c,*panel))
                if r:values[i,j]=100*r[metric]
        cmap=plt.get_cmap('viridis').copy();cmap.set_bad('#eeeeee')
        vmax=float(np.nanmax(values));im=ax.imshow(values,cmap=cmap,vmin=0,vmax=vmax,aspect='auto')
        for i in range(len(conditions)):
            for j in range(len(PANELS)):
                v=values[i,j]
                ax.text(j,i,'N/A' if np.isnan(v) else f'{v:.1f}',ha='center',va='center',fontsize=8,
                    color='#555555' if np.isnan(v) else 'white' if v<.48*vmax else '#111111')
        ax.set_xticks(range(6),labels);ax.tick_params(axis='x',top=True,labeltop=True,bottom=False,labelbottom=False,length=0)
        ax.set_yticks(range(len(conditions)),[NAMES[ds]+' / '+method for ds,method in conditions]);ax.set_title(title,pad=45)
        for i in range(1,len(conditions)):
            if conditions[i][0]!=conditions[i-1][0]:ax.axhline(i-.5,color='white',linewidth=2)
        fig.colorbar(im,ax=ax,orientation='horizontal',pad=.025,fraction=.035,label='Source-top15 recall (%)')
    fig.suptitle('Actual 4M training: every valid public benchmark panel',y=.985,fontsize=15)
    fig.text(.17,.025,'Each cell uses 4,096 queries. Dev and fitted-query subsets are different populations; their difference is not a paired causal effect.\n'
        'Reference populations and source truth change across columns. FFR 0.1% requests approximately 1,000 / 4,000 / 12,000 candidates.\n'
        'Wikipedia has no original 12M union; its six gray cells are outside the valid roster. Colors use separate scales; values are descriptive point estimates.',fontsize=9,color='.3')
    fig.subplots_adjust(left=.18,right=.98,top=.88,bottom=.12,wspace=.18)
    result={}
    for ext in ['png','svg']:
        p=ROOT/'delivery'/('canonical-4m-public-panels.'+ext);fig.savefig(p,dpi=160,bbox_inches='tight');result[ext]=bind(p)
    plt.close(fig);return result


def run():
    pointer=read(ROOT/'reports/metric-inventory-v5-latest.json');ip=pointer['inventory'];assert bind(ip['path'])==ip
    inventory=read(ip['path']);records=[r for r in inventory['scores'] if r['family']=='canonical_benchmark' and r['training_support_rows']==4000000]
    assert len(records)==150
    cp=read(ROOT/'reports/canonical-scaling-delivery-latest.json')['report'];assert bind(cp['path'])==cp
    conditions=[(r['dataset'],r['method']) for r in read(cp['path'])['rows'] if r['training_rows']==4000000]
    rows=[];identities={};inputs=[ip,cp]
    for r in records:
        assert r['query_count']==4096 and r['exact_rank_witnesses_passed']
        key=(r['dataset'],r['query_role'],r['reference_panel'])
        identity=(r['query_ids_sha256'],r['reference_ids_set_sha256'])
        if key in identities:assert identities[key]==identity
        identities[key]=identity
        row={k:r[k] for k in ['dataset','query_role','reference_panel','reference_count','query_count','training_support_rows']}
        row.update(method=r['model'],score_path=r['summary']['path'])
        for j,label in enumerate(LABELS):
            row[label]=r['retrieval']['means'][j];row[label+'_zero_fraction']=r['retrieval']['zero_fraction'][j]
        ex=r['source_distance_excess'];ex=ex.get('summary',ex)
        for name in ['mean','p50','p95','p99','positive_fraction']:row['source_excess_'+name]=ex[name]
        key=hashlib.sha256(r['summary']['path'].encode()).hexdigest()[:24]
        p=ROOT/'reports/recall-budgets'/key/'summary.json';d=read(p)
        assert d['status']=='complete' and d['input']['score']==r['summary']
        for target in d['descriptions']:
            tag=str(round(100*target['target_recall']))
            row['recall'+tag+'_attainable_fraction']=target['attainable_fraction']
            for q,label in [(.5,'p50'),(.95,'p95')]:row['recall'+tag+'_budget_'+label]=target['unconditional_budget_quantiles'][target['quantile_levels'].index(q)]
        inputs.append(bind(p));rows.append(row)
    for ds,method in conditions:
        expected=PANELS[:4] if ds=='minilm-wikipedia-en' else PANELS
        actual=[(r['query_role'],r['reference_panel']) for r in rows if r['dataset']==ds and r['method']==method]
        assert sorted(actual)==sorted(expected)
    csv_path=ROOT/'delivery/canonical-4m-public-panels.csv';stream=io.StringIO();writer=csv.DictWriter(stream,fieldnames=list(rows[0]))
    writer.writeheader();writer.writerows(rows);csv_path.write_text(stream.getvalue());images=figures(rows,conditions)
    lines=['# All actual-4M public benchmark panels','',
        'All 150 valid panels are complete: 26 method/dataset conditions, each with development and fitted-query subsets. Twenty-three conditions have three reference universes; the three Wikipedia conditions retain only the two originally available universes. Every panel has 4,096 queries. Ordered query and reference identities agree across methods within each dataset/role/panel.','',
        '![All 150 canonical panels](canonical-4m-public-panels.png)','',
        'This view complements the fixed-heldout comparison across training sizes. Development queries are inserted independently. The fitted-query diagnostic uses its declared training subset. These are different query populations, so subtraction does not isolate the effect of fitting a query. A high fitted-query score does not replace the independent development result.','',
        'Heldout 1M, training 4M and the training-plus-projection 12M union also have different source-neighbor universes. B15 keeps 15 candidate slots; FFR keeps a fraction of the declared population. Reading across these columns is therefore a workload comparison, not a nested-data or fixed-compute scaling law. Stable-ID self exclusion remains active for overlapping training queries.','',
        'For OpenAlex at 4M training, N2 development FFR0.1% is 53.239% against heldout 1M, 61.064% against training 4M and 63.462% against the 12M union. Default UMAP gives 28.294%, 27.982% and 34.279% in the corresponding panels. The differences remain visible across these declared workloads; these values do not identify which fitting or insertion mechanism causes them.','',
        'The CSV preserves all six recall budgets, zero-recall mass, source-distance error and inverse candidate-budget tails for every panel. Fixed-reference density and broader geometry remain separate diagnostics with their explicit eligible scopes.','',
        '[All panel values](canonical-4m-public-panels.csv) · [Training-size scaling at fixed heldout references](canonical-scaling.md) · [Cohort and tail comparisons](canonical-cohorts.md) · [Coverage and metric definitions](metric-scope-coverage.md) · [Fit and score review matrix](benchmark-progress.md)','']
    doc=ROOT/'delivery/canonical-4m-public-panels.md';doc.write_text('\n'.join(lines))
    write(ROOT/'reports/canonical-4m-public-panels-latest.json',dict(status='complete',panels=len(rows),conditions=len(conditions),
        identical_query_reference_identities_across_methods=True,source=bind(__file__),inputs=inputs,csv=bind(csv_path),
        document=bind(doc),figures=images,observed_utc=now()))
    print('Canonical full-panel export:',len(rows),'panels',flush=True)


if __name__=='__main__':run()
