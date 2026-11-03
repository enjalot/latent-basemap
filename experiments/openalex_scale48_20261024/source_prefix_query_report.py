"""Mutable report for the frozen R62 pilot, including negative outcomes."""
from .common import *
from . import source_prefix_query_pilot as e
import csv
import io
import numpy as np

LABELS=['B15','B250','B2000','FFR 0.01%','FFR 0.1%','FFR 1%']


def run():
    e.validate();gate=read(e.GATE);index=read(e.SCORES);placement=read(e.PLACE);diag=read(e.DIAG)
    metrics=[];effects=[];tails=[];budgets=[];cohorts=[];inverse=[];excess=[];costs=[]
    for view,arms in index['scores'].items():
        for arm,b in arms.items():
            s=read(b['path']);a={k:e.inputs.array(v) for k,v in s['arrays'].items()};g=next(v for v in gate['records'] if v['arm']==arm)
            pair=g['paired_recall_differences'][view]
            metrics.append(dict(view=view,arm=arm,queries=s['query_count'],references=s['reference_count'],**dict(zip(LABELS,s['means'])),
                coverage=s['coverage_mean'],changed_queries=g['changed_queries'],source_proxy=g['source_proxy_mean'],prefix_utility_gain=g['prefix_utility_gain_mean'],CPU_ratio=g['inclusive_search_cpu_ratio'],
                gate_passed=g['gate_passed'],eligible=g['can_authorize_full_initial'],failed_guards=','.join(k for k,v in g['gate_checks'].items() if not v),score=b['path']))
            for j,label in enumerate(LABELS):
                effects.append(dict(view=view,arm=arm,metric=label,mean=pair['mean'][j],low=pair['ci95'][0][j],high=pair['ci95'][1][j]))
                tails.append(dict(view=view,arm=arm,metric=label,zero_fraction=s['zero_fraction'][j],
                    **{f'q{q}':v[j] for q,v in zip([0,.05,.5,.95,1],s['query_quantiles'])}))
                budgets.append(dict(view=view,arm=arm,metric=label,requested_mean=float(a['requested_budget'][:,j].mean()),actual_mean=float(a['actual_budget'][:,j].mean()),
                    clipped_fraction=float((a['actual_budget'][:,j]<a['requested_budget'][:,j]).mean()),full_union_fraction=float((a['actual_budget'][:,j]==a['eligible_reference_count']).mean())))
    for d in diag['records']:
        key=dict(view=d['view'],arm=d['arm'])
        cohorts.extend(dict(key,**{k:(json.dumps(v) if isinstance(v,list) else v) for k,v in row.items()}) for row in d['cohorts'])
        inverse.extend(dict(key,**{k:(json.dumps(v) if isinstance(v,list) else v) for k,v in row.items()}) for row in d['inverse_budget_descriptions'])
        excess.append(dict(key,summary=json.dumps(d['source_excess_summary'],sort_keys=True),paired=json.dumps(d['paired_source_excess'],sort_keys=True)))
    for p in sorted((ROOT/'jobs').glob('r62-query-prefix-pilot-*/receipt.json')):
        r=read(p);costs.append(dict(id=p.parent.name,status=r['status'],wall_seconds=r['wall_seconds'],charged_cpu_seconds=r['charged_cpu_seconds'],receipt=str(p)))
    tables={}
    for name,rows in [('metrics',metrics),('effects',effects),('query-tails',tails),('candidate-budgets',budgets),('cohorts',cohorts),('inverse-budgets',inverse),('source-excess',excess),('costs',costs)]:
        buffer=io.StringIO();writer=csv.DictWriter(buffer,fieldnames=list(dict.fromkeys(k for r in rows for k in r)) or ['status']);writer.writeheader();writer.writerows(rows)
        path=ROOT/'delivery'/f'source-prefix-query-{name}.csv';path.write_text(buffer.getvalue());tables[name]=bind(path)
    references=ROOT/'delivery/source-prefix-query-reference-metrics.json';write(references,diag['unchanged_reference_metrics'])
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,3,figsize=(12,5.2),constrained_layout=True,sharey=True)
    colors=['#247455','#b77831','#70559b'];candidates=e.ARMS[1:]
    for panel,(view,ax) in enumerate(zip(e.VIEWS,axes)):
        for k,(arm,color) in enumerate(zip(candidates,colors)):
            rows=[next(v for v in effects if v['arm']==arm and v['view']==view and v['metric']==label) for label in LABELS]
            x=np.arange(6)+(k-1)*.2;means=np.array([v['mean'] for v in rows])*100
            ax.vlines(x,[v['low']*100 for v in rows],[v['high']*100 for v in rows],color=color,lw=1.5)
            ax.scatter(x,means,color=color,s=20,label=arm.replace('_',' '))
        ax.axhline(0,color='#888',lw=.8);ax.set_xticks(np.arange(6),['15','250','2000','0.01%','0.1%','1%'],rotation=40)
        ax.set_title(view.replace('_',' '));ax.set_xlabel('Fixed B / fractional reference budget');ax.grid(axis='y',alpha=.15)
    axes[0].set_ylabel('Recall difference vs halving (percentage points)');axes[1].legend(fontsize=8,loc='lower left')
    fig.suptitle('R62: source-prefix agreement does not pass the pilot gates\n128 frozen queries · 2M support / 1M fitted references · family-bootstrap 95% intervals',fontsize=12)
    figures=[]
    for suffix in ['png','svg']:
        path=ROOT/'delivery'/f'source-prefix-query.{suffix}';fig.savefig(path,dpi=160,bbox_inches='tight');figures.append(bind(path))
    plt.close(fig)
    lines=['# Source-prefix agreement query pilot','',
        'Neither eligible rule passes the frozen pilot gates. No full 4096-query or 4M transfer is admitted. Both geometric-weight policies gain 0.0521 percentage points in B15, below the 0.1-point threshold, with a family interval spanning zero. Search CPU overhead is about 3%.',
        '', '![All budgets and retrieval views](source-prefix-query.png)','',
        '| Policy | Changed /128 | Global B15 difference | Family95% interval | Inclusive search CPU ratio |',
        '| --- | ---: | ---: | ---: | ---: |']
    for r in gate['records']:
        p=r['paired_recall_differences']['global'];lines.append(f"| {r['arm']} | {r['changed_queries']} | {100*p['mean'][0]:+.4f} pp | [{100*p['ci95'][0][0]:+.4f}, {100*p['ci95'][1][0]:+.4f}] pp | {r['inclusive_search_cpu_ratio']:.4f} |")
    lines+=['', 'The candidate bank contains only the existing halving winner, initial point, and first- and second-pass endpoints. Every candidate retains the exact maximum uniform source15 score. The two eligible policies choose the best finite-prefix agreement with geometric persistence parameters 0.9 and 0.98; an equal-depth-weight diagnostic cannot authorize expansion. Exact utility ties retain the earliest bank candidate. All 128 controls replay exactly in all three views. Owners, reference coordinates, selected windows and loaded references remain unchanged.',
        '', 'At each depth 1 through 15, agreement measures how much of the original source-anchor prefix lies in the mapped owner-neighbor prefix, using fractional map-cutoff ties. The depth15 agreement replays the original source proxy bitwise. Weighted averages over these depths adapt [Webber, Moffat and Zobel (2010), section4.1, equations3–8](https://codalism.com/research/papers/wmz10_tois.pdf), with a [preserved author PDF](../literature/round62-webber-moffat-zobel-2010-author.pdf). The finite sum is normalized, so this is not infinite RBO, its lower bound, or the paper’s tied-list extension. Existing source order and tie rules are retained; no new source lookup occurs.',
        '', 'Fixed budgets are15/250/2000; fractional budgets are0.01%/0.1%/1% of the full reference population after self exclusion. Restricted views clip returned candidates, retaining all excluded source-neighbor mass in the recall denominator. Conditional recall remains undefined at zero coverage. Inverse budgets expose unattainable targets and exports retain query/cohort tails and source-distance excess.',
        '', 'Each new policy cost includes the same replayed halving search, the complete prefix-bank calculation, and its selection. Inherited source lookup, original single-start preparation, reference fitting and window routing remain additional required costs. Search timer quantiles remain in the gate artifact; shared exact evaluation is not deployment latency.',
        '', 'This exploratory development pilot follows adaptive parent selection. Its pointwise family intervals do not correct multiple candidates, selection, optimizer seed or dataset uncertainty. Results apply to128 queries of a fitted1M-reference map, not a smaller fitted population. An increase in this source-prefix proxy is not itself a retrieval or density improvement. The 128 rows are disjoint from R61; adaptive parent and method selection still apply.',
        '', '[Frozen intent](../registrations/round62-source-prefix-query-intent-v1.json) · [Qualification](../reports/source-prefix-query-pilot-qualification-v1.json) · [Gate and search tails](../reports/source-prefix-query/pilot-support2m-ref1m/gate.json) · [Broad diagnostics](../reports/source-prefix-query/pilot-support2m-ref1m/diagnostics.json) · [Unchanged full-reference density, tissue and geometry bindings](source-prefix-query-reference-metrics.json)', '', 'Exports: '+ ' · '.join(f'[{name}](source-prefix-query-{name}.csv)' for name in tables)+'.','']
    doc=ROOT/'delivery/source-prefix-query.md';doc.write_text('\n'.join(lines))
    write(ROOT/'reports/source-prefix-query-delivery-latest.json',dict(status='complete',document=bind(doc),figures=figures,tables=tables,reference_metrics=bind(references),
        inputs=[bind(p) for p in [e.INTENT,e.QUAL,e.REG,e.PLACE,e.SCORES,e.GATE,e.DIAG]],score_cells=len(metrics),budget_effects=len(effects),
        full_initial_replication_admitted=gate['full_initial_replication_admitted'],source=bind(__file__),completed_utc=now()))
    print('R62 report complete',len(metrics),'score cells',len(effects),'budget effects',flush=True)


if __name__=='__main__':run()
