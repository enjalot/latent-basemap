"""R39 complete-policy retrieval, loading, local context and tail comparison."""
from .common import *
from . import local_neighbor_routing as experiment
from .global_structure_core import family_summary
import csv
import io
import numpy as np

LABELS=['B15','B250','B2000','FFR 0.01%','FFR 0.1%','FFR 1%']

def run():
    experiment.validate();bindings=[bind(experiment.INTENT),bind(experiment.MASTER),bind(experiment.QUAL)]
    supplemental=ROOT/'reports/local-neighbor-routing-distinct-score-qualification-v1.json'
    if supplemental.exists():bindings.append(bind(supplemental))
    rows=[];effects=[];tails=[];cohorts=[];costs=[];states=[];contexts=[];budgets=[];pairs={}
    decision_path=experiment.BASE/'transfer-admitted.json';decision=read(decision_path) if decision_path.exists() else None
    if decision:bindings.append(bind(decision_path))
    for support,count in experiment.CASES:
        c=experiment.case(support,count)
        available={key:read(c[key]) if c[key].exists() else None for key in ['routes','scores','gate','diagnostics']}
        for key,value in available.items():
            if value is not None:bindings.append(bind(c[key]))
        route,index,gate,diag=(available[k] for k in ['routes','scores','gate','diagnostics'])
        states.append(dict(support_rows=support*1000000,reference_rows=count,registered=c['registration'].exists(),
            **{key:value is not None for key,value in available.items()}))
        if route:
            contexts.append(dict(support_rows=support*1000000,reference_rows=count,
                selection_cpu_seconds=route['selection_cpu_seconds'],selection_wall_seconds=route['selection_wall_seconds'],
                total_route_cpu_seconds=route['total_cpu_seconds'],total_route_wall_seconds=route['elapsed_seconds'],
                **{key:value['mean'] for key,value in route['context_distributions'].items()}))
        if not index:continue
        scores={a:read(b['path']) for a,b in index['scores'].items()};pairs[(support,count)]=scores
        base=experiment.inputs.array(scores['bulk12_replay']['arrays']['eligible_reference_count'])
        for arm in experiment.ARMS:
            score=scores[arm];routing=route['arms'][arm]
            data={k:experiment.inputs.array(score['arrays'][k]) for k in ['recall','coverage','eligible_reference_count','requested_budget','actual_budget']}
            load=data['eligible_reference_count'];requests=experiment.inputs.array(routing['request_count'])
            g=next((v for v in gate['records'] if v['arm']==arm),None) if gate else None
            rows.append(dict(support_rows=support*1000000,reference_rows=count,arm=arm,**dict(zip(LABELS,score['means'])),
                coverage=float(data['coverage'].mean()),mean_loading=float(load.mean()),p95_loading=float(np.quantile(load,.95)),
                mean_loading_ratio_to_bulk12=float(load.mean()/base.mean()),p95_loading_ratio_to_bulk12=float(np.quantile(load,.95)/np.quantile(base,.95)),
                p95_individual_loading_ratio_to_bulk12=float(np.quantile(load/base,.95)),
                p99_individual_loading_ratio_to_bulk12=float(np.quantile(load/base,.99)),
                maximum_individual_loading_ratio_to_bulk12=float(np.max(load/base)),
                fraction_queries_loading_more_than_bulk12=float((load>base).mean()),
                mean_requests=float(requests.mean()),p95_requests=float(np.quantile(requests,.95)),
                mean_training_anchors_covered=float(experiment.inputs.array(routing['covered_anchor_count']).mean()),
                gate_passed=None if g is None else g['gate_passed'],can_authorize_transfer=arm in experiment.SOURCE_ARMS,
                score=index['scores'][arm]['path']))
            for j,label in enumerate(LABELS):
                exhausted=data['actual_budget'][:,j]==load
                np.testing.assert_allclose(data['recall'][exhausted,j],data['coverage'][exhausted],rtol=0,atol=2e-15)
                budgets.append(dict(support_rows=support*1000000,reference_rows=count,arm=arm,measure=label,
                    requested_candidates_mean=float(data['requested_budget'][:,j].mean()),
                    actual_candidates_mean=float(data['actual_budget'][:,j].mean()),
                    actual_candidates_p95=float(np.quantile(data['actual_budget'][:,j],.95)),
                    full_loaded_union_fraction=float(exhausted.mean()),coverage_ceiling_mean=float(data['coverage'].mean()),
                    recall_mean=float(data['recall'][:,j].mean()),exhausted_queries_recall_equals_coverage=True))
            if diag:
                d=next(v for v in diag['records'] if v['arm']==arm)
                for v in d['inverse_budget_descriptions']:
                    record=dict(support_rows=support*1000000,reference_rows=count,arm=arm,target_recall=v['target_recall'],attainable_fraction=v['attainable_fraction'])
                    for j,q in enumerate(v['quantile_levels']):
                        record[f'unconditional_budget_q{q}']=v['unconditional_budget_quantiles'][j]
                        record[f'unconditional_fraction_q{q}']=v['unconditional_fraction_quantiles'][j]
                    tails.append(record)
                for v in d['cohorts']:
                    cohorts.append(dict(support_rows=support*1000000,reference_rows=count,arm=arm,field=v['field'],value=v['value'],
                        queries=v['queries'],families=v['families'],coverage=v['coverage_mean'],mean_loading=v['loading_mean'],
                        source_excess=v['source_excess_mean'],**dict(zip(LABELS,v['means'])),
                        **{'zero_'+k:w for k,w in zip(LABELS,v['zero_fraction'])}))
        if gate:
            for v in gate['records']:
                for baseline,field in [('bulk12_replay','paired_recall_difference_to_bulk12'),('boundary025_replay','paired_recall_difference_to_boundary025')]:
                    paired=v[field]
                    for j,label in enumerate(LABELS):effects.append(dict(scope='within-cell',support_rows=support*1000000,reference_rows=count,
                        candidate=v['arm'],control=baseline,measure=label,difference=paired['mean'][j],ci95_low=paired['ci95'][0][j],ci95_high=paired['ci95'][1][j]))
    for count in [1000000,4000000]:
        if not all((support,count) in pairs for support in [2,4]):continue
        groups=experiment.inputs.array(read(ROOT/'registrations/public-dev-metadata-v1.json')['datasets']['openalex-denseon']['groups'])
        for arm in experiment.ARMS:
            low,high=(pairs[(s,count)][arm] for s in [2,4])
            for key in ['query_ids_sha256','reference_ids_set_sha256']:assert low['identity'][key]==high['identity'][key]
            paired=family_summary(experiment.inputs.array(high['arrays']['recall'])-experiment.inputs.array(low['arrays']['recall']),groups)
            for j,label in enumerate(LABELS):effects.append(dict(scope='support2m-to4m',support_rows=4000000,reference_rows=count,
                candidate=arm,control=arm,measure=label,difference=paired['mean'][j],ci95_low=paired['ci95'][0][j],ci95_high=paired['ci95'][1][j]))
    for p in sorted((ROOT/'jobs').glob('r39-*/receipt.json')):
        r=read(p);bindings.append(bind(p));costs.append(dict(id=p.parent.name,status=r['status'],wall_seconds=r['wall_seconds'],
            charged_cpu_seconds=r['charged_cpu_seconds'],gpu_stage_seconds=r['gpu_stage_seconds'],receipt=str(p)))
    tables={}
    for key,records in [('metrics',rows),('effects',effects),('inverse-budgets',tails),('cohorts',cohorts),('costs',costs),('local-context',contexts),('candidate-budgets',budgets)]:
        buf=io.StringIO();w=csv.DictWriter(buf,fieldnames=list(dict.fromkeys(k for r in records for k in r)) or ['status']);w.writeheader();w.writerows(records)
        p=ROOT/'delivery'/('local-neighbor-'+key+'.csv');p.write_text(buf.getvalue());tables[key]=bind(p)
    figures=[]
    if rows:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        from matplotlib.lines import Line2D
        colors=dict(zip(experiment.ARMS,['#777777','#111111','#928144','#418b62','#78a8a3','#3162a0','#9d529a']))
        plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'svg.fonttype':'none'})
        fig,axes=plt.subplots(1,2,figsize=(12,5.4))
        for row in rows:
            axis=axes[0 if row['reference_rows']==1000000 else 1]
            base=next(v for v in rows if v['support_rows']==row['support_rows'] and v['reference_rows']==row['reference_rows'] and v['arm']=='boundary025_replay')
            y=100*(row['FFR 1%']-base['FFR 1%'])
            effect=next((v for v in effects if v['scope']=='within-cell' and v['support_rows']==row['support_rows'] and
                v['reference_rows']==row['reference_rows'] and v['candidate']==row['arm'] and v['control']=='boundary025_replay' and v['measure']=='FFR 1%'),None)
            axis.scatter(row['mean_loading_ratio_to_bulk12'],y,color=colors[row['arm']],marker='o' if row['support_rows']==2000000 else '^',s=50,zorder=3)
            if effect:axis.vlines(row['mean_loading_ratio_to_bulk12'],100*effect['ci95_low'],100*effect['ci95_high'],color=colors[row['arm']],alpha=.65,lw=1)
        for axis,count in zip(axes,[1,4]):
            axis.axhline(0,color='.65',lw=.8);axis.axhline(.3,color='.5',ls=':',lw=.9);axis.axvline(1.05,color='.5',ls=':',lw=.9)
            axis.set_title(f'{count}M references');axis.set_xlabel('Mean loading / bulk12');axis.set_ylabel('FFR1 change vs boundary025 (pp)');axis.grid(alpha=.15)
        fig.legend(handles=[Line2D([],[],color=color,marker='o',ls='',label=arm) for arm,color in colors.items()],ncol=3,
            loc='upper center',bbox_to_anchor=(.5,.925),frameon=False,fontsize=9)
        fig.suptitle('Query-local training context at fixed tile counts',y=.995,fontsize=14)
        fig.text(.08,.025,'Circles: actual 2M support. Triangles: actual 4M. Vertical lines: pointwise query-family 95% intervals.\nDotted lines show mean thresholds only; all other recall and p95 loading guards also apply. Pending cells stay empty.',fontsize=9,color='.3')
        fig.subplots_adjust(top=.70,bottom=.23,left=.09,right=.98,wspace=.30)
        for ext in ['png','svg']:
            p=ROOT/'delivery'/('local-neighbor-loading.'+ext);fig.savefig(p,dpi=170,bbox_inches='tight');figures.append(bind(p))
        plt.close(fig)
    lines=['# Query-local training context for tile selection','',f'Observed {now()}. Each policy loads complete original tiles. Reference and query coordinates, ownership and per-query marked-leaf counts stay fixed.','',
        'The [owner-wide boundary method](boundary-diffusion-routing.md) passes at 1M references but misses its effect threshold at 4M. This round asks whether the actual training neighbors of each query’s anchors provide more useful boundary context. The stronger boundary025 control is the quality baseline; bulk12 remains the loading baseline.','',
        'The related idea is reciprocal-neighbor encoding and local query expansion in [Zhong et al. (CVPR 2017)](https://arxiv.org/pdf/1701.08398), sections 3.2 and 3.4. Here reciprocity is between existing training nodes only. Queries are never inserted into the graph and do not interact. This adaptation does not reproduce the paper’s Jaccard reranking, distance weighting or expanded-set algorithm.','',
        'For each of fifteen existing training anchors, stable filtering retains its first fifteen distinct nonself training neighbors. Local-all averages their owner histograms. Local-boundary keeps only neighbors in another original owner. Reciprocal-boundary also requires the reverse training edge. Each anchor histogram is normalized separately; an empty retained set returns its mass to the anchor’s own owner. The fifteen histograms are then averaged.','',
        'The local-all policy mixes 25% context with original query-anchor owner votes; boundary and reciprocal-boundary each test 25% and 50%. The original query owner remains mandatory. Remaining leaves rank by mixed mass, smaller reference population, earlier anchor position, then owner ID. Exact disjoint sibling covers introduce no extra loaded leaves. Both original control routes and every exact score array must replay before publication.','',
        'Initial admission requires FFR1 mean gain at least .003 versus boundary025 and a strictly positive paired lower bound. The other five recall lower bounds must stay at least −.002 versus both controls. Mean and p95 loading must remain at most 1.05 and 1.10 times bulk12. Any of the five new policies passing every guard admits all seven policies at the other three matched cells. No 8M extension is authorized.','',
        'Transfer: '+('pending initial exact evaluation.' if decision is None else 'admitted for the complete seven-policy matched roster.' if decision['transfer_admitted'] else 'closed by the frozen initial guards.'),'',
        '| Support | References | Routes | Scores | Gates | Diagnostics |','|---:|---:|---|---|---|---|']
    for state in states:lines.append(f"| {state['support_rows']:,} | {state['reference_rows']:,} | "+' | '.join('Complete' if state[k] else 'Pending' if state['registered'] else 'Conditional' for k in ['routes','scores','gate','diagnostics'])+' |')
    if rows:
        lines+=['','| Support / references | Policy | B15 | B250 | B2000 | FFR.01% | FFR.1% | FFR1% | Mean load ratio | p95 load ratio | Gate |','|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|']
        for row in rows:
            gate='Control' if not row['can_authorize_transfer'] else 'Pending' if row['gate_passed'] is None else 'Pass' if row['gate_passed'] else 'Fail'
            lines.append(f"| {row['support_rows']//1000000}M / {row['reference_rows']//1000000}M | {row['arm']} | "+' | '.join(f'{100*row[k]:.3f}%' for k in LABELS)+f" | {row['mean_loading_ratio_to_bulk12']:.4f} | {row['p95_loading_ratio_to_bulk12']:.4f} | {gate} |")
    if figures:lines+=['','![Loading and recall differences](local-neighbor-loading.png)','']
    lines+=['','The FFR request uses the full reference population, then clips to the loaded union. Whenever the whole union is exhausted, recall equals source-neighbor coverage: this is an eligibility gain, not a finer-ranking claim. The candidate-budget table explicitly audits this identity. Inverse targets above coverage remain unreachable. Density, geometry and corrected tissue are unchanged and inherited from the bound parent maps.','',
        'Local-context timings include all seven policies together and their per-query graph gathers. Shared graph/operator construction, original anchor search and parent fits remain inherited costs. Immutable graph sharing is allowed; no query result is shared with another query. Neither loaded-reference counts nor hierarchy requests measure network latency.','',
        'The original p95 loading guard divides two population quantiles; it is not the p95 of individual query loading ratios. The metrics CSV also reports individual ratio p95/p99/maximum and the fraction of queries loading more points. A small aggregate increase can conceal larger changes on particular queries. These added descriptive tails change no original admission guard.','',
        '[All six metrics and loading](local-neighbor-metrics.csv) · [Paired effects against both controls](local-neighbor-effects.csv) · [Candidate clipping and exhausted unions](local-neighbor-candidate-budgets.csv) · [Inverse budgets including unreachable targets](local-neighbor-inverse-budgets.csv) · [Cohorts and zero-recall tails](local-neighbor-cohorts.csv) · [Local context and routing work](local-neighbor-local-context.csv) · [All charged costs](local-neighbor-costs.csv)','',
        '[Frozen intent](../registrations/round39-local-neighbor-routing-intent-v1.json) · [Main qualification](../reports/local-neighbor-routing-qualification-v1.json) · [Distinct-union scorer qualification](../reports/local-neighbor-routing-distinct-score-qualification-v1.json)','',
        'All comparisons use exploratory public development data. Pointwise query-family intervals do not correct adaptive selection, multiplicity, source-graph approximation, seeds or datasets. Support comparisons hold reference/query IDs fixed; the 1M and 4M reference panels are distinct populations and are not a nested-reference scaling law. Protected/test outcomes stay closed.','']
    document=ROOT/'delivery/local-neighbor-routing.md';document.write_text('\n'.join(lines))
    write(ROOT/'reports/local-neighbor-routing-delivery-latest.json',dict(status='complete',source=bind(Path(__file__)),inputs=bindings,
        states=states,policy_cells=len(rows),tables=tables,figures=figures,document=bind(document),observed_utc=now()))
    print('R39 delivery',len(rows),'policy cells;',sum(s['scores'] for s in states),'of4score sets.',flush=True)

if __name__=='__main__':run()
