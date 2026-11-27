"""R41 complete-policy retrieval, loading, local context and tail comparison."""
from .common import *
from . import anchor_quadrant_routing as experiment
from .global_structure_core import family_summary
import csv
import io
import numpy as np

LABELS=['B15','B250','B2000','FFR 0.01%','FFR 0.1%','FFR 1%']

def run():
    experiment.validate();bindings=[bind(experiment.INTENT),bind(experiment.MASTER),bind(experiment.QUAL)]
    bindings.append(bind(experiment.anchor_inputs.AUDIT))
    rows=[];effects=[];tails=[];cohorts=[];costs=[];states=[];contexts=[];budgets=[];solvers=[];indexes=[];pairs={}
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
        if c['source_index'].exists():
            source=read(c['source_index']);bindings.append(bind(c['source_index']))
            indexes.append(dict(support_rows=support*1000000,reference_rows=count,**{k:source[k] for k in ['nonempty_quadrants','nonzero_anchor_cell_pairs','reference_anchor_incidences','source_anchors_with_no_references','total_array_bytes','cpu_seconds','elapsed_seconds']}))
        if route:
            contexts.append(dict(support_rows=support*1000000,reference_rows=count,
                selection_cpu_seconds=route['selection_cpu_seconds'],selection_wall_seconds=route['selection_wall_seconds'],
                total_route_cpu_seconds=route['total_cpu_seconds'],total_route_wall_seconds=route['elapsed_seconds'],
                **{key:value['mean'] for key,value in route['context_distributions'].items()}))
        if route:
            for arm,records in route['solver'].items():
                arrays={k:experiment.inputs.array(v) for k,v in records.items()}
                solvers.append(dict(support_rows=support*1000000,reference_rows=count,arm=arm,
                    **{'mean_'+k:float(v.mean()) for k,v in arrays.items()},
                    maximum_candidate_owners=int(arrays['candidate_owner_count'].max()),
                    maximum_proposal_states=int(arrays['dp_proposal_states'].max())))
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
                maximum_per_query_loading_ratio_to_bulk12=float(np.max(load/base)),
                individual_loading_ratio_p95=float(np.quantile(load/base,.95)),individual_loading_ratio_p99=float(np.quantile(load/base,.99)),
                fraction_queries_loading_more_than_bulk12=float((load>base).mean()),
                mean_request_ratio_to_bulk12=float(requests.mean()/experiment.inputs.array(route['arms']['bulk12_replay']['request_count']).mean()),
                maximum_requests=int(requests.max()),
                mean_complete_original_owners=float(experiment.inputs.array(routing['complete_original_owner_count']).mean()),
                mean_touched_original_owners=float(experiment.inputs.array(routing['touched_original_owner_count']).mean()),
                mean_marked_leaves=float(experiment.inputs.array(routing['marked_leaf_count']).mean()),
                maximum_marked_leaves=int(experiment.inputs.array(routing['marked_leaf_count']).max()),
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
                for baseline in v['paired_recall_differences']:
                    paired=v['paired_recall_differences'][baseline]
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
    for p in sorted((ROOT/'jobs').glob('r41-*/receipt.json')):
        r=read(p);bindings.append(bind(p));costs.append(dict(id=p.parent.name,status=r['status'],wall_seconds=r['wall_seconds'],
            charged_cpu_seconds=r['charged_cpu_seconds'],gpu_stage_seconds=r['gpu_stage_seconds'],receipt=str(p)))
    tables={}
    for key,records in [('metrics',rows),('effects',effects),('inverse-budgets',tails),('cohorts',cohorts),('costs',costs),('local-context',contexts),('candidate-budgets',budgets),('solver-work',solvers),('source-index',indexes)]:
        buf=io.StringIO();w=csv.DictWriter(buf,fieldnames=list(dict.fromkeys(k for r in records for k in r)) or ['status']);w.writeheader();w.writerows(records)
        p=ROOT/'delivery'/('anchor-quadrant-'+key+'.csv');p.write_text(buf.getvalue());tables[key]=bind(p)
    figures=[]
    if rows:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        from matplotlib.lines import Line2D
        colors=dict(zip(experiment.ARMS,['#777777','#111111','#928144','#418b62','#78a8a3','#3162a0','#9d529a']))
        plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'svg.fonttype':'none'})
        plotted_counts=[1000000] if decision is not None and not decision['transfer_admitted'] else [1000000,4000000]
        fig,axes=plt.subplots(1,len(plotted_counts),figsize=(12,5.4));axes=np.atleast_1d(axes)
        for row in rows:
            axis=axes[plotted_counts.index(row['reference_rows'])]
            base=next(v for v in rows if v['support_rows']==row['support_rows'] and v['reference_rows']==row['reference_rows'] and v['arm']=='bulk12_replay')
            y=100*(row['FFR 1%']-base['FFR 1%'])
            effect=next((v for v in effects if v['scope']=='within-cell' and v['support_rows']==row['support_rows'] and
                v['reference_rows']==row['reference_rows'] and v['candidate']==row['arm'] and v['control']=='bulk12_replay' and v['measure']=='FFR 1%'),None)
            axis.scatter(row['mean_loading_ratio_to_bulk12'],y,color=colors[row['arm']],marker='o' if row['support_rows']==2000000 else '^',s=50,zorder=3)
            if effect:axis.vlines(row['mean_loading_ratio_to_bulk12'],100*effect['ci95_low'],100*effect['ci95_high'],color=colors[row['arm']],alpha=.65,lw=1)
        for axis,count_rows in zip(axes,plotted_counts):
            count=count_rows//1000000
            axis.axhline(0,color='.65',lw=.8);axis.axhline(.3,color='.5',ls=':',lw=.9);axis.axvline(1.,color='.5',ls=':',lw=.9)
            axis.set_title(f'{count}M references');axis.set_xlabel('Mean loading / bulk12');axis.set_ylabel('FFR1 change vs bulk12 (pp)');axis.grid(alpha=.15)
        fig.legend(handles=[Line2D([],[],color=color,marker='o',ls='',label=arm) for arm,color in colors.items()],ncol=3,
            loc='upper center',bbox_to_anchor=(.5,.925),frameon=False,fontsize=9)
        fig.suptitle('Loading fixed quadrants within the original point budget',y=.995,fontsize=14)
        state_note='No 4M transfer is admitted.' if len(plotted_counts)==1 else 'Pending cells stay empty.'
        fig.text(.08,.025,'Circles: actual 2M support. Triangles: actual 4M. Vertical lines: pointwise query-family 95% intervals.\nDotted lines: FFR1 effect threshold and mean loading ceiling. Every candidate query satisfies its own payload bound. '+state_note,fontsize=9,color='.3')
        fig.subplots_adjust(top=.70,bottom=.23,left=.09,right=.98,wspace=.30)
        for ext in ['png','svg']:
            p=ROOT/'delivery'/('anchor-quadrant-loading.'+ext);fig.savefig(p,dpi=170,bbox_inches='tight');figures.append(bind(p))
        plt.close(fig)
    lines=['# Fixed-quadrant loading from inverted anchor context','',f'Observed {now()}. Coordinates and original owner assignments remain fixed. Every candidate stays within the corresponding bulk12 query payload.','',
        'The [strict whole-tile allocation](budgeted-tile-routing.md) missed its effect threshold. This follow-up separates finer loading granularity from a new source-neighbor estimate. The same anchor-derived utility is allocated over complete original owners or fixed quadrants, with both previous local-boundary controls retained.','',
        'The related-literature idea is the inverted hit list in [Sivic and Zisserman’s Video Google](https://www.robots.ox.ac.uk/~vgg/publications/2003/Sivic03/sivic03.pdf), section 6.3. Each reference already has fifteen distinct training anchors. Their incidences are counted by fixed spatial quadrant, yielding an inverted anchor-to-cell index. This adaptation uses neither a new k-means window vocabulary nor the paper’s TF-IDF or image-matching scorer.','',
        'Each original owner is divided at its x/y midpoints into four fixed quadrants; empty quadrants are omitted. The original binary hierarchy is extended below its owner leaves, preserving original node IDs. Exact sibling covers can still request an entire original owner. The full original query owner remains mandatory, so this test changes only additional loading. Explicit quadrant rectangles are retained even when empty branches are compressed in the request hierarchy.','',
        'The source estimate averages the normalized cell-count histograms of the query’s fifteen training anchors. An anchor with no references falls back to its original owner, distributed over quadrants by reference population. The baseline owner-vote mass uses the same population split. Candidates mix 25% or 50% of this inverted context. Whole-owner controls aggregate the identical utility over original owners.','',
        'The frozen conservative allocator has capacity 256. It selects at most seven optional owners or quadrants after subtracting the mandatory original owner’s population. Exact covers coalesce complete siblings. A proposal replaces bulk12 only if its canonical source utility strictly improves; otherwise bulk12 remains. The rounded problem can exclude useful feasible unions, and no original-budget optimality is claimed.','',
        'Only the two quadrant candidates can authorize transfer. Each needs FFR1 gain at least .003 over bulk12 with a strictly positive paired lower bound, other five recall lower bounds at least −.002, every query payload no larger than bulk12, at most twice the mean number of requests, and at most eight requests for any query. A pass admits all seven policies at the other three matched support/reference cells. No 8M extension. Same-utility owner contrasts isolate the granularity effect.','',
        'Transfer: '+('pending initial evaluation.' if decision is None else 'admitted for the complete seven-policy matched roster.' if decision['transfer_admitted'] else 'closed by the frozen initial guards.'),'',
        '| Support | References | Routes | Scores | Gates | Diagnostics |','|---:|---:|---|---|---|---|']
    for state in states:lines.append(f"| {state['support_rows']:,} | {state['reference_rows']:,} | "+' | '.join('Complete' if state[k] else 'Pending' if state['registered'] else 'Not admitted' if decision is not None and not decision['transfer_admitted'] else 'Conditional' for k in ['routes','scores','gate','diagnostics'])+' |')
    if rows:
        lines+=['','| Support / references | Policy | B15 | B250 | B2000 | FFR.01% | FFR.1% | FFR1% | Mean load ratio | Max query ratio | Mean quadrants | Gate |','|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|']
        for row in rows:
            gate='Control' if not row['can_authorize_transfer'] else 'Pending' if row['gate_passed'] is None else 'Pass' if row['gate_passed'] else 'Fail'
            lines.append(f"| {row['support_rows']//1000000}M / {row['reference_rows']//1000000}M | {row['arm']} | "+' | '.join(f'{100*row[k]:.3f}%' for k in LABELS)+f" | {row['mean_loading_ratio_to_bulk12']:.4f} | {row['maximum_per_query_loading_ratio_to_bulk12']:.4f} | {row['mean_marked_leaves']:.3f} | {gate} |")
    if figures:lines+=['','![Payload and recall comparison](anchor-quadrant-loading.png)','']
    if all(s['gate'] for s in states):
        selected=[r for r in rows if r['arm']=='anchor_quadrant050']
        lines+=['Both eligible quadrant settings pass at all four matched support/reference cells. For the primary 50% setting, FFR1 gains over bulk12 span '+
            f"{100*min(e['difference'] for e in effects if e['scope']=='within-cell' and e['candidate']=='anchor_quadrant050' and e['control']=='bulk12_replay' and e['measure']=='FFR 1%'):.2f}–"+
            f"{100*max(e['difference'] for e in effects if e['scope']=='within-cell' and e['candidate']=='anchor_quadrant050' and e['control']=='bulk12_replay' and e['measure']=='FFR 1%'):.2f} percentage points. "+
            'Every query respects its original payload bound. Average request counts rise '+
            f"{100*(min(r['mean_request_ratio_to_bulk12'] for r in selected)-1):.1f}–{100*(max(r['mean_request_ratio_to_bulk12'] for r in selected)-1):.1f}%; B15 stays unchanged. These are coverage gains under a finer loading layout, with a measurable request-count tradeoff.",'']
    if (ROOT/'delivery/anchor-quadrant-windows.md').exists():
        lines+=['[Inspect fixed query examples and one explicitly outcome-selected example](anchor-quadrant-windows.md).','']
    lines+=['','Full-population FFR requests are clipped to the loaded union. When all eligible points are returned, recall equals source-neighbor coverage; that regime measures tile eligibility rather than finer point ranking. Candidate clipping and the exact coverage identity are audited separately. Inverse targets above coverage remain unreachable. Reference density, geometry, corrected tissue and original owner assignments are unchanged and inherited from each bound parent.','',
        'The source-index table separately charges construction, sparse-pair counts and storage. The routing timer includes all seven policies, shared inverted-index reads and allocation together; inherited control routes are read from their frozen artifacts. Solver candidate counts mean owners for owner controls and quadrants for quadrant candidates. Covered-training-anchor counts require the complete original owner; training anchors are not assigned invented fine positions. Point payload, evaluated candidates, hierarchy requests and elapsed latency remain distinct.','',
        '[All six metrics and payload](anchor-quadrant-metrics.csv) · [Paired effects, including same-utility owner controls](anchor-quadrant-effects.csv) · [Candidate clipping and exhausted unions](anchor-quadrant-candidate-budgets.csv) · [Inverse budgets including unreachable targets](anchor-quadrant-inverse-budgets.csv) · [Cohorts and zero-recall tails](anchor-quadrant-cohorts.csv) · [Inverted context and route work](anchor-quadrant-local-context.csv) · [Source-index construction](anchor-quadrant-source-index.csv) · [DP work and fallback](anchor-quadrant-solver-work.csv) · [All charged costs](anchor-quadrant-costs.csv)','',
        '[Frozen intent](../registrations/round41-anchor-quadrant-routing-intent-v1.json) · [Reference-anchor provenance audit](../reports/subtile-reference-anchor-inputs-v1.json) · [Integration and exact scorer qualification](../reports/anchor-quadrant-routing-qualification-v1.json)','',
        'This is exploratory public development after earlier routing outcomes. Pointwise query-family intervals do not correct adaptive selection, multiplicity, source-graph approximation, seeds or datasets. Source utility is a proxy; a higher DP value is not itself a retrieval gain. Support contrasts hold reference/query IDs fixed. The 1M and 4M panels are different reference populations and cannot establish a nested-reference law. Protected/test outcomes remain closed.','']
    document=ROOT/'delivery/anchor-quadrant-routing.md';document.write_text('\n'.join(lines))
    write(ROOT/'reports/anchor-quadrant-routing-delivery-latest.json',dict(status='complete',source=bind(Path(__file__)),inputs=bindings,
        states=states,policy_cells=len(rows),tables=tables,figures=figures,document=bind(document),observed_utc=now()))
    print('R41 delivery',len(rows),'policy cells;',sum(s['scores'] for s in states),'of4score sets.',flush=True)

if __name__=='__main__':run()
