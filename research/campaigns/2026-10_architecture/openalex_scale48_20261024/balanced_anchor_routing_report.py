"""R44 mixture, fine granularity and balanced anchor-coverage comparison."""
from .common import *
from . import balanced_anchor_routing as experiment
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
            indexes.append(dict(support_rows=support*1000000,reference_rows=count,**{k:source[k] for k in ['nonempty_fine_cells','nonempty_parent_quadrants','nonzero_anchor_cell_pairs','reference_anchor_incidences','source_anchors_with_no_references','total_array_bytes','cpu_seconds','elapsed_seconds']}))
        if route:
            contexts.append(dict(support_rows=support*1000000,reference_rows=count,
                selection_cpu_seconds=route['selection_cpu_seconds'],selection_wall_seconds=route['selection_wall_seconds'],
                forest_preparation_and_jit_seconds=route['forest_preparation_and_jit_seconds'],
                total_route_cpu_seconds=route['total_cpu_seconds'],total_route_wall_seconds=route['elapsed_seconds'],
                **{key:value['mean'] for key,value in route['context_distributions'].items()}))
        if route:
            for arm,records in route['solver'].items():
                arrays={k:experiment.inputs.array(v) for k,v in records.items()}
                solvers.append(dict(support_rows=support*1000000,reference_rows=count,arm=arm,
                    **{'mean_'+k:float(v.mean()) for k,v in arrays.items()},
                    maximum_grid_evaluations=int(arrays['grid_evaluations_total'].max()),
                    maximum_distinct_feasible_unions=int(arrays['distinct_feasible_unions_total'].max()),
                    maximum_accepted_steps=int(arrays['accepted_steps'].max())))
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
    for p in sorted((ROOT/'jobs').glob('r44-*/receipt.json')):
        r=read(p);bindings.append(bind(p));costs.append(dict(id=p.parent.name,status=r['status'],wall_seconds=r['wall_seconds'],
            charged_cpu_seconds=r['charged_cpu_seconds'],gpu_stage_seconds=r['gpu_stage_seconds'],receipt=str(p)))
    tables={}
    for key,records in [('metrics',rows),('effects',effects),('inverse-budgets',tails),('cohorts',cohorts),('costs',costs),('local-context',contexts),('candidate-budgets',budgets),('solver-work',solvers),('source-index',indexes)]:
        buf=io.StringIO();w=csv.DictWriter(buf,fieldnames=list(dict.fromkeys(k for r in records for k in r)) or ['status']);w.writeheader();w.writerows(records)
        p=ROOT/'delivery'/('balanced-anchor-'+key+'.csv');p.write_text(buf.getvalue());tables[key]=bind(p)
    figures=[]
    if rows:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        from matplotlib.lines import Line2D
        colors=dict(zip(experiment.ARMS,['#777777','#928144','#3162a0','#418b62','#78a8a3','#a8672b','#9d529a','#b35f73']))
        plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'svg.fonttype':'none'})
        plotted_counts=[1000000] if decision is not None and not decision['transfer_admitted'] else [1000000,4000000]
        fig,axes=plt.subplots(1,len(plotted_counts),figsize=(12,5.4));axes=np.atleast_1d(axes)
        for row in rows:
            axis=axes[plotted_counts.index(row['reference_rows'])]
            base=next(v for v in rows if v['support_rows']==row['support_rows'] and v['reference_rows']==row['reference_rows'] and v['arm']=='priced_fine075_replay')
            y=100*(row['FFR 1%']-base['FFR 1%'])
            effect=next((v for v in effects if v['scope']=='within-cell' and v['support_rows']==row['support_rows'] and
                v['reference_rows']==row['reference_rows'] and v['candidate']==row['arm'] and v['control']=='priced_fine075_replay' and v['measure']=='FFR 1%'),None)
            axis.scatter(row['mean_loading_ratio_to_bulk12'],y,color=colors[row['arm']],marker='o' if row['support_rows']==2000000 else '^',s=50,zorder=3)
            if effect:axis.vlines(row['mean_loading_ratio_to_bulk12'],100*effect['ci95_low'],100*effect['ci95_high'],color=colors[row['arm']],alpha=.65,lw=1)
            if row['arm']=='priced_fine100' and row['mean_request_ratio_to_bulk12']>2:
                axis.annotate(f"Fails mean request cap: {row['mean_request_ratio_to_bulk12']:.3f}× (limit 2×)",
                    (row['mean_loading_ratio_to_bulk12'],y),xytext=(25,28),textcoords='offset points',
                    fontsize=9,color=colors[row['arm']],arrowprops=dict(arrowstyle='-',color=colors[row['arm']]))
        for axis,count_rows in zip(axes,plotted_counts):
            count=count_rows//1000000
            axis.axhline(0,color='.65',lw=.8);axis.axhline(.3,color='.5',ls=':',lw=.9);axis.axvline(1.,color='.5',ls=':',lw=.9)
            axis.set_title(f'{count}M references');axis.set_xlabel('Mean loading / bulk12');axis.set_ylabel('FFR1 change vs fine075 (pp)');axis.grid(alpha=.15)
            axis.set_ylim(top=max(axis.get_ylim()[1],1.2))
        fig.legend(handles=[Line2D([],[],color=color,marker='o',ls='',label=arm) for arm,color in colors.items()],ncol=4,
            loc='upper center',bbox_to_anchor=(.5,.925),frameon=False,fontsize=9)
        fig.suptitle('Mixture weight, fixed granularity and balanced anchor coverage',y=.995,fontsize=14)
        state_note='No 4M transfer is admitted.' if len(plotted_counts)==1 else 'Pending cells stay empty.'
        fig.text(.08,.025,'Circles: actual 2M support. Triangles: actual 4M. Vertical lines: pointwise query-family 95% intervals.\nDotted lines: FFR1 effect threshold and mean loading ceiling. Every candidate query satisfies its own payload bound. '+state_note,fontsize=9,color='.3')
        fig.subplots_adjust(top=.70,bottom=.23,left=.09,right=.98,wspace=.30)
        for ext in ['png','svg']:
            p=ROOT/'delivery'/('balanced-anchor-loading.'+ext);fig.savefig(p,dpi=170,bbox_inches='tight');figures.append(bind(p))
        plt.close(fig)
    lines=['# Balancing coverage across source anchors','',f'Observed {now()}. All reference and query positions and original owners remain fixed.','',
        'The [fine-cell selector](priced-fine-routing.md) passes all four matched cells at mixture weight 75%. This screen separates mixture weight from granularity: coarse variants use weights 75% and 100%, and a fine variant uses 100%. They use the same R42 mixed050 incumbent as the previous fine075 selector. Three replay controls retain bulk12, mixed050 and fine075, with immutable route arrays reused after exact verification.','',
        'The unusual related-literature idea comes from [Frank Kelly’s corrected author manuscript on charging and rate control](https://www.statslab.cam.ac.uk/~frank/elastic.pdf), section 3. Concave log utility motivates covering multiple source-anchor demands. This is a discrete finite-grid heuristic, not the continuous network model, and it inherits no equilibrium, global optimality or proportional-fairness guarantee.','',
        'Each of the fifteen existing training anchors supplies its own normalized distribution H over the fixed fine cells. Their mean must reproduce the earlier inverted context. An anchor with no reference incidence falls back to its original owner population distribution. For coverage c_a of anchor a and original owner-vote mass p, the balanced proxy is .25 p(S) + .75 mean(log(1+c_a/tau))/log(1+1/tau), with tau .1 or1.','',
        'The balanced candidates start from fine075 and make at most three updates. Each update sends the current proxy gradient through the unchanged finite-price allocator. The proposal is accepted only when the actual nonlinear proxy strictly increases; otherwise the procedure stops. Every proposal retains the entire query owner, the original bulk12 point allowance and at most eight hierarchy requests. Proxy improvement does not guarantee retrieval improvement.','',
        'Only fine100 and the two balanced variants can authorize transfer. They require at least .003 additional FFR1 over fine075 with positive paired lower bound; all other five recall lower bounds must be at least -.002 against both fine075 and bulk12. Every query payload must stay at most bulk12, mean requests at most twice bulk12, and maximum requests at eight. Any eligible initial pass admits all eight policies to the remaining three matched cells. No 8M extension.','',
        'Transfer: '+('pending initial evaluation.' if decision is None else 'admitted for the complete matched roster.' if decision['transfer_admitted'] else 'closed by the original initial guards.'),'',
        '| Support | References | Routes | Scores | Gates | Diagnostics |','|---:|---:|---|---|---|---|']
    for state in states:
        lines.append(f"| {state['support_rows']:,} | {state['reference_rows']:,} | "+' | '.join('Complete' if state[k] else 'Pending' if state['registered'] else 'Not admitted' if decision is not None and not decision['transfer_admitted'] else 'Conditional' for k in ['routes','scores','gate','diagnostics'])+' |')
    if rows:
        lines+=['','| Support / references | Policy | B15 | B250 | B2000 | FFR.01% | FFR.1% | FFR1% | Mean load ratio | Mean request ratio | Max query load ratio | Gate |','|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|']
        for row in rows:
            gate='Control' if not row['can_authorize_transfer'] else 'Pending' if row['gate_passed'] is None else 'Pass' if row['gate_passed'] else 'Fail'
            lines.append(f"| {row['support_rows']//1000000}M / {row['reference_rows']//1000000}M | {row['arm']} | "+' | '.join(f'{100*row[k]:.3f}%' for k in LABELS)+f" | {row['mean_loading_ratio_to_bulk12']:.4f} | {row['mean_request_ratio_to_bulk12']:.4f} | {row['maximum_per_query_loading_ratio_to_bulk12']:.4f} | {gate} |")
    if figures:lines+=['','![Loading and recall](balanced-anchor-loading.png)','']
    if (ROOT/'delivery/balanced-anchor-windows.md').exists():
        lines+=['[Inspect fixed query windows and the disclosed largest-gain example](balanced-anchor-windows.md).','']
    lines+=['The existing fine and coarse source indexes are reused without fitting or subdivision. The source-index CSV reports inherited construction work, not new R44 work. Route-array reuse applies only to exact frozen controls. All candidates have separate immutable route arrays and distinct exact-scoring masks.','',
        'FFR requests use the full reference population and are clipped to loaded references. The exhausted-union recall/coverage identity is audited. Inverse targets above source coverage remain unreachable. Density, geometry, tissue and purity are inherited unchanged because no points move. These routing scores measure eligibility and retrieval, not improved global-map geometry.','',
        'The all-policy timer includes shared fine/coarse contexts, fifteen-anchor histogram construction and every new allocator. It excludes prior incumbent construction and inherited source lookup. Forest preparation and JIT loading or compilation are included in total work and recorded separately. No isolated-policy or end-to-end latency claim is made. Balanced solver columns retain actual proxy improvement, attempted/accepted steps and all grid work.','',
        '[Six metrics and loading](balanced-anchor-metrics.csv) · [Paired effects](balanced-anchor-effects.csv) · [Candidate clipping](balanced-anchor-candidate-budgets.csv) · [Inverse budgets](balanced-anchor-inverse-budgets.csv) · [Cohort tails](balanced-anchor-cohorts.csv) · [Context and work](balanced-anchor-local-context.csv) · [Inherited source-index cost](balanced-anchor-source-index.csv) · [Proxy and grid work](balanced-anchor-solver-work.csv) · [Charged scheduler costs](balanced-anchor-costs.csv)','',
        '[Frozen intent](../registrations/round44-balanced-anchor-routing-intent-v1.json) · [Independent qualification](../reports/balanced-anchor-routing-qualification-v1.json)','',
        'This is exploratory public development after R43 outcomes. Pointwise query-family intervals do not correct adaptive selection, multiplicity or seed and dataset variation. Support contrasts retain identical query/reference IDs; 1M and4M reference workloads use different populations and are not a nested-reference scaling law. Protected and test outcomes remain closed.','']
    document=ROOT/'delivery/balanced-anchor-routing.md';document.write_text('\n'.join(lines))
    write(ROOT/'reports/balanced-anchor-routing-delivery-latest.json',dict(status='complete',source=bind(Path(__file__)),inputs=bindings,
        states=states,policy_cells=len(rows),tables=tables,figures=figures,document=bind(document),observed_utc=now()))
    print('R44 delivery',len(rows),'policy cells;',sum(s['scores'] for s in states),'of 4 score sets.',flush=True)

if __name__=='__main__':run()
