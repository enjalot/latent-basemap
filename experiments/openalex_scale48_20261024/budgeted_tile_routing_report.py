"""R40 complete-policy retrieval, loading, local context and tail comparison."""
from .common import *
from . import budgeted_tile_routing as experiment
from .global_structure_core import family_summary
import csv
import io
import numpy as np

LABELS=['B15','B250','B2000','FFR 0.01%','FFR 0.1%','FFR 1%']

def run():
    experiment.validate();bindings=[bind(experiment.INTENT),bind(experiment.MASTER),bind(experiment.QUAL)]
    supplemental=ROOT/'reports/budgeted-tile-routing-core-qualification-v1.json'
    if supplemental.exists():bindings.append(bind(supplemental))
    rows=[];effects=[];tails=[];cohorts=[];costs=[];states=[];contexts=[];budgets=[];solvers=[];pairs={}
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
                for baseline in experiment.ARMS[:3]:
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
    for p in sorted((ROOT/'jobs').glob('r40-*/receipt.json')):
        r=read(p);bindings.append(bind(p));costs.append(dict(id=p.parent.name,status=r['status'],wall_seconds=r['wall_seconds'],
            charged_cpu_seconds=r['charged_cpu_seconds'],gpu_stage_seconds=r['gpu_stage_seconds'],receipt=str(p)))
    tables={}
    for key,records in [('metrics',rows),('effects',effects),('inverse-budgets',tails),('cohorts',cohorts),('costs',costs),('local-context',contexts),('candidate-budgets',budgets),('solver-work',solvers)]:
        buf=io.StringIO();w=csv.DictWriter(buf,fieldnames=list(dict.fromkeys(k for r in records for k in r)) or ['status']);w.writeheader();w.writerows(records)
        p=ROOT/'delivery'/('budgeted-tile-'+key+'.csv');p.write_text(buf.getvalue());tables[key]=bind(p)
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
        fig.suptitle('Allocating complete tiles within the original point budget',y=.995,fontsize=14)
        state_note='No4M transfer is admitted.' if len(plotted_counts)==1 else 'Pending cells stay empty.'
        fig.text(.08,.025,'Circles: actual 2M support. Triangles: actual 4M. Vertical lines: pointwise query-family 95% intervals.\nDotted lines: FFR1 effect threshold and mean loading ceiling. Every candidate query satisfies its own payload bound. '+state_note,fontsize=9,color='.3')
        fig.subplots_adjust(top=.70,bottom=.23,left=.09,right=.98,wspace=.30)
        for ext in ['png','svg']:
            p=ROOT/'delivery'/('budgeted-tile-loading.'+ext);fig.savefig(p,dpi=170,bbox_inches='tight');figures.append(bind(p))
        plt.close(fig)
    lines=['# Complete-tile selection under a strict point budget','',f'Observed {now()}. Every selected tile and every coordinate stays fixed. A query may load a different number of complete leaves, but each budget candidate must stay within that query’s original bulk12 payload and at most eight leaves.','',
        'The [local-boundary experiment](local-neighbor-routing.md) improved source-neighbor coverage with 2–3.5% more mean loading. This round asks whether source context can improve selection under the original per-query point budget. Both local-boundary weights remain explicit quality/cost controls.','',
        'The related idea is post-compression allocation among independent spatial blocks in [Taubman’s EBCOT paper](https://www.ee.nthu.edu.tw/~cwlin/courses/multimedia/notes/EBCOT.pdf), page1159, sectionI.A. Here complete tiles are the fixed blocks, loaded reference rows are the resource cost, and source-only owner mass is the utility. This is not an image coder, and no image rate-distortion or original-budget optimality guarantee is assumed. The paper’s page1159 was available through indexed primary text; direct PDF downloads timed out.','',
        'Each candidate uses original training-anchor votes mixed with 25% or 50% local boundary context, computed exactly as in R39. The mandatory owner’s population is subtracted from the original bulk12 payload. Each other positive-utility owner is assigned conservative integer cost ceil(population × U / remaining budget), at capacity U=128 or256. A bounded 0-1 dynamic program permits at most seven extra leaves. All positive feasible owners are considered.','',
        'Owner IDs are processed in ascending order; equal DP values retain earlier states. Final states rank by utility, then fewer leaves, then lower rounded cost. After backtracking, canonical ascending-owner sums compare the proposal with the original bulk12 union. Only a strict proxy gain changes the route; otherwise the original union is retained. Integer rounding guarantees feasibility but can exclude useful feasible unions. The alpha-zero budget arm is a diagnostic control and cannot authorize transfer.','',
        'The initial quality gate requires FFR1 gain at least .003 over bulk12 with a strictly positive paired lower bound; all five other recall lower bounds must be at least −.002. Every query’s payload must be no larger than its bulk12 payload and every union at most eight leaves. Any of the three context candidates passing all guards admits all seven policies at the remaining three matched cells. No8M extension. Comparisons with both unrestricted local-boundary controls remain in the tables and do not change that predeclared rule.','',
        'Transfer: '+('pending initial evaluation.' if decision is None else 'admitted for the complete seven-policy matched roster.' if decision['transfer_admitted'] else 'closed by the frozen initial guards.'),'',
        '| Support | References | Routes | Scores | Gates | Diagnostics |','|---:|---:|---|---|---|---|']
    for state in states:lines.append(f"| {state['support_rows']:,} | {state['reference_rows']:,} | "+' | '.join('Complete' if state[k] else 'Pending' if state['registered'] else 'Not admitted' if decision is not None and not decision['transfer_admitted'] else 'Conditional' for k in ['routes','scores','gate','diagnostics'])+' |')
    if rows:
        lines+=['','| Support / references | Policy | B15 | B250 | B2000 | FFR.01% | FFR.1% | FFR1% | Mean load ratio | Max query ratio | Mean leaves | Gate |','|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|']
        for row in rows:
            gate='Control' if not row['can_authorize_transfer'] else 'Pending' if row['gate_passed'] is None else 'Pass' if row['gate_passed'] else 'Fail'
            lines.append(f"| {row['support_rows']//1000000}M / {row['reference_rows']//1000000}M | {row['arm']} | "+' | '.join(f'{100*row[k]:.3f}%' for k in LABELS)+f" | {row['mean_loading_ratio_to_bulk12']:.4f} | {row['maximum_per_query_loading_ratio_to_bulk12']:.4f} | {row['mean_marked_leaves']:.3f} | {gate} |")
    if figures:lines+=['','![Payload and recall comparison](budgeted-tile-loading.png)','']
    lines+=['','Full-population FFR requests are clipped to the loaded union. When all eligible points are returned, recall equals source-neighbor coverage; that regime measures tile eligibility rather than finer point ranking. Candidate clipping and the exact coverage identity are audited separately. Inverse targets above coverage remain unreachable. Reference density, geometry, corrected tissue and original owner assignments are unchanged and inherited from each bound parent.','',
        'The routing timer includes all seven policies, local graph gathers and DP work together. The solver table records candidate owners, state proposals, utility changes and fallback fractions. Existing graph construction, source-anchor lookup and parent layouts remain prerequisites. Point payload, evaluated candidates, hierarchical requests and elapsed latency are distinct quantities.','',
        '[All six metrics and payload](budgeted-tile-metrics.csv) · [Paired effects against three controls](budgeted-tile-effects.csv) · [Candidate clipping and exhausted unions](budgeted-tile-candidate-budgets.csv) · [Inverse budgets including unreachable targets](budgeted-tile-inverse-budgets.csv) · [Cohorts and zero-recall tails](budgeted-tile-cohorts.csv) · [Graph context and route work](budgeted-tile-local-context.csv) · [DP work and fallback](budgeted-tile-solver-work.csv) · [All charged costs](budgeted-tile-costs.csv)','',
        '[Frozen intent](../registrations/round40-budgeted-tile-routing-intent-v1.json) · [Exhaustive allocator qualification](../reports/budgeted-tile-routing-core-qualification-v1.json) · [Integration and exact scorer qualification](../reports/budgeted-tile-routing-qualification-v1.json)','',
        'This is exploratory public development after earlier routing outcomes. Pointwise query-family intervals do not correct adaptive selection, multiplicity, source-graph approximation, seeds or datasets. Source utility is a proxy; a higher DP value is not itself a retrieval gain. Support contrasts hold reference/query IDs fixed. The1M and4M panels are different reference populations and cannot establish a nested-reference law. Protected/test outcomes remain closed.','']
    document=ROOT/'delivery/budgeted-tile-routing.md';document.write_text('\n'.join(lines))
    write(ROOT/'reports/budgeted-tile-routing-delivery-latest.json',dict(status='complete',source=bind(Path(__file__)),inputs=bindings,
        states=states,policy_cells=len(rows),tables=tables,figures=figures,document=bind(document),observed_utc=now()))
    print('R40 delivery',len(rows),'policy cells;',sum(s['scores'] for s in states),'of4score sets.',flush=True)

if __name__=='__main__':run()
