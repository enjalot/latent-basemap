"""R52 hierarchical backoff, retrieval/load tradeoffs and prediction scores."""
from .common import *
from . import stacking_routing as experiment
from .global_structure_core import family_summary
import csv
import io
import numpy as np

LABELS=['B15','B250','B2000','FFR 0.01%','FFR 0.1%','FFR 1%']

def run():
    experiment.validate();bindings=[bind(experiment.INTENT),bind(experiment.MASTER),bind(experiment.QUAL)]
    bindings.append(bind(experiment.old.anchor_inputs.AUDIT))
    rows=[];effects=[];tails=[];cohorts=[];costs=[];states=[];contexts=[];budgets=[];solvers=[];indexes=[];pairs={}
    decision_path=experiment.BASE/'transfer-admitted.json';decision=read(decision_path) if decision_path.exists() else None
    policy_erratum=ROOT/'reports/stacking-prediction-policy-label-audit-v1.json'
    if policy_erratum.exists():bindings.append(bind(policy_erratum))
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
                eligible=arrays['eligible_validation_anchors']>0
                summaries={'mean_'+k:float(v.mean()) for k,v in arrays.items()}
                for key in ['flat_validation_Brier','stacked_validation_Brier','validation_Brier_gain','quadratic_curvature']:
                    summaries['mean_'+key]=float(arrays[key][eligible].mean()) if eligible.any() else None
                weights=arrays['optional_mixture_weight']
                solvers.append(dict(support_rows=support*1000000,reference_rows=count,arm=arm,**summaries,
                    queries_with_defined_source_validation=int(eligible.sum()),undefined_source_validation_fraction=float((~eligible).mean()),
                    fraction_flat_endpoint=float((weights==0).mean()),fraction_optional_endpoint=float((weights==1).mean()),
                    optional_weight_q50=float(np.quantile(weights,.5)),optional_weight_q95=float(np.quantile(weights,.95)),
                    maximum_grid_evaluations=int(arrays['grid_evaluations'].max()),
                    maximum_distinct_feasible_unions=int(arrays['distinct_feasible_unions'].max())))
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
    for p in sorted((ROOT/'jobs').glob('r52-*/receipt.json')):
        r=read(p);bindings.append(bind(p));costs.append(dict(id=p.parent.name,status=r['status'],wall_seconds=r['wall_seconds'],
            charged_cpu_seconds=r['charged_cpu_seconds'],gpu_stage_seconds=r['gpu_stage_seconds'],receipt=str(p)))
    tables={}
    for key,records in [('metrics',rows),('effects',effects),('inverse-budgets',tails),('cohorts',cohorts),('costs',costs),('local-context',contexts),('candidate-budgets',budgets),('solver-work',solvers),('source-index',indexes)]:
        buf=io.StringIO();w=csv.DictWriter(buf,fieldnames=list(dict.fromkeys(k for r in records for k in r)) or ['status']);w.writeheader();w.writerows(records)
        p=ROOT/'delivery'/('stacking-'+key+'.csv');p.write_text(buf.getvalue());tables[key]=bind(p)
    predictions=[];prediction_effects=[];prediction_work=[]
    for support,count in experiment.CASES:
        c=experiment.case(support,count)
        if not c['predictive'].exists():continue
        d=read(c['predictive']);assert d['status']=='complete' and d['master']==bind(experiment.MASTER)
        assert d['no_selection_or_gate_change'];bindings.append(bind(c['predictive']))
        prediction_work.append(dict(support_rows=support*1000000,reference_rows=count,
            CPU_seconds=d['CPU_seconds'],elapsed_seconds=d['elapsed_seconds'],report=str(c['predictive'])))
        for record in d['records']:
            a=experiment.inputs.array(d['arrays'][record['arm']]);assert a.shape==(4096,len(d['fields']))
            np.testing.assert_allclose(a.mean(0),[record['means'][k] for k in d['fields']],rtol=0,atol=2e-14)
            predictions.append(dict(support_rows=support*1000000,reference_rows=count,arm=record['arm'],**record['means']))
            for baseline,paired in record['paired'].items():
                for j,field in enumerate(d['fields']):
                    prediction_effects.append(dict(support_rows=support*1000000,reference_rows=count,
                        candidate=record['arm'],control=baseline,measure=field,difference=paired['mean'][j],
                        ci95_low=paired['ci95'][0][j],ci95_high=paired['ci95'][1][j]))
    for key,records in [('prediction',predictions),('prediction-effects',prediction_effects),('prediction-work',prediction_work)]:
        p=ROOT/'delivery'/('stacking-'+key+'.csv')
        with p.open('w',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in records for k in r)) or ['status'])
            writer.writeheader();writer.writerows(records)
        tables[key]=bind(p)
    figures=[]
    if rows:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        from matplotlib.lines import Line2D
        plt.rcParams.update({'font.size':9,'axes.spines.top':False,'axes.spines.right':False,'svg.fonttype':'none'})
        colors=dict(zip(experiment.ARMS,['#888888','#aa9353','#3465a4','#64a78a','#c47736','#704c9b','#cf5d70']))
        counts=sorted(set(r['reference_rows'] for r in rows));fig,axes=plt.subplots(1,len(counts),figsize=(12,5.5),squeeze=False)
        for r in rows:
            ax=axes[0,counts.index(r['reference_rows'])]
            baseline=next(v for v in rows if v['support_rows']==r['support_rows'] and v['reference_rows']==r['reference_rows'] and v['arm']=='posterior_tau2_replay')
            x=r['mean_request_ratio_to_bulk12'];y=100*(r['FFR 1%']-baseline['FFR 1%'])
            marker='o' if r['support_rows']==2000000 else '^'
            ax.scatter(x,y,color=colors[r['arm']],marker=marker,s=52,zorder=3)
            if r['arm'] in experiment.SOURCE_ARMS and r['gate_passed'] is False:
                ax.scatter(x,y,facecolors='none',edgecolors='#a42222',marker=marker,s=130,lw=1.2,zorder=4)
            e=next((v for v in effects if v['scope']=='within-cell' and v['support_rows']==r['support_rows'] and
                v['reference_rows']==r['reference_rows'] and v['candidate']==r['arm'] and v['control']=='posterior_tau2_replay' and v['measure']=='FFR 1%'),None)
            if e:ax.vlines(x,100*e['ci95_low'],100*e['ci95_high'],color=colors[r['arm']],lw=1)
        for ax,n in zip(axes[0],counts):
            ax.axhline(.1,ls=':',color='.45');ax.axvline(2,ls=':',color='.45');ax.axhline(0,color='.7',lw=.7)
            ax.set(title=f'{n//1000000}M references',xlabel='Mean requests / bulk12',ylabel='FFR1 gain over flat tau2 (percentage points)')
            ax.grid(alpha=.15)
        fig.suptitle('Can source-anchor validation choose useful spatial smoothing?',y=.99,fontsize=14)
        fig.legend(handles=[Line2D([],[],marker='o',ls='',color=v,label=k) for k,v in colors.items()],ncol=3,
            loc='upper center',bbox_to_anchor=(.5,.935),frameon=False,fontsize=9)
        fig.text(.08,.035,'Circles: 2M support. Triangles: 4M. Red outline: any original gate fails.\nVertical lines: pointwise query-family intervals. Dotted lines: request and FFR1 thresholds. All six recall guards remain active.',fontsize=9,color='.3')
        fig.subplots_adjust(left=.09,right=.98,bottom=.23,top=.70,wspace=.30)
        for ext in ['png','svg']:
            p=ROOT/'delivery'/('stacking-routing.'+ext);fig.savefig(p,dpi=170,bbox_inches='tight');figures.append(bind(p))
        plt.close(fig)
    lines=['# Choosing spatial smoothing from source-anchor validation',
        '',
        'R50 exposed a prediction loss concentrated inside mandatory tiles. R51 preserved owner mass but its fixed optional-tree variants lost retrieval against flat tau2. This experiment estimates a separate mixture weight for each query, using only its existing source-anchor incidence information. The reference map, original owners and query positions remain fixed.',
        '',
        'The related idea is simplex stacking with leave-one-out proper scores in [Yao, Vehtari, Simpson and Gelman (2018), sections 1.3 and 2.1](https://arxiv.org/pdf/1704.02030). This adaptation combines two fixed incidence predictors. It uses no posterior sampling or PSIS. Anchor neighborhoods overlap, so its source-validation scores are not independent generalization estimates or calibrated probabilities.',
        '',
        'The two component predictions are the established flat tau2 model and the fixed optional-tree posterior mean at concentration .5. They have identical owner probabilities. For each of the fifteen source anchors, the other fourteen anchors supply a prediction, and the withheld anchor’s incidence histogram supplies the validation target. Zero-degree targets are excluded.',
        '',
        'The ordinary variant minimizes expected categorical Brier over all cells. The primary variant uses only cells outside the original mandatory owner, normalizing each prediction and target within that region. It excludes folds with zero target or predicted outside mass. This tests which validation target helps the actual selection decision.',
        '',
        'For differences d between optional and flat leave-one-out predictions, A = mean(sum(d²)) and B = mean(sum(d × (target − flat))). The optional weight is clip(B/A, 0, 1), with zero weight if A is zero or no eligible folds remain. This scalar then mixes the complete fifteen-anchor predictions. No evaluation-query truth enters selection.',
        '',
        'All seven policies use the original finite-price allocator, fine075 incumbent, mandatory complete owner, per-query bulk12 payload ceiling and maximum eight coalesced requests. Five policies are fixed controls; only the two new stacking policies can authorize transfer. Qualification replays all five controls on 32 known queries, and the fixed optional control replays every earlier initial-cell score array before gate publication.',
        '',
        'The gates are unchanged from R51: at least .001 FFR1 gain over tau2 with a positive paired lower bound, the original .003 gain over fine075, and the other five-budget noninferiority and loading/request guards. A new-policy pass admits all seven policies to the remaining three matched support/reference cells. No 8M extension.',
        '',
        'Transfer: '+('pending initial evaluation.' if decision is None else 'admitted to all three remaining matched cells.' if decision['transfer_admitted'] else 'closed by the initial guards.'),'',
        '| Support | References | Routes | Scores | Gates | Retrieval diagnostics | Prediction diagnostics |',
        '|---:|---:|---|---|---|---|---|']
    for state,(support,count) in zip(states,experiment.CASES):
        def status(done):
            return 'Complete' if done else 'Pending' if state['registered'] else 'Not admitted' if decision is not None and not decision['transfer_admitted'] else 'Conditional'
        lines.append(f"| {support}M | {count//1000000}M | "+' | '.join(status(state[k]) for k in ['routes','scores','gate','diagnostics'])+' | '+status(experiment.case(support,count)['predictive'].exists())+' |')
    if rows:
        lines+=['','| Support / refs | Policy | B15 | B250 | B2000 | FFR.01% | FFR.1% | FFR1% | Load / bulk | Requests / bulk | Gate |',
            '|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|']
        for r in rows:
            gate='Control' if not r['can_authorize_transfer'] else 'Pending' if r['gate_passed'] is None else 'Pass' if r['gate_passed'] else 'Fail'
            lines.append(f"| {r['support_rows']//1000000}M / {r['reference_rows']//1000000}M | {r['arm']} | "+
                ' | '.join(f'{100*r[k]:.3f}%' for k in LABELS)+f" | {r['mean_loading_ratio_to_bulk12']:.4f} | {r['mean_request_ratio_to_bulk12']:.4f} | {gate} |")
    if figures:lines+=['','![Request cost and FFR1 gain](stacking-routing.png)']
    if solvers:
        lines+=['','| Support / refs | Policy | Mean optional weight | Flat endpoint | Optional endpoint | Defined source validation | Mean source-validation Brier gain |',
            '|---|---|---:|---:|---:|---:|---:|']
        for r in solvers:
            if r['arm'] not in experiment.SOURCE_ARMS:continue
            gain=r['mean_validation_Brier_gain'];label='Unavailable' if gain is None else f'{gain:.6f}'
            lines.append(f"| {r['support_rows']//1000000}M / {r['reference_rows']//1000000}M | {r['arm']} | {r['mean_optional_mixture_weight']:.4f} | {100*r['fraction_flat_endpoint']:.2f}% | {100*r['fraction_optional_endpoint']:.2f}% | {r['queries_with_defined_source_validation']}/4096 | {label} |")

    lines+=['','The source prediction diagnostics are descriptive and cannot change these gates. True source-top15 fractional mass is normalized by15 and aggregated into the frozen fine cells. The expected categorical Brier score is 1 + sum(p²) − 2sum(pq); lower is better. Capped cross-entropy uses log(max(p,1e−12)), with zero-predicted true mass reported separately. Entropy and predicted mass outside the original query owner describe the allocation proxy. Only compact per-query metrics are stored.','']
    if policy_erratum.exists():
        lines+=['The [descriptive-definition metadata audit](../reports/stacking-prediction-policy-label-audit-v1.json) corrects a copied R51 policy list in the frozen R52 definition. The frozen R52 intent, runtime core, all five output arrays and the rows below contain the intended R52 policies. Numerical diagnostics, routing and gates are unchanged.','']
    if predictions:
        lines+=['| Support / refs | Policy | Expected Brier | Capped cross-entropy | Unsupported true mass | Entropy | Outside-owner predicted mass |',
            '|---|---|---:|---:|---:|---:|---:|']
        for r in predictions:
            lines.append(f"| {r['support_rows']//1000000}M / {r['reference_rows']//1000000}M | {r['arm']} | "+' | '.join(f'{r[k]:.6f}' for k in
                ['expected_categorical_Brier','capped_cross_entropy','zero_predicted_truth_mass','entropy','predicted_mass_outside_original_owner'])+' |')
    lines+=['','All six retrieval budgets retain full-reference FFR denominators and exact cutoff ties. Candidate clipping, inverse-budget attainability, zero-recall cohorts, loading/request tails and source-distance excess stay visible. Density and broad geometry are inherited from the unchanged map; better selection does not demonstrate improved geometry.','',
        'Routing timers include all seven policies, shared context, both component predictions, source-anchor validation and allocation. Source-index construction, inherited lookup and incumbent construction remain separate. Prediction reconstruction has its own measured CPU job. Solver summaries include mixture weights, defined validation counts and validation losses restricted to queries with at least one eligible fold. Undefined losses are blank, with their missingness retained; all such queries fall back to flat tau2 and remain in retrieval. These timers do not establish isolated-policy or end-to-end latency.','',
        ' · '.join(f'[{key}](stacking-{key}.csv)' for key in tables),'',
        '[Frozen intent](../registrations/round52-stacking-routing-intent-v1.json) · [Qualification](../reports/stacking-routing-qualification-v1.json) · [Prior flat pseudocount study](anchor-pseudocount-routing.md)','',
        'Pointwise public-development query-family intervals do not correct adaptive selection, multiplicity, seed or dataset variation. The matched support contrasts hold query/reference identities fixed; the1M and4M reference cells use different populations and are not a nested-reference scaling law. Protected and test outcomes remain closed.','']
    document=ROOT/'delivery/stacking-routing.md';document.write_text('\n'.join(lines))
    write(ROOT/'reports/stacking-routing-delivery-latest.json',dict(status='complete',source=bind(__file__),inputs=bindings,
        states=states,policy_cells=len(rows),prediction_cells=len(predictions),tables=tables,figures=figures,document=bind(document),observed_utc=now()))
    print('R52 delivery:',len(rows),'retrieval cells,',len(predictions),'prediction cells.',flush=True)


if __name__=='__main__':run()
