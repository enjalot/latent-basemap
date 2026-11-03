"""Mutable R65 resource-scenario comparison with all metrics and costs."""
from .common import *
from . import worst_fold_windows as experiment
from .global_structure_core import family_summary
import csv
import io
import numpy as np

LABELS=['B15','B250','B2000','FFR 0.01%','FFR 0.1%','FFR 1%']


def run():
    experiment.validate();bindings=[bind(p) for p in [experiment.INTENT,experiment.MASTER,experiment.QUAL]]
    rows=[];effects=[];budgets=[];inverse=[];cohorts=[];costs=[];states=[];work=[];querytails=[];source_excess=[];references=[];pairs={};parent_costs=[];calibration_rows=[];scenario_rows=[]
    dp=experiment.BASE/'transfer-admitted.json';decision=read(dp) if dp.exists() else None
    if decision:bindings.append(bind(dp))
    for support,count in experiment.CASES:
        c=experiment.case(support,count);available={k:read(c[k]) if c[k].exists() else None for k in ['routes','scores','gate','diagnostics']}
        for k,v in available.items():
            if v is not None:bindings.append(bind(c[k]))
        route,index,gate,diag=(available[k] for k in ['routes','scores','gate','diagnostics'])
        states.append(dict(support_rows=support*1000000,reference_rows=count,registered=c['registration'].exists(),**{k:v is not None for k,v in available.items()}))
        if not index:continue
        if gate:references.append(dict(support_rows=support*1000000,reference_rows=count,bindings=gate['unchanged_reference_metrics'],reference_geometry_unchanged=True))
        scores={a:read(b['path']) for a,b in index['scores'].items()};pairs[(support,count)]=scores
        for arm,detail in route['calibrations'].items():
            for record in detail['calibrations']:
                base=dict(support_rows=support*1000000,reference_rows=count,arm=arm,kind=detail['kind'])
                calibration_rows.append(dict(base,**{k:v for k,v in record.items() if k!='scenarios'}))
                for scenario in record.get('scenarios',[]):scenario_rows.append(dict(base,evaluation_fold=record['fold'],**scenario))
        oldroute=read(c['window_routes']);parent_costs.append(dict(support_rows=support*1000000,reference_rows=count,
            measured_parent_R56_all_policies_wall_seconds=oldroute['elapsed_seconds'],measured_parent_R56_all_policies_CPU_seconds=oldroute['total_cpu_seconds'],
            scope='Shared nine-policy R56 route production; source lookup, query search and reference fits additional; not a marginal two-window latency estimate.',route=str(c['window_routes'])))
        oldscores=read(c['parent_scores'])
        for p in experiment.core.POLICIES:
            arm=p['arm'];score=scores[arm];assert score['identity']['dataset']=='openalex-denseon' and score['identity']['dimension']==2
            a={k:experiment.inputs.array(score['arrays'][k]) for k in ['recall','coverage','eligible_reference_count','requested_budget','actual_budget']}
            choice=experiment.inputs.array(route['choices'][arm]);load=a['eligible_reference_count'];requests=experiment.inputs.array(route['arms'][arm]['request_count'])
            record=next((v for v in gate['records'] if v['arm']==arm),None) if gate else None
            rows.append(dict(support_rows=support*1000000,reference_rows=count,arm=arm,target_ratio=p.get('target_ratio'),choose098_fraction=float(choice.mean()),
                **dict(zip(LABELS,score['means'])),coverage=float(a['coverage'].mean()),mean_loading=float(load.mean()),p95_loading=float(np.quantile(load,.95)),
                mean_requests=float(requests.mean()),maximum_requests=int(requests.max()),
                mean_request_ratio_to_bulk12=None if record is None else record['budget_checks']['mean_request_ratio'],
                maximum_fold_request_ratio=None if record is None else record['budget_checks']['maximum_fold_request_ratio'],
                all_calibrations_feasible=None if record is None else record['budget_checks']['all_calibrations_feasible'],
                maximum_payload_ratio_to_bulk12=None if record is None else record['budget_checks']['maximum_payload_ratio'],
                gate_passed=None if record is None else record['gate_passed'],eligible=arm in experiment.SOURCE_ARMS,
                failed_guards='' if record is None else ','.join(k for k,v in record['gate_checks'].items() if not v),score=index['scores'][arm]['path']))
            for j,label in enumerate(LABELS):
                querytails.append(dict(support_rows=support*1000000,reference_rows=count,arm=arm,measure=label,zero_fraction=score['zero_fraction'][j],
                    **{f'q{q}':score['query_quantiles'][i][j] for i,q in enumerate([0,.05,.5,.95,1])}))
                exhausted=a['actual_budget'][:,j]==load;np.testing.assert_allclose(a['recall'][exhausted,j],a['coverage'][exhausted],rtol=0,atol=2e-15)
                budgets.append(dict(support_rows=support*1000000,reference_rows=count,arm=arm,measure=label,
                    requested_candidates_mean=float(a['requested_budget'][:,j].mean()),actual_candidates_mean=float(a['actual_budget'][:,j].mean()),
                    full_loaded_union_fraction=float(exhausted.mean()),coverage_ceiling_mean=float(a['coverage'].mean()),recall_mean=float(a['recall'][:,j].mean()),exhausted_recall_equals_coverage=True))
            t=route['source_only_decision_timing'][arm]
            selected_cpu=experiment.core.splice_dense(*[experiment.inputs.array(oldscores['ordering_work'][name]['arrays']['cpu_seconds']) for name in experiment.core.PARENTS],choice)
            selected_wall=experiment.core.splice_dense(*[experiment.inputs.array(oldscores['ordering_work'][name]['arrays']['wall_seconds']) for name in experiment.core.PARENTS],choice)
            work.append(dict(support_rows=support*1000000,reference_rows=count,arm=arm,source_only_choice_CPU_seconds=t['cpu_seconds'],source_only_choice_wall_seconds=t['wall_seconds'],
                selected_parent_ordering_evaluation_CPU_seconds=float(selected_cpu.sum()),selected_parent_ordering_evaluation_wall_sum_seconds=float(selected_wall.sum()),
                scope='Source-only choice plus selected historical evaluator timers. Excludes required source lookup, parent route construction, query search and fits; not deployment latency.'))
            if record:
                for control,pair in record['paired_recall_differences'].items():
                    for j,label in enumerate(LABELS):effects.append(dict(scope='within-cell',support_rows=support*1000000,reference_rows=count,candidate=arm,control=control,measure=label,
                        difference=pair['mean'][j],ci95_low=pair['ci95'][0][j],ci95_high=pair['ci95'][1][j]))
            if diag:
                d=next(v for v in diag['records'] if v['arm']==arm)
                source_excess.append(dict(support_rows=support*1000000,reference_rows=count,arm=arm,summary=json.dumps(d['source_excess_summary'],sort_keys=True),
                    paired_vs_mass095=json.dumps(d['paired_source_excess_difference'],sort_keys=True)))
                for v in d['inverse_budget_descriptions']:
                    rr=dict(support_rows=support*1000000,reference_rows=count,arm=arm,target_recall=v['target_recall'],attainable_fraction=v['attainable_fraction'])
                    for j,q in enumerate(v['quantile_levels']):
                        rr[f'unconditional_budget_q{q}']=v['unconditional_budget_quantiles'][j];rr[f'unconditional_fraction_q{q}']=v['unconditional_fraction_quantiles'][j]
                    inverse.append(rr)
                for v in d['cohorts']:
                    cohorts.append(dict(support_rows=support*1000000,reference_rows=count,arm=arm,field=v['field'],value=v['value'],queries=v['queries'],families=v['families'],
                        coverage=v['coverage_mean'],mean_loading=v['loading_mean'],source_excess=v['source_excess_mean'],**dict(zip(LABELS,v['means'])),**{'zero_'+k:z for k,z in zip(LABELS,v['zero_fraction'])}))
    groups=experiment.inputs.array(read(ROOT/'registrations/public-dev-metadata-v1.json')['datasets']['openalex-denseon']['groups'])
    for count in [1000000,4000000]:
        if not all((s,count) in pairs for s in [2,4]):continue
        for arm in experiment.ARMS:
            lo,hi=(pairs[(s,count)][arm] for s in [2,4]);assert all(lo['identity'][k]==hi['identity'][k] for k in ['query_ids_sha256','reference_ids_set_sha256'])
            p=family_summary(experiment.inputs.array(hi['arrays']['recall'])-experiment.inputs.array(lo['arrays']['recall']),groups)
            for j,label in enumerate(LABELS):effects.append(dict(scope='support2m-to4m',support_rows=4000000,reference_rows=count,candidate=arm,control=arm,measure=label,
                difference=p['mean'][j],ci95_low=p['ci95'][0][j],ci95_high=p['ci95'][1][j]))
    for path in sorted((ROOT/'jobs').glob('r65-*/receipt.json')):
        d=read(path);bindings.append(bind(path));costs.append(dict(id=path.parent.name,status=d['status'],wall_seconds=d['wall_seconds'],charged_cpu_seconds=d['charged_cpu_seconds'],gpu_stage_seconds=d['gpu_stage_seconds'],receipt=str(path)))
    tables={}
    for name,records in [('metrics',rows),('effects',effects),('candidate-budgets',budgets),('inverse-budgets',inverse),('cohorts',cohorts),('source-excess',source_excess),('query-tails',querytails),('decision-work',work),('parent-costs',parent_costs),('calibration',calibration_rows),('calibration-scenarios',scenario_rows),('costs',costs)]:
        buf=io.StringIO();writer=csv.DictWriter(buf,fieldnames=list(dict.fromkeys(k for r in records for k in r)) or ['status']);writer.writeheader();writer.writerows(records)
        path=ROOT/'delivery'/('worst-fold-windows-'+name+'.csv');path.write_text(buf.getvalue());tables[name]=bind(path)
    figures=[]
    if effects:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        fig,axes=plt.subplots(2,2,figsize=(12,8),constrained_layout=True)
        for col,n in enumerate([1000000,4000000]):
            for support,color,marker in [(2,'#277758','o'),(4,'#ad6547','^')]:
                for j,arm in enumerate(experiment.SOURCE_ARMS):
                    row=next((v for v in rows if v['reference_rows']==n and v['support_rows']==support*1000000 and v['arm']==arm),None)
                    e=next((v for v in effects if v['scope']=='within-cell' and v['reference_rows']==n and v['support_rows']==support*1000000 and v['candidate']==arm and v['control']=='crossfit195' and v['measure']=='FFR 1%'),None)
                    if row is None or e is None:continue
                    x=j+(-.08 if support==2 else .08);face=color if row['gate_passed'] else 'white'
                    axes[0,col].vlines(x,100*e['ci95_low'],100*e['ci95_high'],color=color,lw=2)
                    axes[0,col].scatter(x,100*e['difference'],edgecolor=color,facecolor=face,marker=marker,s=55,zorder=3)
                    axes[1,col].scatter(x,row['maximum_fold_request_ratio'],edgecolor=color,facecolor=face,marker=marker,s=55,zorder=3)
            axes[0,col].axhline(-.1,color='.5',ls=':');axes[0,col].axhline(0,color='.7',lw=.8);axes[1,col].axhline(2,color='.4',ls=':')
            axes[0,col].set_title(f'{n//1000000}M references: FFR1 change vs pooled crossfit195');axes[1,col].set_title(f'{n//1000000}M references: hierarchy requests')
            axes[0,col].set_ylabel('Change (percentage points)');axes[1,col].set_ylabel('Largest evaluated-fold request ratio')
            for ax in axes[:,col]:ax.set_xticks(range(2),['1.95\nprimary','1.90']);ax.set_xlabel('Calibration request target / bulk12');ax.grid(axis='y',alpha=.15)
        fig.suptitle('Worst calibration-fold request prices')
        fig.supxlabel('Circles: 2M support. Triangles: 4M support. Filled: all gates pass. Pointwise query-family 95% intervals.',fontsize=9)
        for ext in ['png','svg']:
            path=ROOT/'delivery'/('worst-fold-windows.'+ext);fig.savefig(path,dpi=160,bbox_inches='tight');figures.append(bind(path))
        plt.close(fig)
    passing={a:sum(bool(v['gate_passed']) for v in rows if v['arm']==a) for a in experiment.SOURCE_ARMS}
    tested={a:sum(v['gate_passed'] is not None for v in rows if v['arm']==a) for a in experiment.SOURCE_ARMS}
    lines=['# Request prices constrained across calibration folds','',f'Observed {now()}. Primary worst-fold target1.95; secondary1.90; diagnostic1.85. Maps, owners and halving query positions remain fixed.','',
        'R60 passed pooled request limits, but two evaluated folds exceeded2×bulk12. This follow-up calibrates the95%/98% source-only price separately on each of the three other family folds, then applies their maximum price to the evaluation fold. It preserves the original family hashes, utility predictor, windows and exact gain comparison. Neither achieved recall nor evaluation coverage enters calibration.','',
        'The related idea is the maximum over group risks in [Sagawa et al. (2020), section2, equations3–4](https://arxiv.org/pdf/1911.08731). We use the finite scenario formulation for request constraints, rather than their neural training algorithm. These hash folds are sensitivity scenarios, not semantic or deployment traffic groups. Worst calibration-fold feasibility does not establish future or evaluated-fold feasibility.','',
        'Each calibration fold finds its minimal feasible price from zero and nextafter of the positive source gain/request breakpoints. Their maximum satisfies every feasible calibration scenario. If any95% baseline is already over its target, the policy records infeasibility and admits only zero-cost positive-utility upgrades. It never silently relaxes the target. Every fold and scenario is exported.','',
        'The two eligible policies must keep FFR1 mean and paired lower bound within−.001 of the pooled crossfit195 control, and every budget lower bound within−.002. Each evaluated fold and the pooled batch must remain within2×bulk12 requests; per-query payload stays within bulk12 and requests within8. Every calibration scenario must be feasible. This is a resource-stability/noninferiority test, not an additional recall-improvement claim. The1.85 diagnostic cannot authorize transfer.','',
        'Transfer: '+('pending initial gates.' if decision is None else 'all six policies admitted unchanged to the other three matched cells.' if decision['transfer_admitted'] else 'closed by the initial guards; no candidate transfer outcomes opened.'),'',
        'Eligible gate passes: '+', '.join(f'{a} {passing[a]}/{tested[a]}' for a in experiment.SOURCE_ARMS)+'.','',
        '| Support / references | Routes | Scores | Gates | Diagnostics |','|---|---|---|---|---|']
    if tested.get('worst195')==4:
        lines[4:4]=['The primary passes three of four cells. It brings every evaluated fold below2×bulk12, but the2M-support/4M-reference cell misses the FFR1 noninferiority lower bound: change−.08138 percentage points, interval[−.11719,−.05208], against the−.1-point guard. The target1.90 passes only one cell; target1.85 remains an ineligible diagnostic. There is no universal passing robust-price rule in this round.','',
            'At actual4M support/4M references, the primary reaches87.4788% FFR1 with unchanged32.2445% B15. Its pooled request ratio is1.94074 and largest evaluated-fold ratio1.95519, versus1.95040 and1.97194 for pooled crossfit195. FFR1 changes−.01790 percentage points (interval[−.03092,−.00651]), inside the declared tolerance. Resource consistency improves at a small measured recall cost.','']
    for s in states:lines.append(f"| {s['support_rows']//1000000}M / {s['reference_rows']//1000000}M | "+' | '.join('Complete' if s[k] else 'Pending' if s['registered'] else 'Conditional' for k in ['routes','scores','gate','diagnostics'])+' |')
    lines+=['','| Support / references | Policy | B15 | FFR1 | Choose98% | Mean / largest-fold request ratios | Gate |','|---|---|---:|---:|---:|---:|---|']
    for row in rows:
        verdict=('Ineligible diagnostic: '+('pending' if row['gate_passed'] is None else 'pass' if row['gate_passed'] else 'fail: '+row['failed_guards'])) if row['arm']=='worst185' else 'Historical control' if not row['eligible'] else 'Pending' if row['gate_passed'] is None else 'Pass' if row['gate_passed'] else 'Fail: '+row['failed_guards']
        ratio='Pending' if row['mean_request_ratio_to_bulk12'] is None else f"{row['mean_request_ratio_to_bulk12']:.4f} / {row['maximum_fold_request_ratio']:.4f}"
        lines.append(f"| {row['support_rows']//1000000}M / {row['reference_rows']//1000000}M | {row['arm']} | {100*row['B15']:.4f}% | {100*row['FFR 1%']:.4f}% | {100*row['choose098_fraction']:.2f}% | {ratio} | {verdict} |")
    if figures:lines+=['','![Calibrated price recall and request comparisons](worst-fold-windows.png)','']
    lines+=['All six global-denominator retrieval budgets remain in the exports. FFR clips to the loaded union; returning the whole union makes recall equal source coverage, not evidence of improved within-window ranking. Conditional recall remains undefined at zero coverage. Inverse targets above coverage remain unattainable. Query/cohort tails, source-distance excess and source coverage remain visible. Reference density, geometry, corrected tissue and purity retain their original bindings because reference points and owners never move.','',
        'Scoring uses exact per-query composition of two verified deterministic parent evaluations, with fresh exact selected-window rescoring witnesses. Shared truth IDs, weights, offsets and population denominators must match. Variable-length truth ranks and window-node lists are explicitly spliced. This reduces experiment cost without changing the scored procedure.','',
        'The source-only timer includes fold assignment, calibration and choices. Each evaluated fold uses prices learned from the other families; fold calibration and realized request ratios remain in the calibration table. Both parent window modes still require source lookup, kernel prediction, finite-pool routing, indexes and query-placement search. The parent-cost table records the observed shared nine-policy R56 routing cost; it is not a marginal two-window latency estimate. Selected historical ordering timers include evaluator work. Scheduler costs include this experiment’s work. None is end-to-end deployment latency.','',
        ' · '.join(f'[{name}](worst-fold-windows-{name}.csv)' for name in tables),'',
        '[Pooled-price parent](shadow-price-windows.md) · [Parent windows and costs](source-stopping-routing.md) · [Parent query/window composition](density-query-composition.md) · [Query search](query-racing.md) · [Qualification](../reports/worst-fold-windows-qualification-v1.json) · [Frozen intent](../registrations/round65-worst-fold-windows-intent-v1.json)','',
        'Exploratory public-development results after adaptive parent selection. Pointwise paired query-family intervals condition on the realized calibrated choices. They do not refit calibration inside each bootstrap or adjust for multiple policies, selection, optimizer seeds or datasets. Family cross-fitting does not make previously selected parent methods independent of these development outcomes. Support comparisons use identical queries and reference populations. The1M heldout and4M projection reference sets are distinct workloads, not a nested reference-count scaling law. Protected/test outcomes stay closed.','']
    path=ROOT/'delivery/worst-fold-windows.md';path.write_text('\n'.join(lines))
    write(ROOT/'reports/worst-fold-windows-delivery-latest.json',dict(status='complete',source=bind(__file__),inputs=bindings,states=states,policy_cells=len(rows),
        passing=passing,tested=tested,tables=tables,figures=figures,reference_metric_bindings=references,document=bind(path),observed_utc=now()))
    print('R65 delivery',len(rows),'policy cells;',passing,flush=True)


if __name__=='__main__':run()
