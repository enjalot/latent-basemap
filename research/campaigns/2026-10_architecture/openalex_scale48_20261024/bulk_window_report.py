"""All fixed-window routing outcomes, including loading, FFR and failed gates."""
from .common import *
from . import bulk_window_routing as experiment
from . import bulk_window_inputs as inputs
from .global_structure_core import family_summary
import numpy as np
import csv
import io

LABELS=['B15','B250','B2000','FFR 0.01%','FFR 0.1%','FFR 1%']


def run():
    experiment.validate();bindings=[bind(experiment.MASTER)];states=[];rows=[];effects=[];inverse=[];cohorts=[];costs=[];by_case={};routing_rows=[]
    decision_path=experiment.BASE/'transfer-admitted.json';decision=read(decision_path) if decision_path.exists() else None
    if decision:bindings.append(bind(decision_path))
    for support,count in experiment.CASES:
        c=experiment.case(support,count);gate=read(c['gate']) if c['gate'].exists() else None
        routing=read(c['routes']) if c['routes'].exists() else None
        index=read(c['scores']) if c['scores'].exists() else None
        diag=read(c['diagnostics']) if c['diagnostics'].exists() else None
        for key,value in [('routes',routing),('scores',index),('diagnostics',diag),('gate',gate)]:
            if value is not None:bindings.append(bind(c[key]))
        states.append(dict(support_rows=support*1000000,reference_rows=count,registered=c['registration'].exists(),
            routes_complete=routing is not None,scores_complete=index is not None,diagnostics_complete=diag is not None,
            gates=None if gate is None else {r['arm']:r['gate_passed'] for r in gate['records']}))
        if routing:
            owner_load=inputs.array(routing['arms']['owner_only']['loaded_references']).mean()
            for arm in experiment.ARMS:
                v=routing['arms'][arm];load=inputs.array(v['loaded_references']);requests=inputs.array(v['request_count'])
                routing_rows.append(dict(support_rows=support*1000000,reference_rows=count,arm=arm,
                    mean_loaded_references=float(load.mean()),p95_loaded_references=float(np.quantile(load,.95)),
                    mean_loading_ratio_to_owner=float(load.mean()/owner_load),mean_requests=float(requests.mean()),
                    p95_requests=float(np.quantile(requests,.95)),
                    mean_marked_leaves=float(inputs.array(v['marked_leaf_count']).mean()),
                    mean_loaded_leaves=float(inputs.array(v['loaded_leaf_count']).mean()),
                    mean_covered_training_anchors=float(inputs.array(v['covered_anchor_count']).mean()),
                    source_target_attained_fraction=float(inputs.array(v['target_met']).mean()) if arm in experiment.SOURCE_ARMS else None,
                    overfetch_fallback_fraction=float(inputs.array(v['overfetch_fallback']).mean()),routing=str(c['routes'])))
        if gate:
            contrasts=[dict(control='owner_only',candidate=r['arm'],paired_recall_difference=r['paired_recall_difference']) for r in gate['records']]
            contrasts+=gate['contrasts']
            for contrast in contrasts:
                p=contrast['paired_recall_difference']
                for j,label in enumerate(LABELS):effects.append(dict(scope='within-cell',support_rows=support*1000000,reference_rows=count,
                    control=contrast['control'],candidate=contrast['candidate'],measure=label,
                    difference=p['mean'][j],ci95_low=p['ci95'][0][j],ci95_high=p['ci95'][1][j],report=str(c['gate'])))
        if index:
            by_case[(support,count)]={}
            for arm in experiment.ARMS:
                b=index['scores'][arm];assert bind(b['path'])==b;s=read(b['path']);by_case[(support,count)][arm]=s
                load=inputs.array(routing['arms'][arm]['loaded_references']);nodes=inputs.array(routing['arms'][arm]['request_count'])
                marked=inputs.array(routing['arms'][arm]['marked_leaf_count']);covered=inputs.array(routing['arms'][arm]['loaded_leaf_count'])
                d=next((r for r in diag['records'] if r['arm']==arm),None) if diag else None
                row=dict(support_rows=support*1000000,reference_rows=count,arm=arm,
                    **dict(zip(LABELS,s['means'])),coverage=s['source_neighbor_coverage']['mean'],
                    mean_loaded_references=float(load.mean()),median_loaded_references=float(np.median(load)),p95_loaded_references=float(np.quantile(load,.95)),
                    mean_marked_leaves=float(marked.mean()),mean_loaded_leaves=float(covered.mean()),mean_node_requests=float(nodes.mean()),
                    exact_score=str(b['path']),source_excess_report=str(c['diagnostics']) if diag else '')
                rows.append(row)
                if d:
                    for v in d['inverse_budget_descriptions']:
                        out=dict(support_rows=support*1000000,reference_rows=count,arm=arm,
                            target_recall=v['target_recall'],attainable_fraction=v['attainable_fraction'])
                        for j,q in enumerate(v['quantile_levels']):
                            out[f'unconditional_budget_q{q}']=v['unconditional_budget_quantiles'][j]
                            out[f'unconditional_fraction_q{q}']=v['unconditional_fraction_quantiles'][j]
                        inverse.append(out)
                    for v in d['cohorts']:
                        cohorts.append(dict(support_rows=support*1000000,reference_rows=count,arm=arm,
                            field=v['field'],value=v['value'],queries=v['queries'],families=v['families'],
                            coverage=v['coverage_mean'],loaded_references=v['loading_mean'],source_excess=v['source_excess_mean'],
                            **dict(zip(LABELS,v['means'])),**{'zero_'+k:x for k,x in zip(LABELS,v['zero_fraction'])}))
    groups=None
    for count in [1000000,4000000]:
        if not all((s,count) in by_case for s in [2,4]):continue
        if groups is None:groups=inputs.array(read(ROOT/'registrations/public-dev-metadata-v1.json')['datasets']['openalex-denseon']['groups'])
        for arm in experiment.ARMS:
            base=by_case[(2,count)][arm];new=by_case[(4,count)][arm]
            for key in ['query_ids_sha256','reference_ids_set_sha256']:assert base['identity'][key]==new['identity'][key]
            difference=inputs.array(new['arrays']['recall'])-inputs.array(base['arrays']['recall']);p=family_summary(difference,groups)
            for j,label in enumerate(LABELS):effects.append(dict(scope='support2m-to4m',support_rows=4000000,reference_rows=count,
                control=arm,candidate=arm,measure=label,difference=p['mean'][j],ci95_low=p['ci95'][0][j],ci95_high=p['ci95'][1][j],
                report='Matched same-policy query/reference IDs; two support sizes only.'))
    for p in sorted((ROOT/'jobs').glob('r31-*/receipt.json')):
        r=read(p);bindings.append(bind(p));costs.append(dict(id=p.parent.name,status=r['status'],wall_seconds=r['wall_seconds'],
            charged_cpu_seconds=r['charged_cpu_seconds'],gpu_stage_seconds=r['gpu_stage_seconds'],receipt=str(p)))
    tables={}
    for name,values in [('routing',routing_rows),('metrics',rows),('effects',effects),('inverse-budgets',inverse),('cohorts',cohorts),('costs',costs)]:
        buf=io.StringIO();writer=csv.DictWriter(buf,fieldnames=list(dict.fromkeys(k for row in values for k in row)) or ['status'])
        writer.writeheader();writer.writerows(values);p=ROOT/'delivery'/('bulk-window-'+name+'.csv');p.write_text(buf.getvalue());tables[name]=bind(p)
    figures=[]
    if rows:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'svg.fonttype':'none'})
        fig,axes=plt.subplots(2,3,figsize=(13,8.2),squeeze=False)
        colors=dict(zip(experiment.ARMS,['#555555','#7c9b56','#25735e','#095040','#a66b36','#956ba1']))
        for row in rows:
            i=0 if row['reference_rows']==1000000 else 1
            for j,key in enumerate(['B15','FFR 1%','coverage']):
                axes[i,j].scatter(row['mean_loaded_references'],100*row[key],c=colors[row['arm']],
                    marker='o' if row['support_rows']==2000000 else '^',s=50,alpha=.85)
        for i,n in enumerate([1,4]):
            for j,key in enumerate(['B15','FFR 1%','coverage']):
                axes[i,j].set_title(f'{n}M references · {key}');axes[i,j].set_xscale('log');axes[i,j].grid(alpha=.15)
                axes[i,j].set_xlabel('Mean references loaded');axes[i,j].set_ylabel('Source15 recovered (%)' if key!='coverage' else 'Source15 eligible (%)')
        from matplotlib.lines import Line2D
        handles=[Line2D([],[],color=v,marker='o',linestyle='',label=k) for k,v in colors.items()]
        fig.legend(handles=handles,loc='upper center',bbox_to_anchor=(.5,.95),ncol=3,frameon=False)
        fig.suptitle('Complete-tile routing: retrieval versus loading',fontsize=15,y=.995)
        fig.text(.08,.015,'Circles: actual2M support. Triangles: actual4M support. Positions and owners stay fixed. FFR budgets use full referenceN.\n'
            'Coverage is an eligibility ceiling, not achieved retrieval. A geometric control matches marked tile count, not payload. Pending cells stay unplotted.',fontsize=9,color='.3')
        fig.subplots_adjust(left=.07,right=.99,bottom=.13,top=.82,hspace=.48,wspace=.3)
        for ext in ['png','svg']:
            p=ROOT/'delivery'/('bulk-window-loading.'+ext);fig.savefig(p,dpi=170,bbox_inches='tight');figures.append(bind(p))
        plt.close(fig)
    lines=['# Whole-tile routing from source anchors','',f'Observed {now()}. Every reference position, query position and original owner remains unchanged. These are query-specific restricted retrieval views, not new global maps.','',
        'The unusual connection is [Dörfler bulk marking](https://arxiv.org/abs/1907.13078): select a small set carrying a prescribed share of indicator mass. Here the indicators are counts among the same fifteen global query-to-training anchors. We sort at most fifteen owner counts; we do not implement QuickMark or claim a PDE error guarantee.','',
        'The query owner is mandatory. Other owners are ordered by decreasing anchor count, increasing actual reference population, earliest anchor rank, then owner ID. Bulk08/12/14 stop at their named anchor count or eight marked leaves. Unattained targets remain in the diagnostics. Exact sibling merging covers precisely the marked leaves. Bulk12-coalesced instead minimizes loaded references plus N/512 per requested hierarchy node, with fallback to the exact cover when overfetch exceeds twice the marked payload. This is an explicit cost proxy, not a network-latency model or a constrained-optimality claim.','',
        'Owner-only replays the existing tile score. Geometric-count12 marks the same number of leaves as bulk12 by query-to-rectangle distance, always retaining the query owner; equal tile counts can have different payloads. Each new routing receipt is immutable before exact reference truth is opened. The scorer retains stable-ID self exclusion, fractional ties, the global source15 denominator, and fullN half-up FFR requests clipped to the loaded union.','',
        'Initial admission requires FFR1% gain at least .01 with positive paired lower bound, all other five budget lower bounds at least −.002, mean loading at most four times owner-only, and p95 loading at most eight times N/512. Any source-informed pass admits every arm and both controls at all remaining matched cells. The geometric control cannot authorize transfer.','',
        'Transfer: '+('pending initial evaluation.' if decision is None else 'admitted for the complete roster.' if decision['transfer_admitted'] else 'closed by the initial guards.'),'',
        '| Support | References | Routes | Scores | Diagnostics | Gates |','|---:|---:|---|---|---|---|']
    for s in states:lines.append(f"| {s['support_rows']:,} | {s['reference_rows']:,} | "+' | '.join('Complete' if s[k] else 'Pending' if s['registered'] else 'Conditional' for k in ['routes_complete','scores_complete','diagnostics_complete'])+' | '+('Pending' if s['gates'] is None else '; '.join(a+': '+('pass' if v else 'fail') for a,v in s['gates'].items()))+' |')
    if routing_rows:
        lines+=['','The frozen routes already determine payload and request counts before exact query truth is read. Covered training anchors are the routing input, not measured reference-neighbor coverage.','',
            '| Support / references | Arm | Mean load | p95 load | Mean load / owner | Mean requests | Training anchors covered / 15 |','|---|---|---:|---:|---:|---:|---:|']
        for r in routing_rows:
            lines.append(f"| {r['support_rows']//1000000}M / {r['reference_rows']//1000000}M | {r['arm']} | {r['mean_loaded_references']:.1f} | {r['p95_loaded_references']:.1f} | {r['mean_loading_ratio_to_owner']:.4f} | {r['mean_requests']:.4f} | {r['mean_covered_training_anchors']:.4f} |")
        lines+=['','[All routing and loading observations](bulk-window-routing.csv)','']
    lines+=['','| Support / references | Arm | B15 | B250 | B2000 | FFR 0.01% | FFR 0.1% | FFR 1% | Coverage | Mean load | Mean requests |',
        '|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for r in rows:lines.append(f"| {r['support_rows']//1000000}M / {r['reference_rows']//1000000}M | {r['arm']} | "+' | '.join(f'{100*r[k]:.4f}%' for k in LABELS+['coverage'])+f" | {r['mean_loaded_references']:.1f} | {r['mean_node_requests']:.3f} |")
    if figures:lines+=['','![Retrieval and coverage against loading](bulk-window-loading.png)','']
    lines+=['','The 1M heldout and 4M projection populations are different roles; their difference is not a nested-reference scaling effect. The paired support contrasts hold reference identities and policy fixed. Reference density, shape and corrected tissue are inherited from the bound parent diagnostics. Inverse candidate budgets preserve unreachable targets; cohort and zero-recovery tails and actual returned top15 source-distance excess remain separate outcomes.','',
        'All uncertainty is pointwise public-development identity-family bootstrap conditional on frozen maps. It does not correct for adaptive research selection, multiple policies, or optimizer seeds. Selection timings cover the shared six-policy run, while exact-evaluation timings include reuse of identical leaf unions. Neither is an isolated per-policy end-to-end latency measurement.','',
        f"Completed incremental jobs use {sum(r['charged_cpu_seconds'] for r in costs)/3600:.4f} charged CPU core-hours and {sum(r['gpu_stage_seconds'] for r in costs)/3600:.4f} GPU-stage hours.",'',
        '[All six metrics and loading](bulk-window-metrics.csv) · [Paired effects](bulk-window-effects.csv) · [Inverse budgets](bulk-window-inverse-budgets.csv) · [Cohorts](bulk-window-cohorts.csv) · [Costs](bulk-window-costs.csv)','']
    doc=ROOT/'delivery/bulk-window-routing.md';doc.write_text('\n'.join(lines))
    stamp=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ');p=ROOT/'reports/bulk-window-deliveries'/(stamp+'.json')
    immutable(p,dict(status='complete',source=bind(Path(__file__)),inputs=bindings,states=states,metric_rows=len(rows),
        effect_rows=len(effects),inverse_rows=len(inverse),cohort_rows=len(cohorts),routing_rows=len(routing_rows),tables=tables,figures=figures,document=bind(doc),observed_utc=now()))
    write(ROOT/'reports/bulk-window-delivery-latest.json',dict(report=bind(p),document=bind(doc)))
    print('R31 delivery',len(rows),'policy cells,',sum(s['scores_complete'] for s in states),'of4 score sets.',flush=True)


if __name__=='__main__':run()
