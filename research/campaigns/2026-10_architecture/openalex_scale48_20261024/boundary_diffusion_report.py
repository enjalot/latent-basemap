"""R33 complete roster, matched loading, retrieval tails and inherited density."""
from .common import *
from . import boundary_diffusion_routing as experiment
from .global_structure_core import family_summary
import csv
import io
import numpy as np

LABELS=['B15','B250','B2000','FFR 0.01%','FFR 0.1%','FFR 1%']


def run():
    intent=read(experiment.INTENT);bindings=[bind(experiment.INTENT)];rows=[];effects=[];tails=[];cohorts=[];costs=[];states=[];operators=[];pairs={}
    if experiment.MASTER.exists():experiment.validate();bindings.append(bind(experiment.MASTER))
    decision_path=experiment.BASE/'transfer-admitted.json';decision=read(decision_path) if decision_path.exists() else None
    if decision:bindings.append(bind(decision_path))
    for support in [2,4]:
        p=experiment.operator_path(support)
        if p.exists():
            o=read(p);bindings.append(bind(p));operators.append(dict(support_rows=support*1000000,
                directed_edges=o['directed_training_edges'],boundary_fraction=o['boundary_edges']/o['directed_training_edges'],
                isolated_owners=o['isolated_owner_count'],cpu_seconds=o['cpu_seconds'],elapsed_seconds=o['elapsed_seconds']))
    for support,count in experiment.CASES:
        c=experiment.case(support,count);available={key:read(c[key]) if c[key].exists() else None for key in ['routes','scores','gate','diagnostics']}
        for key,value in available.items():
            if value is not None:bindings.append(bind(c[key]))
        route,index,gate,diag=(available[k] for k in ['routes','scores','gate','diagnostics'])
        states.append(dict(support_rows=support*1000000,reference_rows=count,registered=c['registration'].exists(),
            **{key:value is not None for key,value in available.items()}))
        if not index:continue
        scores={a:read(b['path']) for a,b in index['scores'].items()};pairs[(support,count)]=scores
        baseline=experiment.inputs.array(scores['bulk12_replay']['arrays']['eligible_reference_count'])
        for a in experiment.ARMS:
            s=scores[a];v=route['arms'][a];load=experiment.inputs.array(s['arrays']['eligible_reference_count']);requests=experiment.inputs.array(v['request_count'])
            g=next((r for r in gate['records'] if r['arm']==a),None) if gate else None
            rows.append(dict(support_rows=support*1000000,reference_rows=count,arm=a,**dict(zip(LABELS,s['means'])),
                coverage=s['source_neighbor_coverage']['mean'],mean_loading=float(load.mean()),p95_loading=float(np.quantile(load,.95)),
                mean_loading_ratio_to_bulk12=float(load.mean()/baseline.mean()),
                p95_loading_ratio_to_bulk12=float(np.quantile(load,.95)/np.quantile(baseline,.95)),
                mean_requests=float(requests.mean()),p95_requests=float(np.quantile(requests,.95)),
                mean_training_anchors_covered=float(experiment.inputs.array(v['covered_anchor_count']).mean()),
                gate_passed=None if g is None else g['gate_passed'],score=index['scores'][a]['path']))
            if diag:
                d=next(r for r in diag['records'] if r['arm']==a)
                for t in d['inverse_budget_descriptions']:
                    z=dict(support_rows=support*1000000,reference_rows=count,arm=a,target_recall=t['target_recall'],attainable_fraction=t['attainable_fraction'])
                    for j,q in enumerate(t['quantile_levels']):
                        z[f'unconditional_budget_q{q}']=t['unconditional_budget_quantiles'][j]
                        z[f'unconditional_fraction_q{q}']=t['unconditional_fraction_quantiles'][j]
                    tails.append(z)
                for t in d['cohorts']:
                    cohorts.append(dict(support_rows=support*1000000,reference_rows=count,arm=a,
                        field=t['field'],value=t['value'],queries=t['queries'],families=t['families'],
                        coverage=t['coverage_mean'],mean_loading=t['loading_mean'],source_excess=t['source_excess_mean'],
                        **dict(zip(LABELS,t['means'])),**{'zero_'+k:v for k,v in zip(LABELS,t['zero_fraction'])}))
        if gate:
            contrasts=[dict(control='bulk12_replay',candidate=v['arm'],paired_recall_difference=v['paired_recall_difference']) for v in gate['records']]+gate['contrasts']
            for v in contrasts:
                p=v['paired_recall_difference']
                for j,label in enumerate(LABELS):effects.append(dict(scope='within-cell',support_rows=support*1000000,reference_rows=count,
                    candidate=v['candidate'],control=v['control'],measure=label,difference=p['mean'][j],ci95_low=p['ci95'][0][j],ci95_high=p['ci95'][1][j]))
    for count in [1000000,4000000]:
        if not all((support,count) in pairs for support in [2,4]):continue
        groups=experiment.inputs.array(read(ROOT/'registrations/public-dev-metadata-v1.json')['datasets']['openalex-denseon']['groups'])
        for a in experiment.ARMS:
            low,high=(pairs[(s,count)][a] for s in [2,4])
            for k in ['query_ids_sha256','reference_ids_set_sha256']:assert low['identity'][k]==high['identity'][k]
            p=family_summary(experiment.inputs.array(high['arrays']['recall'])-experiment.inputs.array(low['arrays']['recall']),groups)
            for j,label in enumerate(LABELS):effects.append(dict(scope='support2m-to4m',support_rows=4000000,reference_rows=count,
                candidate=a,control=a,measure=label,difference=p['mean'][j],ci95_low=p['ci95'][0][j],ci95_high=p['ci95'][1][j]))
    for p in sorted((ROOT/'jobs').glob('r33-*/receipt.json')):
        v=read(p);bindings.append(bind(p));costs.append(dict(id=p.parent.name,status=v['status'],wall_seconds=v['wall_seconds'],
            charged_cpu_seconds=v['charged_cpu_seconds'],gpu_stage_seconds=v['gpu_stage_seconds'],receipt=str(p)))
    tables={}
    for name,values in [('operators',operators),('metrics',rows),('effects',effects),('inverse-budgets',tails),('cohorts',cohorts),('costs',costs)]:
        buf=io.StringIO();w=csv.DictWriter(buf,fieldnames=list(dict.fromkeys(k for r in values for k in r)) or ['status']);w.writeheader();w.writerows(values)
        p=ROOT/'delivery'/('boundary-diffusion-'+name+'.csv');p.write_text(buf.getvalue());tables[name]=bind(p)
    figures=[]
    if rows:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'svg.fonttype':'none'})
        fig,axes=plt.subplots(1,2,figsize=(11,4.8));colors=dict(zip(experiment.ARMS,['#666666','#277b73','#104e53','#638b36','#ab743d']))
        for row in rows:
            i=0 if row['reference_rows']==1000000 else 1
            base=next(v for v in rows if v['support_rows']==row['support_rows'] and v['reference_rows']==row['reference_rows'] and v['arm']=='bulk12_replay')
            axes[i].scatter(row['mean_loading_ratio_to_bulk12'],100*(row['FFR 1%']-base['FFR 1%']),color=colors[row['arm']],
                marker='o' if row['support_rows']==2000000 else '^',s=55)
        for ax,n in zip(axes,[1,4]):
            ax.axhline(0,color='.6',lw=.8);ax.axhline(.3,color='.6',linestyle=':',lw=.8);ax.axvline(1.05,color='.6',linestyle=':',lw=.8)
            ax.set_title(f'{n}M references');ax.set_xlabel('Mean loading / bulk12');ax.set_ylabel('FFR1 change (percentage points)');ax.grid(alpha=.15)
        from matplotlib.lines import Line2D
        fig.legend(handles=[Line2D([],[],color=c,marker='o',linestyle='',label=a) for a,c in colors.items()],loc='upper center',bbox_to_anchor=(.5,.91),ncol=3,frameon=False)
        fig.suptitle('Boundary diffusion at fixed per-query tile counts',fontsize=14,y=.995)
        fig.text(.08,.025,'Circles: actual2M support. Triangles: actual4M. Dotted lines: mean-only gate thresholds.\nAll six budget intervals and p95 loading also govern admission. Pending cells remain empty.',fontsize=9,color='.3')
        fig.subplots_adjust(top=.71,bottom=.23,left=.09,right=.98,wspace=.3)
        for ext in ['png','svg']:
            p=ROOT/'delivery'/('boundary-diffusion-loading.'+ext);fig.savefig(p,dpi=170,bbox_inches='tight');figures.append(bind(p))
        plt.close(fig)
    lines=['# Boundary diffusion for whole-tile selection','',f'Observed {now()}. All reference/query positions and original owners stay fixed. These are restricted retrieval views, not new canonical maps.','',
        'R31 showed that training-anchor votes choose much more useful tiles than geometric proximity. This round asks whether source-graph boundary structure improves selection while keeping the exact same marked-leaf count for every query. The [parent routing report](bulk-window-routing.md) includes the same-count geometric control.','',
        'The unusual connection is [Coifman–Maggioni diffusion operators](https://doi.org/10.1016/j.acha.2006.04.004). We count directed training15-NN edges between the current512 owners, remove the diagonal, and normalize each remaining row; isolated owners are absorbing. One or two operator powers spread the fifteen query-to-training anchor votes. This does not construct a diffusion-wavelet basis, compress an operator, model temporal kinetics or inherit a convergence guarantee.','',
        'Boundary025/050 mix25%/50% one-hop mass with original anchor votes. Boundary025-twohop uses25% two-hop mass. Popularity025 substitutes training-owner population fractions as a control. The original query owner is mandatory; remaining slots rank by mixed mass, smaller reference population, earlier anchor rank, then owner ID. Exact sibling covers load precisely those complete leaves. Zero-alpha control must replay every bulk12 route array and exact score array.','',
        'The initial gate requires FFR1 mean gain at least.003 with positive paired lower bound, allother five budget lower bounds at least−.002, mean loading ratio at most1.05 and p95 ratio at most1.1 versus bulk12. Any boundary candidate pass admits allfive arms at allthree remaining matched cells; popularity cannot authorize transfer. No8M extension.','',
        'Transfer: '+('pending.' if decision is None else 'admitted for the complete roster.' if decision['transfer_admitted'] else 'closed by the frozen initial guards.'),'',
        '| Support | References | Routes | Scores | Gates | Diagnostics |','|---:|---:|---|---|---|---|']
    for s in states:lines.append(f"| {s['support_rows']:,} | {s['reference_rows']:,} | "+' | '.join('Complete' if s[k] else 'Pending' if s['registered'] else 'Conditional' for k in ['routes','scores','gate','diagnostics'])+' |')
    if operators:
        lines+=['','| Training support | Directed edges | Cross-owner fraction | Operator CPU seconds |','|---:|---:|---:|---:|']
        for v in operators:lines.append(f"| {v['support_rows']:,} | {v['directed_edges']:,} | {v['boundary_fraction']:.4f} | {v['cpu_seconds']:.3f} |")
    if rows:
        lines+=['','| Support / references | Arm | B15 | B250 | B2000 | FFR.01% | FFR.1% | FFR1% | Load ratio | p95 ratio | Gate |','|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|']
        for v in rows:lines.append(f"| {v['support_rows']//1000000}M / {v['reference_rows']//1000000}M | {v['arm']} | "+' | '.join(f'{100*v[k]:.3f}%' for k in LABELS)+f" | {v['mean_loading_ratio_to_bulk12']:.4f} | {v['p95_loading_ratio_to_bulk12']:.4f} | {v['gate_passed']} |")
    if figures:lines+=['','![Loading and FFR change](boundary-diffusion-loading.png)','']
    lines+=['','[Six-budget paired effects](boundary-diffusion-effects.csv) · [Metrics/loading](boundary-diffusion-metrics.csv) · [Inverse budgets including unreachable targets](boundary-diffusion-inverse-budgets.csv) · [Public cohorts and zero-recall tails](boundary-diffusion-cohorts.csv) · [All charged work, including failures](boundary-diffusion-costs.csv)','',
        'Reference density, shape and corrected tissue are inherited from the bound unchanged parent maps. Coverage is an eligibility ceiling; fullN FFR uses the full reference population before clipping candidate requests to the loaded union. Reference count, source support, payload and candidate budgets remain separate. No score here measures network latency.','',
        'Pointwise paired public-development intervals condition on these frozen maps and do not account for adaptive selection, multiple comparisons, optimizer seeds or dataset variation. All gates and controls are retained. Protected/test numerical outcomes stay closed.','']
    document=ROOT/'delivery/boundary-diffusion-routing.md';document.write_text('\n'.join(lines))
    out=ROOT/'reports/boundary-diffusion-delivery-latest.json'
    write(out,dict(status='complete',source=bind(Path(__file__)),inputs=bindings,states=states,policy_cells=len(rows),
        operators=operators,tables=tables,figures=figures,document=bind(document),observed_utc=now()))
    print('R33 delivery',len(rows),'policy cells;',sum(s['scores'] for s in states),'of4score sets.',flush=True)


if __name__=='__main__':run()
