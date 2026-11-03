"""Report all R47 policies, unchanged payloads, generic rank budgets and costs."""
from .common import *
from . import query_window_fusion as experiment
from . import query_window_fusion_publication as publication
from .global_structure_core import family_summary
import csv
import io
import numpy as np

LABELS=['B15','B250','B2000','FFR 0.01%','FFR 0.1%','FFR 1%']


def run():
    publication.validate();bindings=[bind(p) for p in [experiment.INTENT,experiment.MASTER,experiment.QUAL,publication.QUAL]]
    rows=[];effects=[];budgets=[];tails=[];cohorts=[];costs=[];states=[];work=[];pairs={}
    dp=experiment.BASE/'transfer-admitted.json';decision=read(dp) if dp.exists() else None
    if decision:bindings.append(bind(dp))
    for support,count in experiment.CASES:
        c=experiment.case(support,count);available={k:read(c[k]) if c[k].exists() else None for k in ['routes','scores','gate','diagnostics']}
        for k,v in available.items():
            if v is not None:bindings.append(bind(c[k]))
        route,index,gate,diag=(available[k] for k in ['routes','scores','gate','diagnostics'])
        states.append(dict(support_rows=support*1000000,reference_rows=count,registered=c['registration'].exists(),**{k:v is not None for k,v in available.items()}))
        if not index:continue
        scores={a:read(b['path']) for a,b in index['scores'].items()};pairs[(support,count)]=scores
        baseline=scores[experiment.ARMS[0]]
        for policy in experiment.core.POLICIES:
            arm=policy['arm'];score=scores[arm];assert score['publication_adapter']==bind(publication.__file__)
            assert score['identity']['dataset']=='openalex-denseon' and score['identity']['dimension']==2
            data={k:experiment.inputs.array(score['arrays'][k]) for k in ['recall','coverage','eligible_reference_count','requested_budget','actual_budget']}
            load=data['eligible_reference_count'];requests=experiment.inputs.array(route['arms'][arm]['request_count'])
            record=next((v for v in gate['records'] if v['arm']==arm),None) if gate else None
            rows.append(dict(support_rows=support*1000000,reference_rows=count,arm=arm,ranking=policy['kind'],window=policy['window'],
                **dict(zip(LABELS,score['means'])),coverage=float(data['coverage'].mean()),mean_loading=float(load.mean()),
                p95_loading=float(np.quantile(load,.95)),mean_requests=float(requests.mean()),maximum_requests=int(requests.max()),
                gate_passed=None if record is None else record['gate_passed'],eligible=arm in experiment.SOURCE_ARMS,
                failed_guards='' if record is None else ','.join(k for k,v in record['gate_checks'].items() if not v),score=index['scores'][arm]['path']))
            for j,label in enumerate(LABELS):
                exhausted=data['actual_budget'][:,j]==load
                np.testing.assert_allclose(data['recall'][exhausted,j],data['coverage'][exhausted],rtol=0,atol=2e-15)
                budgets.append(dict(support_rows=support*1000000,reference_rows=count,arm=arm,measure=label,
                    requested_candidates_mean=float(data['requested_budget'][:,j].mean()),actual_candidates_mean=float(data['actual_budget'][:,j].mean()),
                    full_loaded_union_fraction=float(exhausted.mean()),coverage_ceiling_mean=float(data['coverage'].mean()),
                    recall_mean=float(data['recall'][:,j].mean()),exhausted_recall_equals_coverage=True))
            w=index['ordering_work'][arm]
            work.append(dict(support_rows=support*1000000,reference_rows=count,arm=arm,cpu_seconds=w['cpu_seconds'],
                worker_wall_seconds=w['worker_wall_seconds'],median_CPU_seconds=w['cpu_quantiles'][0],p95_CPU_seconds=w['cpu_quantiles'][1],
                median_worker_wall_seconds=w['wall_quantiles'][0],p95_worker_wall_seconds=w['wall_quantiles'][1]))
            if record:
                for control,p in record['paired_recall_differences'].items():
                    for j,label in enumerate(LABELS):effects.append(dict(scope='within-cell',support_rows=support*1000000,reference_rows=count,
                        candidate=arm,control=control,measure=label,difference=p['mean'][j],ci95_low=p['ci95'][0][j],ci95_high=p['ci95'][1][j]))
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
                        source_excess=v['source_excess_mean'],**dict(zip(LABELS,v['means'])),**{'zero_'+k:z for k,z in zip(LABELS,v['zero_fraction'])}))
    groups=experiment.inputs.array(read(ROOT/'registrations/public-dev-metadata-v1.json')['datasets']['openalex-denseon']['groups'])
    for count in [1000000,4000000]:
        if not all((s,count) in pairs for s in [2,4]):continue
        for arm in experiment.ARMS:
            lo,hi=(pairs[(s,count)][arm] for s in [2,4])
            assert all(lo['identity'][k]==hi['identity'][k] for k in ['query_ids_sha256','reference_ids_set_sha256'])
            p=family_summary(experiment.inputs.array(hi['arrays']['recall'])-experiment.inputs.array(lo['arrays']['recall']),groups)
            for j,label in enumerate(LABELS):effects.append(dict(scope='support2m-to4m',support_rows=4000000,reference_rows=count,
                candidate=arm,control=arm,measure=label,difference=p['mean'][j],ci95_low=p['ci95'][0][j],ci95_high=p['ci95'][1][j]))
    for path in sorted((ROOT/'jobs').glob('r47-*/receipt.json')):
        d=read(path);bindings.append(bind(path));costs.append(dict(id=path.parent.name,status=d['status'],wall_seconds=d['wall_seconds'],
            charged_cpu_seconds=d['charged_cpu_seconds'],gpu_stage_seconds=d['gpu_stage_seconds'],receipt=str(path)))
    tables={}
    for name,records in [('metrics',rows),('effects',effects),('candidate-budgets',budgets),('inverse-budgets',tails),('cohorts',cohorts),('ordering-work',work),('costs',costs)]:
        b=io.StringIO();w=csv.DictWriter(b,fieldnames=list(dict.fromkeys(k for r in records for k in r)) or ['status']);w.writeheader();w.writerows(records)
        p=ROOT/'delivery'/('query-window-fusion-'+name+'.csv');p.write_text(b.getvalue());tables[name]=bind(p)
    figures=[]
    if rows:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        colors=dict(zip(experiment.ARMS,['#777777','#9b7b47','#277758','#5c93af','#bc6247','#9a60ac']))
        fig,axes=plt.subplots(1,2,figsize=(11,5),constrained_layout=True)
        for ax,n in zip(axes,[1000000,4000000]):
            for j,arm in enumerate(experiment.ARMS):
                for s in [2,4]:
                    e=next((v for v in effects if v['scope']=='within-cell' and v['reference_rows']==n and v['support_rows']==s*1000000 and v['candidate']==arm and v['control']==experiment.ARMS[0] and v['measure']=='B15'),None)
                    if e is None:continue
                    x=j+(-.12 if s==2 else .12);y=100*e['difference']
                    ax.vlines(x,100*e['ci95_low'],100*e['ci95_high'],color=colors[arm],lw=2)
                    ax.scatter(x,y,color=colors[arm],marker='o' if s==2 else '^',s=40)
            ax.axhline(0,color='.6',lw=.8);ax.axhline(.1,color='.4',ls=':',lw=.8);ax.set_title(f'{n//1000000}M references')
            ax.set_xticks(range(6),['4-start\nfine075','Halving\nowner','Halving\nfine075','Uniform8\nfine075','RRF60\nfine075','Best rank\nfine075'],fontsize=9)
            ax.set_ylabel('B15 change vs four-start fine075 (pp)');ax.grid(axis='y',alpha=.15)
        fig.suptitle('Frozen query placement and fixed-window composition')
        fig.supxlabel('Circles: 2M support. Triangles: 4M support. Pointwise query-family 95% intervals.',fontsize=9)
        for ext in ['png','svg']:
            p=ROOT/'delivery'/('query-window-fusion.'+ext);fig.savefig(p,dpi=160,bbox_inches='tight');figures.append(bind(p))
        plt.close(fig)
    lines=['# Combining stronger query placement with fixed fine windows','',f'Observed {now()}. This experiment composes the completed selective query search and fine075 router on the same immutable reference maps.','',
        'Source-anchor IDs determine the windows, so reusing the exact frozen fine075 union does not require new routing, fitting or source lookup. Every fine-window policy loads exactly the same references, covers the same source neighbors and issues the same hierarchy requests. Query placements remain inside their original owners.','',
        'The primary candidate uses halving8to4 query positions with the fine075 union. Two exact controls replay the previous four-start fine075 scores and halving owner-only scores. Uniform8 with fine075 is a search-dose diagnostic.','',
        'The unusual retrieval idea is [Cormack, Clarke and Büttcher’s reciprocal rank fusion (2009)](https://cormack.uwaterloo.ca/cormacksigir09-rrf.pdf), equation 1 and its k=60 setting. Our two input rankings use the frozen four-start and halving query positions over the same loaded references. We use one-based midranks for exact input-distance ties, an explicit adaptation to the paper’s permutation rankings. The ascending fused key is minus the sum of 1/(60+rank). Minimum input rank is a diagnostic alternative. No independence, quality or TREC-result transfer is assumed.','',
        'Final order-key ties receive the same fractional expected truth credit as the distance scorer, with stable-ID ties only for exported top15 witnesses. Fusion order keys are generic ranking values, never squared map distances. Fusion is a query retrieval policy over a fixed map, not a new Euclidean layout or a canonical map score.','',
        'The original initial gate requires at least .001 B15 gain and a positive paired lower bound over four-start fine075; the other five recall lower bounds must stay at least −.002. The fusion candidate must also meet the same gains and guards against halving fine075. Fine-window coverage, payload and requests must exactly equal the control, with at most eight requests. An eligible pass admits the entire six-policy roster to the remaining three cells. No8M extension.','',
        'Transfer: '+('pending initial gates.' if decision is None else 'admitted for all six policies and all remaining matched cells.' if decision['transfer_admitted'] else 'closed by the original initial guards.'),'',
        '| Support / references | Routes | Scores | Gates | Diagnostics |','|---|---|---|---|---|']
    for s in states:lines.append(f"| {s['support_rows']//1000000}M / {s['reference_rows']//1000000}M | "+' | '.join('Complete' if s[k] else 'Pending' if s['registered'] else 'Conditional' for k in ['routes','scores','gate','diagnostics'])+' |')
    lines+=['','| Support / references | Policy | B15 | B250 | B2000 | FFR.01% | FFR.1% | FFR1% | Gate |','|---|---|---:|---:|---:|---:|---:|---:|---|']
    for r in rows:
        gate='Control / diagnostic' if not r['eligible'] else 'Pending' if r['gate_passed'] is None else 'Pass' if r['gate_passed'] else 'Fail: '+r['failed_guards']
        lines.append(f"| {r['support_rows']//1000000}M / {r['reference_rows']//1000000}M | {r['arm']} | "+' | '.join(f'{100*r[k]:.4f}%' for k in LABELS)+' | '+gate+' |')
    if figures:lines+=['','![Paired query-ranking gains](query-window-fusion.png)','']
    lines+=['FFR requests use the full reference population, then clip to the eligible union. At exhausted unions, every ordering must equal source-neighbor coverage; apparent equality there does not show equivalent ranking quality. The CSV retains the exhausted fraction for every arm and budget. Inverse targets above coverage remain unattainable. Whole-reference density, shape, tissue and region purity are inherited unchanged; independent-query source-distance excess and cohort tails remain separately scored.','',
        'Ordering CPU and worker-wall timers include distance construction and ranking separately for each policy. They exclude shared eligible-reference gathering, parent placement, parent routing, source lookup and transport. Fusion also requires both parent query placements. The scheduler ledger includes this round’s complete jobs, and the parent reports retain their own costs. These are shared-host measurements, not end-to-end latency.','',
        'The original scorer and its qualification remain byte-identical. A separately qualified publication wrapper restores complete parent dataset, role, fit and support/reference metadata; dimension is verified from all four reference arrays. It changes no numerical fields, gates, policy, timing or scoring code.','',
        '[All six retrieval metrics](query-window-fusion-metrics.csv) · [Paired effects](query-window-fusion-effects.csv) · [Candidate clipping](query-window-fusion-candidate-budgets.csv) · [Inverse budgets](query-window-fusion-inverse-budgets.csv) · [Cohort tails](query-window-fusion-cohorts.csv) · [Ordering work](query-window-fusion-ordering-work.csv) · [Scheduler costs](query-window-fusion-costs.csv)','',
        '[Parent query search](query-racing.md) · [Parent fine windows](priced-fine-routing.md) · [Numerical qualification](../reports/query-window-fusion-qualification-v1.json) · [Publication qualification](../reports/query-window-fusion-publication-qualification-v1.json) · [Frozen intent](../registrations/round47-query-window-fusion-intent-v1.json)','',
        'Exploratory public development after the completed parent rounds. Pointwise query-family intervals do not account for adaptive selection, multiple policies, optimizer seeds or datasets. Support contrasts retain the same query/reference populations. The1M heldout and4M projection references are distinct workloads; their differences do not estimate a nested-reference scaling law. Protected/test outcomes remain closed.','']
    p=ROOT/'delivery/query-window-fusion.md';p.write_text('\n'.join(lines))
    write(ROOT/'reports/query-window-fusion-delivery-latest.json',dict(status='complete',source=bind(__file__),inputs=bindings,states=states,
        policy_cells=len(rows),tables=tables,figures=figures,document=bind(p),observed_utc=now()))
    print('R47 delivery',len(rows),'policy cells;',sum(s['scores'] for s in states),'of4 score sets.',flush=True)


if __name__=='__main__':run()
