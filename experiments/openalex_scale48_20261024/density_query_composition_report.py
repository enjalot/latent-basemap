"""Report all R57 policies, unchanged payloads, generic rank budgets and costs."""
from .common import *
from . import density_query_composition as experiment
from . import density_query_composition_publication as publication
from .global_structure_core import family_summary
import csv
import io
import numpy as np

LABELS=['B15','B250','B2000','FFR 0.01%','FFR 0.1%','FFR 1%']


def run():
    publication.validate();bindings=[bind(p) for p in [experiment.INTENT,experiment.MASTER,experiment.QUAL,publication.QUAL]]
    rows=[];effects=[];budgets=[];tails=[];cohorts=[];costs=[];states=[];work=[];pairs={};radii=[];querytails=[];reference_metrics=[]
    dp=experiment.BASE/'transfer-admitted.json';decision=read(dp) if dp.exists() else None
    if decision:bindings.append(bind(dp))
    for support,count in experiment.CASES:
        c=experiment.case(support,count);available={k:read(c[k]) if c[k].exists() else None for k in ['routes','scores','gate','diagnostics']}
        for k,v in available.items():
            if v is not None:bindings.append(bind(c[k]))
        route,index,gate,diag=(available[k] for k in ['routes','scores','gate','diagnostics'])
        states.append(dict(support_rows=support*1000000,reference_rows=count,registered=c['registration'].exists(),**{k:v is not None for k,v in available.items()}))
        if c['radii'].exists():
            radius=read(c['radii']);bindings.append(bind(c['radii']));radii.append(dict(support_rows=support*1000000,reference_rows=count,**radius['diagnostics'],cpu_seconds=radius['cpu_seconds'],wall_seconds=radius['elapsed_seconds']))
        if not index:continue
        published=publication.publish(support,count);index=read(published);bindings.append(bind(published))
        if gate:reference_metrics.append(dict(support_rows=support*1000000,reference_rows=count,bindings=gate['unchanged_reference_metrics'],reference_geometry_unchanged=True))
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
                mean_request_ratio_to_bulk12=None if record is None else record['budget_checks']['mean_request_ratio'],
                maximum_payload_ratio_to_bulk12=None if record is None else record['budget_checks']['maximum_payload_ratio'],
                gate_passed=None if record is None else record['gate_passed'],eligible=arm in experiment.SOURCE_ARMS,
                failed_guards='' if record is None else ','.join(k for k,v in record['gate_checks'].items() if not v),score=index['scores'][arm]['path']))
            for j,label in enumerate(LABELS):
                querytails.append(dict(support_rows=support*1000000,reference_rows=count,arm=arm,measure=label,zero_fraction=score['zero_fraction'][j],**{f'q{q}':score['query_quantiles'][i][j] for i,q in enumerate([0,.05,.5,.95,1])}))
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
    for path in sorted((ROOT/'jobs').glob('r57-*/receipt.json')):
        d=read(path);bindings.append(bind(path));costs.append(dict(id=path.parent.name,status=d['status'],wall_seconds=d['wall_seconds'],
            charged_cpu_seconds=d['charged_cpu_seconds'],gpu_stage_seconds=d['gpu_stage_seconds'],receipt=str(path)))
    tables={}
    for name,records in [('metrics',rows),('effects',effects),('candidate-budgets',budgets),('inverse-budgets',tails),('cohorts',cohorts),('ordering-work',work),('costs',costs),('radii',radii),('query-tails',querytails)]:
        b=io.StringIO();w=csv.DictWriter(b,fieldnames=list(dict.fromkeys(k for r in records for k in r)) or ['status']);w.writeheader();w.writerows(records)
        p=ROOT/'delivery'/('density-query-composition-'+name+'.csv');p.write_text(b.getvalue());tables[name]=bind(p)
    figures=[]
    if rows:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        candidates=experiment.SOURCE_ARMS;colors=['#277758','#5c93af','#bc6247','#9a60ac']
        fig,axes=plt.subplots(2,2,figsize=(12,8),constrained_layout=True)
        for col,n in enumerate([1000000,4000000]):
            for axis,(measure,control,threshold,title) in enumerate([('B15','matched_fourstart',.1,'B15 gain vs matched four-start window'),('FFR 1%','halving_fine075',.3,'FFR1 gain vs halving+fine075')]):
                ax=axes[axis,col]
                for j,(arm,color) in enumerate(zip(candidates,colors)):
                    for support in [2,4]:
                        e=next((v for v in effects if v['scope']=='within-cell' and v['reference_rows']==n and v['support_rows']==support*1000000 and v['candidate']==arm and v['control']==control and v['measure']==measure),None)
                        if e is None:continue
                        x=j+(-.12 if support==2 else .12);y=100*e['difference'];ax.vlines(x,100*e['ci95_low'],100*e['ci95_high'],color=color,lw=2)
                        row=next(v for v in rows if v['reference_rows']==n and v['support_rows']==support*1000000 and v['arm']==arm)
                        ax.scatter(x,y,edgecolor=color,facecolor=color if row['gate_passed'] else 'white',marker='o' if support==2 else '^',s=55,zorder=3)
                ax.axhline(0,color='.6',lw=.8);ax.axhline(threshold,color='.4',ls=':',lw=.8);ax.set_title(f'{n//1000000}M references: {title}',fontsize=10)
                ax.set_xticks(range(4),['Halving\n95%','Halving\n98%','95% local\nexponent .25','95% local\nexponent .50'],fontsize=9)
                ax.set_ylabel('Change (percentage points)');ax.grid(axis='y',alpha=.15)
        fig.suptitle('Fixed-window query composition and reference-local density ranking')
        fig.supxlabel('Circles: 2M support. Triangles: 4M support. Filled: all gates pass. Pointwise query-family 95% intervals.',fontsize=9)
        for ext in ['png','svg']:
            p=ROOT/'delivery'/('density-query-composition.'+ext);fig.savefig(p,dpi=160,bbox_inches='tight');figures.append(bind(p))
        plt.close(fig)
    lines=['# Fixed-window query composition and density-aware ranking','',f'Observed {now()}. Frozen reference maps and owner tiles; independent halving8to4 query placements; both R56 optional-mass thresholds retained at every admitted cell.','',
        'The primary is ordinary halving plus the95% optional-mass window. The98% composition is secondary. Two additional95% variants rank by squared map distance divided by the reference point’s effective15th-neighbor squared radius raised to.25 or.5. Four historical controls replay exactly. No reference moves, new fit, source-neighbor search or query-dependent window selection is introduced.','',
        'The related idea comes from [Zelnik-Manor and Perona, Self-Tuning Spectral Clustering (2004), section2](https://papers.neurips.cc/paper/2619-self-tuning-spectral-clustering.pdf). Their affinity uses a pair of local distance scales from seventh neighbors. Here the reference-dependent factor becomes a query-ranking key, with15th-neighbor radii and a weaker exponent control. We perform no spectral clustering or eigensolve and assume no transfer of the paper’s clustering guarantees.','',
        'Radii use exact CPU cKDTree16-neighbor searches including self; returned distances are recomputed in the scorer’s FP64 arithmetic. Effective squared radii are floored at max(float64 tiny,1e-6 times the median positive raw squared radius). If all raw radii vanish the floor is1 and the degenerate case is recorded. Queries, source vectors, truth and labels do not enter this preparation. Local keys are generic retrieval order values, not Euclidean distances or new map-density measurements.','',
        'Every candidate needs B15 gain≥.001 with positive paired lower bound over its matched four-start window, FFR1 gain≥.003 over halving+fine075 and≥.001 over tau2, and all other five budget lower bounds≥−.002 for each comparison. Local variants additionally need B15 gain≥.001 with positive lower bound over ordinary halving+95%, preserving its other five budgets. Exact parent coverage/payload/requests, per-query payload≤bulk12, mean request ratio≤2 and maximum8 requests are also required.','',
        'Transfer: '+('pending initial gates.' if decision is None else 'all8 policies admitted to all remaining matched cells.' if decision['transfer_admitted'] else 'closed by the frozen initial gates.'),'',
        '| Support / references | Radii | Routes | Scores | Gates | Diagnostics |','|---|---|---|---|---|---|']
    for state in states:
        done=any(v['support_rows']==state['support_rows'] and v['reference_rows']==state['reference_rows'] for v in radii)
        lines.append(f"| {state['support_rows']//1000000}M / {state['reference_rows']//1000000}M | "+('Complete' if done else 'Pending')+' | '+' | '.join('Complete' if state[k] else 'Pending' if state['registered'] else 'Conditional' for k in ['routes','scores','gate','diagnostics'])+' |')
    lines+=['','| Support / references | Policy | B15 | B250 | B2000 | FFR.01% | FFR.1% | FFR1% | Requests / bulk12 | Gate |','|---|---|---:|---:|---:|---:|---:|---:|---:|---|']
    for row in rows:
        verdict='Historical control' if not row['eligible'] else 'Pending' if row['gate_passed'] is None else 'Pass' if row['gate_passed'] else 'Fail: '+row['failed_guards']
        ratio='Pending' if row['mean_request_ratio_to_bulk12'] is None else f"{row['mean_request_ratio_to_bulk12']:.4f}"
        lines.append(f"| {row['support_rows']//1000000}M / {row['reference_rows']//1000000}M | {row['arm']} | "+' | '.join(f'{100*row[k]:.4f}%' for k in LABELS)+f' | {ratio} | {verdict} |')
    if figures:lines+=['','![Composition gains and density-ranking controls](density-query-composition.png)','']
    lines+=['FFR budgets retain the full reference population denominator and clip to the loaded union. At an exhausted union, every ranking equals source-neighbor coverage; this equality does not establish equal ranking quality. Inverse targets above coverage remain unattainable. The tables retain all six budgets, clipping, zero-recall fractions, query quantiles, source-distance excess and cohort tails. Whole-reference density, global structure, corrected tissue and purity are inherited unchanged, with their original score bindings preserved in the delivery receipt.','',
        'One-time radius construction is separate from per-policy ordering timers. Both exclude reused source lookup, query-placement search, window optimization, parent indexes and fitting; those costs remain in the parent reports. Ordering timers include evaluation work and are not deployment latency. Scheduler receipts retain aggregate work. A qualified additive metadata publication creates new summary sidecars from verified controls; original scores, arrays, gates and qualifications remain unchanged.','',
        '[Six retrieval budgets](density-query-composition-metrics.csv) · [Paired effects](density-query-composition-effects.csv) · [Clipping](density-query-composition-candidate-budgets.csv) · [Inverse budgets](density-query-composition-inverse-budgets.csv) · [Cohorts](density-query-composition-cohorts.csv) · [Query tails](density-query-composition-query-tails.csv) · [Radius preparation](density-query-composition-radii.csv) · [Ordering work](density-query-composition-ordering-work.csv) · [Scheduler costs](density-query-composition-costs.csv)','',
        '[Parent windows and their costs](source-stopping-routing.md) · [Parent query placement](query-racing.md) · [Numerical qualification](../reports/density-query-composition-qualification-v1.json) · [Metadata qualification](../reports/density-query-composition-publication-qualification-v1.json) · [Frozen intent](../registrations/round57-density-query-composition-intent-v1.json)','',
        'Exploratory public-development comparisons after selecting parents on the same development data. Pointwise paired family intervals do not adjust for adaptive selection, multiple policies, optimizer seeds or datasets. Support contrasts use identical queries and reference populations. The1M heldout and4M projection references are distinct workloads, so their contrast is not a nested-reference scaling law. Protected/test outcomes remain closed.','']
    path=ROOT/'delivery/density-query-composition.md';path.write_text('\n'.join(lines))
    write(ROOT/'reports/density-query-composition-delivery-latest.json',dict(status='complete',source=bind(__file__),inputs=bindings,states=states,
        policy_cells=len(rows),tables=tables,figures=figures,reference_metric_bindings=reference_metrics,document=bind(path),observed_utc=now()))
    print('R57 delivery',len(rows),'policy cells;',sum(s['scores'] for s in states),'of4 score sets.',flush=True)


if __name__=='__main__':run()
