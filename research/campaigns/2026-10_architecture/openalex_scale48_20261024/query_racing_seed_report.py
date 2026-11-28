"""All local seeds, query allocations and retrieval budgets, including pending work."""
from .common import *
from . import query_racing_seed_replications as study
import csv
import io
import numpy as np

LABELS=['B15','B250','B2000','fraction_0.01pct','fraction_0.1pct','fraction_1pct']


def run():
    study.validate();bindings=[bind(study.MASTER),bind(study.INTENT),bind(study.QUAL)]
    decision=read(study.DECISION) if study.DECISION.exists() else None
    if decision:bindings.append(bind(study.DECISION))
    metrics=[];effects=[];inverse=[];costs=[];work=[];states=[]
    methods={'four_start':study.parent.BASELINE,**study.parent.METHODS}
    for seed in [42,*study.NEW_SEEDS]:
        c=study.ladder.case(study.COUNT) if seed==42 else study.case(seed)
        gate=c['gate'];g=read(gate) if gate.exists() else None
        if g:bindings.append(bind(gate))
        states.append(dict(seed=seed,fit_complete=c['fit'].exists(),gate_complete=g is not None,
            completed_shards=len(list(c['folder'].glob('part-*.json'))),
            gates={} if g is None else {v['arm']:v['gate_passed'] for v in g['records']}))
        for arm,method in methods.items():
            for view,path in [('global',study.score_path(seed,method)),('tile',study.tile_path(seed,method))]:
                if not path.exists():continue
                s=read(path);assert s['status']=='complete';bindings.append(bind(path))
                a=np.load(s['arrays']['recall']['path']);np.testing.assert_array_equal(np.load(s['arrays']['budget_labels']['path']),LABELS)
                metrics.append(dict(seed=seed,arm=arm,view=view,**{k:float(a[:,j].mean()) for j,k in enumerate(LABELS)},score=str(path)))
                key=hashlib.sha256(str(path).encode()).hexdigest()[:24];p=ROOT/'reports/recall-budgets'/key/'summary.json'
                if p.exists():
                    r=read(p);assert r['input']['score']==bind(path);bindings.append(bind(p))
                    for v in r['descriptions']:
                        for j,q in enumerate(v['quantile_levels']):
                            inverse.append(dict(seed=seed,arm=arm,view=view,target=v['target_recall'],quantile=q,
                                attainable_fraction=v['attainable_fraction'],budget=v['unconditional_budget_quantiles'][j],
                                full_reference_fraction=v['unconditional_fraction_quantiles'][j],report=str(p)))
            p=study.placement(seed,method)
            if arm=='four_start' or not p.exists():continue
            r=read(p);bindings.append(bind(p))
            work.append(dict(seed=seed,arm=arm,cpu_seconds=r['method_cpu_seconds'],worker_wall_seconds=r['method_worker_wall_seconds'],
                request_cpu_median=r['method_cpu_quantiles'][1],request_cpu_p95=r['method_cpu_quantiles'][2],
                mean_sweeps=r['mean_sweeps'],mean_proposals=r['mean_proposals'],scope=r['timing_scope_adapter']))
        if g:
            for v in g['records']:
                for j,label in enumerate(LABELS):
                    d=v['global_comparison'];effects.append(dict(seed=seed,arm=v['arm'],measure=label,
                        difference=d['differences'][j],ci95_low=d['ci95'][j][0],ci95_high=d['ci95'][j][1],gate_passed=v['gate_passed']))
    for p in sorted((ROOT/'jobs').glob('r30-local-seed*/receipt.json')):
        r=read(p);bindings.append(bind(p));costs.append(dict(job=p.parent.name,status=r['status'],wall_seconds=r['wall_seconds'],
            charged_cpu_seconds=r['charged_cpu_seconds'],gpu_stage_seconds=r['gpu_stage_seconds'],receipt=str(p)))
    tables={}
    for label,rows in [('metrics',metrics),('effects',effects),('inverse-budgets',inverse),('work',work),('costs',costs)]:
        buf=io.StringIO();w=csv.DictWriter(buf,fieldnames=list(dict.fromkeys(k for r in rows for k in r)) or ['status']);w.writeheader();w.writerows(rows)
        p=ROOT/'delivery'/('query-racing-local-seeds-'+label+'.csv');p.write_text(buf.getvalue());tables[label]=bind(p)
    status='Waiting for the existing seed42 nested4M primary gate.' if decision is None else (
        'Admitted on both existing new seeds; all three search allocations remain in the roster.' if decision['replication_admitted'] else
        'Closed because the seed42 nested4M primary gate failed. No new-seed search was admitted.')
    lines=['# Local-seed replication of selective query search','',f'Observed {now()}. {status}','',
        'The reference maps use fixed2M coarse source support, the same4M projection identities and the original256-to512 owner hierarchy. '
        'Seeds42,43,44 change local initialization and occupancy sampling together. This does not replicate the separate direct512 actual4M-support map, the coarse neural fit, the partition or another dataset.','',
        'The unchanged R30 methods allocate six full starts, eight starts with half retained after the first sweep, or eight full starts. '
        'Halving8to4 remains primary. Every method is compared with its own map’s four-start control under all original six-budget and tile-recall guards. '
        'No new fit or earlier fit admission is introduced; the original canonical-neural barrier, resource caps and cutoff remain active.','',
        '| Seed | Reference fit | Search shards | Six-budget gate |','|---|---|---:|---|']
    for s in states:
        gates=', '.join(k+': '+('pass' if v else 'fail') for k,v in s['gates'].items()) or 'Pending'
        lines.append(f"| {s['seed']} | {'Complete' if s['fit_complete'] else 'Pending'} | {s['completed_shards']}/8 | {gates} |")
    lines+=['','| Seed | Search | Global B15 | Global B250 | Global B2000 | FFR.01% | FFR.1% | FFR1% |',
        '|---|---|---:|---:|---:|---:|---:|---:|']
    for seed in [42,*study.NEW_SEEDS]:
        for arm in methods:
            r=next((v for v in metrics if v['seed']==seed and v['arm']==arm and v['view']=='global'),None)
            values=['Pending']*6 if r is None else [f'{100*r[k]:.4f}%' for k in LABELS]
            lines.append(f'| {seed} | {arm} | '+' | '.join(values)+' |')
    summary=study.BASE/'summary.json'
    if summary.exists():
        s=read(summary);assert s['registration']==bind(study.MASTER);bindings.append(bind(summary))
        lines+=['','| Method | B15 mean across3seeds | Sample SD | Minimum–maximum |','|---|---:|---:|---:|']
        for d in s['descriptive_local_seed_dispersion']:
            lines.append(f"| {d['method']} | {100*d['mean'][0]:.4f}% | {100*d['standard_deviation'][0]:.4f}pp | {100*d['minimum'][0]:.4f}%–{100*d['maximum'][0]:.4f}% |")
    lines+=['','The paired public-query intervals describe each map’s query variation. Three-seed means, sample standard deviations and ranges are descriptive; '
        'query bootstraps do not provide optimizer-seed population intervals. Every seed is retained regardless of its gate.','',
        'Reference density, diffuse mass, collisions and geometry are inherited from each unchanged seed map. Separate query placements receive global and tile retrieval, '
        'source-distance excess, inverse budgets and cohort diagnostics. Search timers exclude inherited source lookup and setup; scheduler receipts retain complete staged costs.','',
        ' · '.join(f'[{key}](query-racing-local-seeds-{key}.csv)' for key in tables),'',
        '[Existing fit and four-start seed roster](query-multistart-local-seeds.md) · [Nested reference-count study](query-racing-reference-ladder.md) · '
        '[Actual-support search grid](query-racing.md) · [Frozen seed-search intent](../registrations/query-racing-local-seed-intent-v1.json)','']
    doc=ROOT/'delivery/query-racing-local-seeds.md';doc.write_text('\n'.join(lines))
    write(ROOT/'reports/query-racing-local-seed-delivery-latest.json',dict(status='complete' if summary.exists() else 'partial',
        states=states,inputs=bindings,document=bind(doc),tables=tables,source=bind(__file__),observed_utc=now()))
    print('R30 local-seed delivery:',len(metrics),'score rows;',sum(s['gate_complete'] for s in states),'gates.',flush=True)


if __name__=='__main__':run()
