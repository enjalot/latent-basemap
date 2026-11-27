"""All R30 allocation arms, paired metrics and separately measured work."""
from .common import *
from . import query_racing as experiment
import csv
import io
import numpy as np

LABELS=['B15','B250','B2000','fraction_0.01pct','fraction_0.1pct','fraction_1pct']
DISPLAY=['B15','B250','B2000','FFR 0.01%','FFR 0.1%','FFR 1%']


def run():
    master=read(experiment.MASTER);inputs=[bind(experiment.MASTER)];metrics=[];effects=[];work=[];states=[];costs=[]
    decision_path=experiment.BASE/'transfer-admitted.json'
    decision=read(decision_path) if decision_path.exists() else None
    if decision:inputs.append(bind(decision_path))
    for support,count in experiment.CASES:
        c=experiment.case(support,count);gate=read(c['gate']) if c['gate'].exists() else None
        if gate:assert gate['master']==bind(experiment.MASTER);inputs.append(bind(c['gate']))
        states.append(dict(support_rows=support*1000000,reference_rows=count,staged=c['registration'].exists(),
            gate_complete=gate is not None,gate_results=None if gate is None else {r['arm']:r['gate_passed'] for r in gate['records']}))
        for arm,method in [('four_start',experiment.BASELINE),*experiment.METHODS.items()]:
            for view,p in [('global',experiment.inherited.score_path(c,method)),('tile',experiment.inherited.tile_path(c,method))]:
                if not p.exists():continue
                r=read(p);assert r['status']=='complete';inputs.append(bind(p))
                labels=np.load(r['arrays']['budget_labels']['path'])
                values=r['global_recall'] if view=='global' else np.load(r['arrays']['recall']['path']).mean(0).tolist()
                metrics.append(dict(support_rows=support*1000000,reference_rows=count,arm=arm,method=method,view=view,
                    score=str(p),**{str(k):float(v) for k,v in zip(labels,values)}))
            pp=experiment.existing.placement(c,method)
            if arm=='four_start' or not pp.exists():continue
            p=read(pp);assert p['registration']==bind(c['registration']);inputs.append(bind(pp))
            work.append(dict(support_rows=support*1000000,reference_rows=count,arm=arm,
                source_proxy_before=p['source_proxy_before'],source_proxy_after=p['source_proxy_after'],
                mean_sweeps=p['mean_sweeps'],mean_proposals=p['mean_proposals'],
                cpu_seconds=p['method_cpu_seconds'],worker_wall_seconds=p['method_worker_wall_seconds'],
                median_request_cpu_seconds=p['method_cpu_quantiles'][1],p95_request_cpu_seconds=p['method_cpu_quantiles'][2],
                median_request_wall_seconds=p['method_wall_quantiles'][1],p95_request_wall_seconds=p['method_wall_quantiles'][2],
                placement_elapsed_seconds=p['elapsed_seconds'],
                placement_elapsed_scope=p.get('timing_scope_adapter','Original monolithic shared placement, including preparation.'),
                execution_adapter=p.get('execution_adapter',{}).get('path','original monolithic placement'),report=str(pp)))
        for filename in ['vs-four-start.json','vs-uniform6.json','uniform8-vs-race.json']:
            p=c['folder']/filename
            if not p.exists():continue
            r=read(p);assert r['status']=='complete';inputs.append(bind(p))
            for record in r['records']:
                for label,delta,ci in zip(DISPLAY,record['differences'],record['ci95']):
                    effects.append(dict(scope='within-cell',support_rows=support*1000000,reference_rows=count,
                        comparison=filename.removesuffix('.json'),candidate=record['name'],measure=label,
                        difference=delta,ci95_low=ci[0],ci95_high=ci[1],report=str(p)))
    for p in sorted((experiment.BASE/'support-effects').glob('*.json')):
        r=read(p);assert r['status']=='complete';inputs.append(bind(p))
        for record in r['records']:
            for label,delta,ci in zip(DISPLAY,record['differences'],record['ci95']):
                effects.append(dict(scope='support2m-to4m',support_rows=4000000,
                    reference_rows=int(p.name.split('-')[0][3:-1])*1000000,comparison=p.stem,candidate=record['name'],
                    measure=label,difference=delta,ci95_low=ci[0],ci95_high=ci[1],report=str(p)))
    for p in sorted((ROOT/'jobs').glob('r30-*/receipt.json')):
        r=read(p);inputs.append(bind(p));costs.append(dict(id=p.parent.name,status=r['status'],wall_seconds=r['wall_seconds'],
            charged_cpu_seconds=r['charged_cpu_seconds'],gpu_stage_seconds=r['gpu_stage_seconds'],receipt=str(p)))
    tables={}
    for key,rows in [('metrics',metrics),('effects',effects),('work',work),('costs',costs)]:
        buf=io.StringIO();writer=csv.DictWriter(buf,fieldnames=list(dict.fromkeys(k for row in rows for k in row)) or ['status'])
        writer.writeheader();writer.writerows(rows);p=ROOT/'delivery'/('query-racing-'+key+'.csv');p.write_text(buf.getvalue());tables[key]=bind(p)
    figures=[]
    if metrics:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        fig,axes=plt.subplots(2,3,figsize=(12,7),constrained_layout=True)
        arms=['four_start',*experiment.METHODS];colors=['#777777','#a18045','#277758','#577eb2']
        for i,n in enumerate([1000000,4000000]):
            for j,(key,title) in enumerate([('B15','B15 (%)'),('fraction_1pct','FFR1% (%)'),('cpu_seconds','Query-search CPU seconds')]):
                for arm,color in zip(arms,colors):
                    if key=='cpu_seconds':series={r['support_rows']:r[key] for r in work if r['reference_rows']==n and r['arm']==arm}
                    else:series={r['support_rows']:100*r[key] for r in metrics if r['reference_rows']==n and r['arm']==arm and r['view']=='global'}
                    if series:axes[i,j].plot([2,4],[series.get(x,np.nan) for x in [2000000,4000000]],'o--',color=color,label=arm)
                axes[i,j].set_xticks([2,4],['2M','4M']);axes[i,j].set_xlim(1.8,4.2);axes[i,j].set_xlabel('Source support')
                axes[i,j].set_ylabel(title);axes[i,j].set_title(f'{n//1000000}M references');axes[i,j].grid(alpha=.15)
        fig.legend(*axes[0,0].get_legend_handles_labels(),loc='outside upper center',ncol=4,frameon=False)
        for ext in ['png','svg']:
            p=ROOT/'delivery'/('query-racing.'+ext);fig.savefig(p,dpi=160,bbox_inches='tight');figures.append(bind(p))
        plt.close(fig)
    lines=['# Allocating query search across promising starts','',
        f'Observed {now()}. This insertion-only experiment keeps every reference map and owner unchanged. It tests whether more first passes and selective second passes improve independent-query retrieval.', '',
        '| Arm | First passes | Second passes | Maximum eight-direction sweeps |',
        '|---|---:|---:|---:|','| Existing four-start comparator | 4 | 4 | 8 |',
        '| uniform6 | 6 | 6 | 12 |','| halving8to4 | 8 | 4 best first-pass scores | 12 |',
        '| uniform8 | 8 | 8 | 16 |','',
        'All start sets use the same deterministic farthest-first traversal of fifteen same-owner source anchors. '
        'The pruned arm ranks first passes by the exact owner-source15 objective and resolves ties by traversal order. '
        'The second pass retains the original shifted search directions. All arms retain the earlier single-start result on exact score ties; '
        'discarded race trajectories retain their first-pass candidate. Duplicate anchor positions can reduce the actual number of starts.', '',
        'The unusual connection is [Jamieson and Talwalkar\'s successive-halving method](https://proceedings.mlr.press/v51/jamieson16.html) '
        'for allocating optimization resources. Here a start is a deterministic query-search trajectory, and a sweep is its resource increment. '
        'Early score plateaus can conceal a better second pass; no bandit convergence or speed guarantee is assumed. '
        'Uniform8 is an unpruned quality/cost control, and uniform6 matches the race\'s maximum sweep count. Equal sweep counts do not imply equal proposals or runtime.', '',
        'The first case uses actual2M support and heldout1M references. Each arm must gain at least .001 B15 with a positive paired lower bound over the existing four-start inserter, '
        'keep the other five global-budget lower bounds at least −.002, and keep tile-B15 lower bound at least −.002. '
        'If any arm passes, all three transfer unchanged to the remaining matched2M/4M-support by1M/4M-reference cells. '
        'No individual transfer outcome selects other cells, and no8M extension is authorized.', '',
        'Conditional transfer: '+('pending initial evaluation.' if decision is None else 'admitted for all three arms.' if decision['transfer_admitted'] else 'closed by the initial gates.'), '',
        '| Support | References | Stage | Candidate gates |','|---:|---:|---|---|']
    for r in states:
        stage='Evaluated' if r['gate_complete'] else 'Queued' if r['staged'] else 'Conditional / unstarted'
        gates='Pending' if r['gate_results'] is None else '; '.join(k+': '+('pass' if v else 'fail') for k,v in r['gate_results'].items())
        lines.append(f"| {r['support_rows']:,} | {r['reference_rows']:,} | {stage} | {gates} |")
    lines+=['','| Support | References | Arm | B15 | B250 | B2000 | FFR 0.01% | FFR 0.1% | FFR 1% |',
        '|---:|---:|---|---:|---:|---:|---:|---:|---:|']
    for r in metrics:
        if r['view']=='global':lines.append(f"| {r['support_rows']:,} | {r['reference_rows']:,} | {r['arm']} | "+' | '.join(f'{100*r[k]:.4f}%' for k in LABELS)+' |')
    if figures:lines+=['','![Query quality and separately measured search cost](query-racing.png)','']
    lines+=['','The CPU panel contains this round’s three separately timed candidates; the inherited four-start timer is not mixed into that comparison. '
        'Lines connect the two observed support sizes without fitting a scaling law. Native four-start results may exist before a conditional treatment runs. The two reference populations are distinct, so their difference is not a nested-reference scaling effect. '
        'Support contrasts hold the reference population fixed. Reference density, shape, tissue, tile loading and source-neighbor coverage are unchanged. '
        'Query geometry, source-region agreement, excess source distance, cohorts and inverse-budget tails remain separate diagnostics.', '',
        '| Support / references | Arm | Mean sweeps | Mean proposals | CPU seconds | Worker wall seconds |',
        '|---|---|---:|---:|---:|---:|']
    for r in work:lines.append(f"| {r['support_rows']//1000000}M / {r['reference_rows']//1000000}M | {r['arm']} | {r['mean_sweeps']:.3f} | {r['mean_proposals']:.2f} | {r['cpu_seconds']:.3f} | {r['worker_wall_seconds']:.3f} |")
    lines+=['','Each arm runs separately. A fixed query-index rotation spreads execution-order effects. Per-request CPU and wall-time median/p95 are exported, '
        'but these measurements share workers and host contention; they exclude reused source-anchor lookup and preparation and are not isolated end-to-end latency. '
        'The scheduler ledger includes all shared placement, assembly and evaluation jobs. Reference-map costs remain with their original fits.', '',
        'The three transferred cells execute in eight independent 512-query batches each, preserving global query-index rotation and the original numerical worker. '
        'Their original output arrays are assembled and published unchanged after row-coverage, input-hash and independent-request checks. '
        'Per-arm CPU and worker-wall totals above cover all eight batches. The placement JSON elapsed field measures assembly only for these cells; '
        'it must not be compared with the initial monolithic elapsed field as total placement time. The work CSV records each field’s scope, '
        'and the scheduler CSV retains all 24 batches and three assemblies, including shared preparation. '
        '[Batch qualification](../reports/query-racing-shards-qualification-v1.json) and '
        '[admission](../registrations/query-racing-shards-admission-v1.json) bind the unchanged scientific work.', '',
        f"Completed incremental work totals {sum(r['charged_cpu_seconds'] for r in costs)/3600:.4f} charged CPU core-hours and "
        f"{sum(r['gpu_stage_seconds'] for r in costs)/3600:.4f} GPU-stage hours.", '',
        'Qualification replays each split two-pass trajectory against the original optimizer, including exact scores and proposal counts; '
        'it also checks uniform-arm replays, allocation ties, duplicate/zero-radius cases, legal owner endpoints and independent/reversed requests. '
        'The unpruned eight-start proxy must dominate both reduced allocations, without assuming that the same relation holds for global evaluation recall.', '',
        'All public-development intervals are pointwise and conditional on fixed maps. They do not adjust for the three candidate tests, adaptive research selection, optimizer seeds or datasets. '
        'No evaluation truth is used to select starts, survivors or final positions. Protected/test outcomes remain closed.', '',
        '[All six-budget metrics](query-racing-metrics.csv) · [Paired effects](query-racing-effects.csv) · [Per-arm work](query-racing-work.csv) · '
        '[Scheduler costs](query-racing-costs.csv) · [Original four-start method](round19-query-multistart.md) · [Metric definitions](metric-card.md)','']
    doc=ROOT/'delivery/query-racing.md';doc.write_text('\n'.join(lines))
    stamp=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ');out=ROOT/'reports/query-racing-deliveries'/(stamp+'.json')
    immutable(out,dict(status='complete',registration=bind(experiment.MASTER),source=bind(Path(__file__)),inputs=inputs,
        states=states,metrics=metrics,effects=effects,work=work,costs=costs,decision=decision,document=bind(doc),csv=tables,figures=figures,observed_utc=now()))
    write(ROOT/'reports/query-racing-delivery-latest.json',dict(report=bind(out),document=bind(doc),csv=tables,figures=figures))
    print('R30 delivery:',sum(r['gate_complete'] for r in states),'evaluated cells;',len(work),'work records.',flush=True)


if __name__=='__main__':run()
