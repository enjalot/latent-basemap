"""Keep source selection, independent-query outcomes and shared costs distinct."""
from .common import *
from . import plane_pursuit as experiment
from . import plane_pursuit_evaluation as evaluation
import csv
import io
import numpy as np


def run():
    sources=[];states=[];metrics=[];gates=[];costs=[]
    transfer=read(evaluation.TRANSFER) if evaluation.TRANSFER.exists() else None
    for support,count in experiment.CASES:
        c=experiment.case(support,count)
        if c['source_report'].exists():
            s=read(c['source_report']);assert s['registration']==bind(experiment.MASTER)
            for r in s['arms']:
                sources.append(dict(support_rows=support*1000000,reference_rows=count,
                    panel=c['panel'],native_mean_source_recall=s['native_mean_source_recall'],
                    primary_source_gate_passed=s['primary_source_gate_passed'],report=str(c['source_report']),**r))
        for arm in evaluation.ARMS:
            x=evaluation.case(support,count,arm)
            state=dict(support_rows=support*1000000,reference_rows=count,panel=c['panel'],arm=arm,name=x['name'],
                fit_complete=x['fit'].exists(),query_registration=x['query_registration'].exists(),gate_complete=x['gate'].exists())
            if x['gate'].exists():
                g=read(x['gate']);assert g['registration']==bind(evaluation.REG)
                state['query_gate_passed']=g['query_gate_passed'];gates.append(dict(state,gate=g,report=bind(x['gate'])))
            states.append(state)
            for method in experiment.METHODS:
                for view,getpath in [('global',evaluation.voxel.score_path),('tile',evaluation.voxel.tile_path)]:
                    p=getpath(x,method)
                    if not p.exists():continue
                    s=read(p);assert s['status']=='complete';b=s['arrays']['budget_labels'];assert bind(b['path'])==b
                    labels=np.load(b['path'])
                    row=dict(state,method=method,view=view,score_path=str(p))
                    if view=='global':values=s['global_recall']
                    else:
                        a=s['arrays'];values=np.load(a['recall']['path']).mean(0)
                        row['source_coverage']=float(np.load(a['coverage']['path']).mean());row['mean_owner_load']=s['loaded_references']['mean']
                    row.update({str(k):float(v) for k,v in zip(labels,values)})
                    dp=evaluation.voxel.density_path(x)
                    if dp.exists():
                        density=read(dp);row['reference_density_spearman']=density['density']['0.001'].get('spearman')
                    metrics.append(row)
    for p in sorted((ROOT/'jobs').glob('*/receipt.json')):
        if 'plane-pursuit' not in p.parent.name and not p.parent.name.startswith('r27-'):continue
        r=read(p);costs.append(dict(id=p.parent.name,status=r['status'],wall_seconds=r['wall_seconds'],
            charged_cpu_seconds=r['charged_cpu_seconds'],gpu_stage_seconds=r['gpu_stage_seconds'],
            receipt_path=str(p)))
    csvs={}
    for label,rows in [('sources',sources),('metrics',metrics),('costs',costs)]:
        buffer=io.StringIO()
        if rows:
            w=csv.DictWriter(buffer,fieldnames=list(dict.fromkeys(k for r in rows for k in r)));w.writeheader();w.writerows(rows)
        p=ROOT/'delivery'/('plane-pursuit-'+label+'.csv');p.write_text(buffer.getvalue());csvs[label]=bind(p)
    lines=['# Projection pursuit inside fixed tiles','',
        'The native 2D and 3D reference fits are reused. Each owner receives 32 fixed candidate planes, scored by its reference source15 recall after final packing. The eight- and 32-plane hybrids retain the native chart unless a plane strictly improves that reference objective. The pure 32-plane arm has no native fallback. Queries do not select planes.','',
        'Source selection and query transfer are separate. Only hybrid32 can open each initial gate, while every candidate outcome remains reported. All original tile memberships and bounds remain fixed.','',
        '| Support | References | Arm | Reference source recall | Change vs native | Owners using a plane | Source threshold |',
        '| ---: | ---: | --- | ---: | ---: | ---: | --- |']
    for r in sources:
        lines.append(f"| {r['support_rows']:,} | {r['reference_rows']:,} | {r['arm']} | {100*r['mean_source_recall']:.4f}% | {100*r['full_population_gain']:+.4f} pp | {r['owners_using_projection']}/512 | {'Pass' if r['source_gate_passed'] else 'Fail'} |")
    if not sources:lines+=['','The initial source screen is still running.']
    if transfer is not None:lines+=['','Transfer status: '+('admitted to all remaining matched cases.' if transfer['transfer_admitted'] else 'closed; no conditional case is admitted.')]
    lines+=['','Primary independent-query outcomes use four starts and all six global budgets:',
        '','| Support | References | Map | B15 | B250 | B2000 | FFR 0.01% | FFR 0.1% | FFR 1% | Density Spearman |',
        '| ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |']
    for r in metrics:
        if r['view']!='global' or r['method']!=evaluation.PRIMARY:continue
        values=[v for k,v in r.items() if k.startswith('B') or k.startswith('FFR')]
        # Labels come from the bound score arrays, whose canonical six-column
        # order is fixed by the unchanged scorer.
        score=read(r['score_path']);values=score['global_recall']
        rho=r.get('reference_density_spearman');density='Pending' if rho is None else f'{rho:.5f}'
        lines.append(f"| {r['support_rows']:,} | {r['reference_rows']:,} | {r['arm']} | "+' | '.join(f'{100*v:.3f}%' for v in values)+f' | {density} |')
    for r in gates:
        g=r['gate'];failed=[k for k,v in g['gate_components'].items() if not v]
        lines+=['',f"{r['arm']} at {r['support_rows']:,} support / {r['reference_rows']:,} references: "+
            ('passes all registered query guards.' if g['query_gate_passed'] else 'fails '+', '.join(failed)+'.')]
    lines+=['',f"Recorded incremental work: {sum(r['wall_seconds'] for r in costs):,.1f} summed wall seconds and {sum(r['charged_cpu_seconds'] for r in costs):,.1f} charged CPU seconds. These sums are not makespan or per-query latency. The source search is shared across all three outputs. Reused native/3D fit costs remain in their original dossiers and must not be counted three times.",'',
        'The metrics CSV retains all completed query rules and global/tile views. Source coverage, eligible owner loading, density, inverse candidate budgets and query cost measure different aspects. Support-size comparisons hold reference population and query rule fixed; 1M heldout and 4M projection references do not define a nested scaling curve.','',
        '[Protocol](next-plane-pursuit-screen.md) · [Reference-source outcomes](plane-pursuit-sources.csv) · [All metrics](plane-pursuit-metrics.csv) · [Incremental costs](plane-pursuit-costs.csv) · [Metric definitions](metric-card.md)','']
    doc=ROOT/'delivery/plane-pursuit.md';doc.write_text('\n'.join(lines))
    stamp=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ');out=ROOT/'reports/plane-pursuit-deliveries'/(stamp+'.json')
    immutable(out,dict(status='complete',source=bind(Path(__file__)),registration=bind(experiment.MASTER),
        states=states,sources=sources,gates=gates,transfer=transfer,metrics=metrics,costs=costs,
        document=bind(doc),csv=csvs,observed_utc=now()))
    write(ROOT/'reports/plane-pursuit-delivery-latest.json',dict(report=bind(out),document=bind(doc),csv=csvs))
    print('R27 delivery:',len(sources),'source outputs;',len(gates),'query gates.',flush=True)


if __name__=='__main__':run()
