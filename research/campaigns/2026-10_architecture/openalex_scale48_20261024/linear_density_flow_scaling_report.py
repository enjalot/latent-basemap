"""Keep all R32 scale transfers, heat controls, density and query guards visible."""
from .common import *
from . import linear_density_flow_scaling as experiment
from . import linear_density_flow_scaling_evaluation as evaluation
from . import linear_density_flow_evaluation as initial
import csv
import io
import numpy as np

CASES=[(2,1000000),*experiment.CASES]
ARMS=['native','heat_uniform','heat_radius','linear_uniform','linear_radius']
LABELS=['B15','B250','B2000','fraction_0.01pct','fraction_0.1pct','fraction_1pct']


def run():
    experiment.validate();bindings=[bind(experiment.MASTER),bind(experiment.QUAL),bind(experiment.ADMISSION)]
    if evaluation.REG.exists():evaluation.validate();bindings.append(bind(evaluation.REG))
    rows=[];states=[];effects=[];sources=[];costs=[]
    def observed(p):bindings.append(bind(p));return read(p)
    for support,n in CASES:
        first=(support,n)==(2,1000000);folder=initial.BASE if first else evaluation.folder(support,n)
        registration=initial.REG if first else evaluation.REG
        source_path=experiment.case(support,n)['source_report']
        if source_path.exists():
            source=observed(source_path)
            for arm in ARMS:
                sources.append(dict(support_rows=support*1000000,reference_rows=n,arm=arm,
                    source_B15=source['source_recall'][arm],owner_graph_radius_spearman=source['owner_graph_radius_spearman'][arm],
                    mean_repeat_transport_CPU_seconds=source['flow_CPU_mean_repetition_totals'].get(arm),
                    source_target_total_CPU_ratio=source['source_target_total_flow_CPU_ratio'],
                    source_target_median_owner_CPU_ratio=source['source_target_median_owner_flow_CPU_ratio'],source_report=str(source_path)))
        for arm in ARMS:
            c=evaluation.case(support,n,arm);gp=folder/(arm+'-gate.json');g=observed(gp) if gp.exists() else None
            if g:assert g['registration']==bind(registration)
            dp=evaluation.paths.density_path(c);rho=observed(dp)['density']['0.001'].get('spearman') if dp.exists() else None
            sp=evaluation.paths.score_path(c,evaluation.PRIMARY);tp=evaluation.paths.tile_path(c,evaluation.PRIMARY)
            states.append(dict(support_rows=support*1000000,reference_rows=n,arm=arm,fit_complete=c['fit'].exists(),
                density_complete=dp.exists(),score_complete=sp.exists(),tile_complete=tp.exists(),
                gate_complete=g is not None,gate_passed=None if g is None else g['gate_passed'],
                failed_guards=[] if g is None else [k for k,v in g['gate_components'].items() if not v]))
            row=dict(support_rows=support*1000000,reference_rows=n,arm=arm,density_spearman=rho,
                density_complete=dp.exists(),query_complete=sp.exists(),source_density_report=str(dp),query_score=str(sp),
                **{k:None for k in LABELS})
            if sp.exists():
                s=observed(sp);assert s['status']=='complete'
                labels=np.load(s['arrays']['budget_labels']['path']);assert labels.tolist()==LABELS
                row.update(dict(zip(LABELS,s['global_recall'])))
            if tp.exists():
                t=observed(tp);row.update(tile_mean_loaded_references=t['loaded_references']['mean'],
                    tile_source_coverage=float(np.load(t['arrays']['coverage']['path'],mmap_mode='r').mean()),
                    tile_B15=float(np.load(t['arrays']['recall']['path'],mmap_mode='r')[:,0].mean()))
            if g:row.update(original_gate_passed=g['gate_passed'],matched_heat_transport_CPU_ratio=g['matched_heat_flow_CPU_ratio'])
            rows.append(row)
        for p in sorted(folder.glob('*-density-comparison.json')):
            d=observed(p);assert d['registration']==bind(registration)
            paired=d['paired'];ci=paired['interval95'][2]
            effects.append(dict(support_rows=support*1000000,reference_rows=n,scope='within-cell',comparison=p.name.removesuffix('-density-comparison.json'),
                metric='density_spearman',difference=paired['estimates'][2],ci95_low=None if ci is None else ci[0],ci95_high=None if ci is None else ci[1],report=str(p)))
        for p in sorted(folder.glob('*-recall.json')):
            d=observed(p)
            for record in d['records']:
                for metric,delta,ci in zip(LABELS,record['differences'],record['ci95']):effects.append(dict(support_rows=support*1000000,reference_rows=n,
                    scope='within-cell',comparison=p.name.removesuffix('-recall.json'),metric=metric,difference=delta,ci95_low=ci[0],ci95_high=ci[1],report=str(p)))
    for p in sorted(evaluation.BASE.glob('ref*m-*.json')):
        density=p.name.endswith('-density-comparison.json')
        if not density and not p.name.endswith('-recall.json'):continue
        d=observed(p);n=int(p.name.split('-')[0][3:-1])*1000000
        base=dict(support_rows=4000000,reference_rows=n,scope='support2m-to4m',comparison=p.name,report=str(p))
        if density:
            a=d['paired'];ci=a['interval95'][2];effects.append(dict(base,metric='density_spearman',difference=a['estimates'][2],ci95_low=None if ci is None else ci[0],ci95_high=None if ci is None else ci[1]))
        else:
            assert len(d['records'])==1;record=d['records'][0]
            for metric,delta,ci in zip(LABELS,record['differences'],record['ci95']):effects.append(dict(base,metric=metric,difference=delta,ci95_low=ci[0],ci95_high=ci[1]))
    for p in sorted((ROOT/'jobs').glob('r32-scale-*/receipt.json')):
        d=observed(p);costs.append(dict(id=p.parent.name,status=d['status'],wall_seconds=d['wall_seconds'],charged_cpu_seconds=d['charged_cpu_seconds'],gpu_stage_seconds=d['gpu_stage_seconds']))
    tables={}
    for name,records in [('metrics',rows),('effects',effects),('source-and-transport',sources),('costs',costs)]:
        b=io.StringIO();w=csv.DictWriter(b,fieldnames=list(dict.fromkeys(k for r in records for k in r)) or ['status']);w.writeheader();w.writerows(records)
        p=ROOT/'delivery'/('linear-density-flow-scaling-'+name+'.csv');p.write_text(b.getvalue());tables[name]=bind(p)
    figures=[]
    if rows:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        fig,axes=plt.subplots(2,3,figsize=(12,7.5),constrained_layout=True)
        colors=['#777777','#c6973c','#5691bf','#b36a78','#247258']
        for i,n in enumerate([1000000,4000000]):
            for j,(key,title,factor) in enumerate([('B15','B15 (%)',100),('fraction_0.1pct','FFR 0.1% (%)',100),('density_spearman','Density Spearman',1)]):
                ax=axes[i,j]
                for arm,color in zip(ARMS,colors):
                    series={r['support_rows']:r.get(key) for r in rows if r['reference_rows']==n and r['arm']==arm}
                    ys=[series.get(x) for x in [2000000,4000000]]
                    ax.plot([2,4],[np.nan if y is None else factor*y for y in ys],'o--',color=color,label=arm)
                ax.set_xticks([2,4],['2M','4M']);ax.set_xlim(1.8,4.2);ax.set_xlabel('Source support');ax.set_ylabel(title);ax.grid(alpha=.15)
                ax.set_title(f'{n//1000000}M references: {title}',fontsize=10)
        fig.legend(*axes[0,0].get_legend_handles_labels(),loc='outside upper center',ncol=5,frameon=False)
        for ext in ['png','svg']:
            p=ROOT/'delivery'/('linear-density-flow-scaling.'+ext);fig.savefig(p,dpi=160,bbox_inches='tight');figures.append(bind(p))
        plt.close(fig)
    lines=['# Linear density flow across the matched scale grid','',f'Observed {now()}. Both new targets are retained in every admitted cell, together with native and both matching heat controls.','',
        'The initial source-radius arm passes the original source, exact density, independent-query and transport-cost guards. The uniform control cannot authorize transfer. The three remaining support/reference cells use the same frozen parameters and preserve every original owner. Their outcomes remain visible even when a source or query guard fails.','',
        '| Support / references | Map | Source fit | Exact density | Four-start query score | Original gate |','|---|---|---|---|---|---|']
    for s in states:
        gate='Control' if not s['arm'].startswith('linear') else 'Pending' if s['gate_passed'] is None else 'Pass' if s['gate_passed'] else 'Fail: '+', '.join(s['failed_guards'])
        lines.append(f"| {s['support_rows']//1000000}M / {s['reference_rows']//1000000}M | {s['arm']} | {'Complete' if s['fit_complete'] else 'Pending'} | {'Complete' if s['density_complete'] else 'Pending'} | {'Complete' if s['score_complete'] else 'Pending'} | {gate} |")
    lines+=['','| Support / references | Map | B15 | B250 | B2000 | FFR .01% | FFR .1% | FFR 1% | Density Spearman |','|---|---|---:|---:|---:|---:|---:|---:|---:|']
    for r in rows:
        values=['Pending' if r[k] is None else f'{100*r[k]:.4f}%' for k in LABELS]
        density=('Undefined' if r['density_complete'] else 'Pending') if r['density_spearman'] is None else f"{r['density_spearman']:.6f}"
        lines.append(f"| {r['support_rows']//1000000}M / {r['reference_rows']//1000000}M | {r['arm']} | "+' | '.join(values)+' | '+density+' |')
    if figures:lines+=['','![Separate retrieval and density comparisons](linear-density-flow-scaling.png)','']
    lines+=['The unchanged gates require density gain over native of at least .01 with positive paired lower bound; density loss versus matched heat at most .001, with lower bound at least −.002; B15 mean loss versus heat at most .001; all six query-budget and tile-B15 lower bounds at least −.002; unchanged loading and source coverage; and transport CPU ratio at most .75. These are separate constraints, not a composite score.','',
        'Transport CPU is the paired mean of repeated field-transport work. It excludes inherited reference fitting, source preparation, query placement, source lookup and evaluation. The scheduler CSV covers jobs with the r32-scale prefix, including unsuccessful attempts; inherited fits and shared matched-support placement/scoring jobs remain in the campaign ledger. It is not a complete end-to-end pipeline cost. Shared-host timings are not end-to-end latency or hardware-generalization evidence.','',
        'The 1M heldout and 4M projection reference populations differ; within each population, support contrasts retain reference/query identities. Plot segments connect observations without fitting a scaling law. Pointwise query-family and IID-anchor density intervals do not include adaptive selection, optimizer seeds or dataset variation. Source-only owner-radius proxies remain separate from exact whole-reference density.','',
        '[All six query metrics, tile load and density](linear-density-flow-scaling-metrics.csv) · [Paired effects](linear-density-flow-scaling-effects.csv) · [Source proxies and repeated transport cost](linear-density-flow-scaling-source-and-transport.csv) · [Charged scale-job work](linear-density-flow-scaling-costs.csv)','',
        '[Initial experiment](linear-density-flow.md) · [Scale registration](../registrations/round32-linear-density-flow-scaling-v1.json) · [Heat transfer controls](density-transport-scaling.md) · [Whole-owner density uncertainty](linear-flow-owner-bootstrap.md) · [Metric definitions](metric-card.md)','']
    p=ROOT/'delivery/linear-density-flow-scaling.md';p.write_text('\n'.join(lines))
    write(ROOT/'reports/linear-density-flow-scaling-delivery-latest.json',dict(status='complete',source=bind(__file__),inputs=bindings,states=states,tables=tables,figures=figures,document=bind(p),observed_utc=now()))
    print('Linear density-flow matched grid:',sum(s['score_complete'] for s in states),'of20 query maps;',sum(s['gate_complete'] for s in states),'of8 gates.',flush=True)


if __name__=='__main__':run()
