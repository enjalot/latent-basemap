"""Readable delivery for the registered R28 source and query controls."""
from .common import *
from . import dimensional_annealing as experiment
from . import dimensional_annealing_evaluation as evaluation
from . import dimensional_annealing_contrasts_v2 as contrasts
import csv
import io
import numpy as np


def run():
    sources=[];metrics=[];gates=[];effects=[];costs=[];states=[]
    transfer=read(evaluation.TRANSFER) if evaluation.TRANSFER.exists() else None
    for support,count in experiment.CASES:
        c=experiment.case(support,count)
        if c['source_report'].exists():
            result=read(c['source_report']);assert result['registration']==bind(experiment.MASTER)
            for row in result['arms']:
                sources.append(dict(support_rows=support*1000000,reference_rows=count,
                    native_source_recall=result['native_mean_source_recall'],report=str(c['source_report']),**row))
        for arm in evaluation.ARMS:
            x=evaluation.case(support,count,arm)
            states.append(dict(support_rows=support*1000000,reference_rows=count,arm=arm,
                fit_complete=x['fit'].exists(),gate_complete=x['gate'].exists()))
            if x['gate'].exists():
                g=read(x['gate']);assert g['registration']==bind(evaluation.REG)
                gates.append(dict(support_rows=support*1000000,reference_rows=count,arm=arm,
                    passed=g['query_gate_passed'],failed_components=[k for k,v in g['gate_components'].items() if not v],report=str(x['gate'])))
                for comparator,result in g['comparisons'].items():
                    r=result['global_comparison']
                    for budget,delta,ci in zip(['B15','B250','B2000','FFR 0.01%','FFR 0.1%','FFR 1%'],r['differences'],r['ci95']):
                        effects.append(dict(support_rows=support*1000000,reference_rows=count,arm=arm,
                            comparator=comparator,budget=budget,difference=delta,ci95_low=ci[0],ci95_high=ci[1]))
            dp=evaluation.voxel.density_path(x)
            rho=read(dp)['density']['0.001'].get('spearman') if dp.exists() else None
            for method in experiment.METHODS:
                for view,path in [('global',evaluation.voxel.score_path(x,method)),('tile',evaluation.voxel.tile_path(x,method))]:
                    if not path.exists():continue
                    r=read(path);assert r['status']=='complete';arrays=r['arrays']
                    labels=np.load(arrays['budget_labels']['path'])
                    value=r['global_recall'] if view=='global' else np.load(arrays['recall']['path']).mean(0).tolist()
                    row=dict(support_rows=support*1000000,reference_rows=count,arm=arm,method=method,view=view,
                        density_spearman=rho,score=str(path));row.update({str(k):float(v) for k,v in zip(labels,value)})
                    if view=='tile':row.update(mean_loading=r['loaded_references']['mean'],mean_coverage=float(np.load(arrays['coverage']['path']).mean()))
                    metrics.append(row)
    for p in sorted((ROOT/'jobs').glob('*/receipt.json')):
        if 'dimensional-annealing' not in p.parent.name and not p.parent.name.startswith('r28-'):continue
        r=read(p);costs.append(dict(id=p.parent.name,status=r['status'],wall_seconds=r['wall_seconds'],
            charged_cpu_seconds=r['charged_cpu_seconds'],gpu_stage_seconds=r['gpu_stage_seconds'],receipt=str(p)))
    auxiliary=[];auxiliary_effects=[]
    for p in sorted(contrasts.BASE.glob('*.json')):
        suffix=next((s for s in ['-retrieval.json','-density-comparison.json'] if p.name.endswith(s)),None)
        if suffix is None:continue
        key=p.name[:-len(suffix)];rp=ROOT/'registrations/dimensional-annealing-contrasts'/(key+'.json')
        pair=read(rp);result=read(p)
        assert pair['master']==bind(contrasts.REG) and result['status']=='complete'
        a,b=pair['control_case'],pair['candidate_case'];auxiliary.append(bind(p))
        common=dict(comparison=key,control_arm=a['arm'],candidate_arm=b['arm'],
            control_support_rows=a['support']*1000000,candidate_support_rows=b['support']*1000000,
            control_reference_rows=a['count'],candidate_reference_rows=b['count'],report=str(p))
        if suffix=='-retrieval.json':
            assert result['registration']==bind(rp) and len(result['records'])==1
            record=result['records'][0]
            for label,delta,ci in zip(['B15','B250','B2000','FFR 0.01%','FFR 0.1%','FFR 1%'],record['differences'],record['ci95']):
                auxiliary_effects.append(dict(common,measure=label,difference=delta,ci95_low=ci[0],ci95_high=ci[1],
                    uncertainty=result['bootstrap']))
        else:
            assert result['registration']==bind(contrasts.REG)
            paired=result['paired'];ci=paired['interval95'][2]
            auxiliary_effects.append(dict(common,measure='density Spearman',control_value=paired['estimates'][0],
                candidate_value=paired['estimates'][1],difference=paired['estimates'][2],
                ci95_low=None if ci is None else ci[0],ci95_high=None if ci is None else ci[1],
                uncertainty=result['uncertainty']))
    artifacts={}
    for key,rows in [('sources',sources),('metrics',metrics),('paired-effects',effects),('auxiliary-effects',auxiliary_effects),('costs',costs)]:
        b=io.StringIO()
        if rows:
            writer=csv.DictWriter(b,fieldnames=list(dict.fromkeys(k for row in rows for k in row)));writer.writeheader();writer.writerows(rows)
        p=ROOT/'delivery'/('dimensional-annealing-'+key+'.csv');p.write_text(b.getvalue());artifacts[key]=bind(p)
    lines=['# Dimensional annealing with matched extra-optimization controls','',
        'Each map retains its original 2D tile membership and bounds. The two candidates reuse the saved 3D fit: abrupt250 projects immediately, while anneal250 relaxes through four progressively thinner 3D stages and ends in 2D. Native250 receives the same five 50-update blocks. These match added iterations, not FLOPs or upstream fit cost.','',
        '| Support | References | Arm | Reference source recall | Change from native | Change from native250 | Source gate |',
        '| ---: | ---: | --- | ---: | ---: | ---: | --- |']
    for r in sources:
        lines.append(f"| {r['support_rows']:,} | {r['reference_rows']:,} | {r['arm']} | {100*r['mean_source_recall']:.4f}% | {100*r['full_population_gain']:+.4f} pp | {100*r['gain_vs_extra_dose']:+.4f} pp | "+('Control' if r['arm']=='native250' else 'Pass' if r['source_gate_passed'] else 'Fail')+' |')
    if not sources:lines+=['','The initial reference-only source screen is running.']
    if transfer is not None:
        lines+=['','Conditional transfer: '+('admitted for the full roster.' if transfer['transfer_admitted'] else 'closed; no conditional case is admitted.')]
    lines+=['','Four-start independent-query results. Previously completed native controls may appear before a conditional case is admitted; their presence does not imply that a new R28 candidate has run at that scale.',
        '','| Support | References | Map | B15 | B250 | B2000 | FFR 0.01% | FFR 0.1% | FFR 1% | Density Spearman |',
        '| ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |']
    for r in metrics:
        if r['view']!='global' or r['method']!=evaluation.PRIMARY:continue
        values=read(r['score'])['global_recall'];rho=r['density_spearman']
        lines.append(f"| {r['support_rows']:,} | {r['reference_rows']:,} | {r['arm']} | "+' | '.join(f'{100*v:.3f}%' for v in values)+' | '+('Pending' if rho is None else f'{rho:.5f}')+' |')
    for r in gates:
        lines+=['',f"{r['arm']} at {r['support_rows']:,} support / {r['reference_rows']:,} references: "+('passes its required controls.' if r['passed'] else 'fails '+', '.join(r['failed_components'])+'.')]
    if auxiliary_effects:
        lines+=['','Additional matched comparisons retain the direct candidate contrast and density changes:',
            '','| Comparison | Measure | Difference | Pointwise 95% interval |',
            '| --- | --- | ---: | --- |']
        for r in auxiliary_effects:
            if r['measure'] not in ['B15','FFR 1%','density Spearman']:continue
            density=r['measure']=='density Spearman';factor=1 if density else 100;unit='' if density else ' pp'
            delta='Undefined' if r['difference'] is None else f"{factor*r['difference']:+.5f}{unit}"
            interval='Undefined' if r['ci95_low'] is None else f"[{factor*r['ci95_low']:+.5f}, {factor*r['ci95_high']:+.5f}]{unit}"
            lines.append(f"| {r['comparison']} | {r['measure']} | {delta} | {interval} |")
    lines+=['',
        'Candidate advancement requires the original six-global-budget and tile-B15 guards against both native controls. Every candidate and failed component remains reported. Density, loading, coverage, source-region agreement and inverse-budget tails measure separate aspects. Source coverage cannot improve when ownership is unchanged.','',
        f'{len(auxiliary)} auxiliary retrieval/density comparisons are complete. Support comparisons keep the reference population and four-start predictor fixed. Heldout1M and projection4M are not a nested scaling series. The two candidate tests use pointwise exploratory intervals, without multiplicity, adaptive-selection or seed adjustment.','',
        f"Incremental registered R28 work currently sums to {sum(r['charged_cpu_seconds'] for r in costs)/3600:.3f} charged CPU core-hours and {sum(r['gpu_stage_seconds'] for r in costs)/3600:.3f} GPU-stage hours. The shared 3D/native fits retain their original costs; these sums are not makespan or query latency.",'',
        '[Protocol and literature](next-dimensional-annealing.md) · [Source outcomes](dimensional-annealing-sources.csv) · [All metrics](dimensional-annealing-metrics.csv) · [Paired effects](dimensional-annealing-paired-effects.csv) · [Additional paired effects](dimensional-annealing-auxiliary-effects.csv) · [Incremental costs](dimensional-annealing-costs.csv)','']
    document=ROOT/'delivery/dimensional-annealing.md';document.write_text('\n'.join(lines))
    stamp=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ');out=ROOT/'reports/dimensional-annealing-deliveries'/(stamp+'.json')
    immutable(out,dict(status='complete',registration=bind(experiment.MASTER),source=bind(Path(__file__)),
        states=states,sources=sources,gates=gates,metrics=metrics,effects=effects,costs=costs,
        auxiliary_comparisons=auxiliary,auxiliary_effects=auxiliary_effects,transfer=transfer,document=bind(document),csv=artifacts,observed_utc=now()))
    write(ROOT/'reports/dimensional-annealing-delivery-latest.json',dict(report=bind(out),document=bind(document),csv=artifacts))
    print('R28 delivery:',len(sources),'source outputs;',len(gates),'query gates;',len(auxiliary),'auxiliary contrasts.',flush=True)


if __name__=='__main__':run()
