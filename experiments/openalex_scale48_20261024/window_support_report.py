"""Delivery view for already registered flow/union actual-support transfers."""
from .common import *
from . import window_support_transfer as study
from . import support_reference_transfer as matched
import csv
import io
import numpy as np


def run():
    states=[];metrics=[];effects=[];costs=[];sources=[];gates=[]
    for mode in study.MODES:
        ap=study.admission_path(mode)
        admission=read(ap) if ap.exists() else None
        for support in [2,4]:
            c=study.context(mode,support)
            state=dict(mode=mode,source_support_rows=support*1000000,reference_count=4000000,
                root_recipe='direct512METIS',admission_complete=admission is not None,
                selected_arms=admission['selected_arms'] if admission else None,
                source_probe_complete=c['probe'].exists(),evaluation_registered=c['evaluation'].exists())
            if c['probe'].exists():
                source=read(c['probe']);assert source['source_proxy_not_used_for_transfer_selection']
                assert not source['query_coordinates_read'] and not source['query_truth_read']
                for row in source['records']:
                    sources.append(dict(state,arm=row['arm'],budget=row['budget'],
                        source_proxy_gain=row['additional_relative_loading_reduction'],
                        source_proxy_gate_diagnostic_only=row['proxy_admission_passed'],report=str(c['probe'])))
            if c['evaluation'].exists():
                ev=read(c['evaluation'])
                for arm,name in ev['names'].items():
                    density=ROOT/'reports/density'/(name+'.json')
                    rho=read(density)['density']['0.001'].get('spearman') if density.exists() else None
                    for method in matched.METHODS:
                        for view,path in [('global',study.score(name,method)),('tile',study.tile(name,method))]:
                            if not path.exists():continue
                            result=read(path);assert result['status']=='complete'
                            arrays=result['arrays'];values=result['global_recall'] if view=='global' else np.load(arrays['recall']['path']).mean(0).tolist()
                            labels=np.load(arrays['budget_labels']['path'])
                            row=dict(mode=mode,source_support_rows=support*1000000,reference_count=4000000,
                                arm=arm,model=name,method=method,view=view,density_spearman=rho,score=str(path))
                            row.update({str(k):float(v) for k,v in zip(labels,values)})
                            if view=='tile':
                                row.update(mean_loaded_references=result['loaded_references']['mean'],
                                    mean_source_coverage=float(np.load(arrays['coverage']['path']).mean()))
                            metrics.append(row)
            for method in study.MEASURES:
                output=ROOT/'reports'/(study.report_prefix(c,method)+'-gate-v1.json')
                if not output.exists():continue
                result=read(output);assert result['status']=='complete' and result['support_transfer_registration']==bind(study.REG)
                for row in result['records']:
                    gate=dict(mode=mode,source_support_rows=support*1000000,reference_count=4000000,
                        method=method,arm=row['arm'],gate_passed=row['four_million_replication_gate'],
                        failed_components=[k for k,v in row['gate_components'].items() if not v],
                        parent_loading_ratio=row['mean_loading_ratio_to_parent'],
                        portfolio_loading_ratio=row['mean_loading_ratio_to_portfolio'],
                        source_coverage_change=row['coverage_difference_from_parent'],report=str(output))
                    gates.append(gate)
                    for comparator in ['parent','portfolio']:
                        pair=row['global_comparison_to_'+comparator]
                        for budget,delta,ci in zip(['B15','B250','B2000','FFR 0.01%','FFR 0.1%','FFR 1%'],pair['differences'],pair['ci95']):
                            effects.append(dict(gate,comparator=comparator,budget=budget,difference=delta,
                                ci95_low=ci[0],ci95_high=ci[1]))
            states.append(state)
    for p in sorted((ROOT/'jobs').glob('window-*/receipt.json')):
        if 'support' not in p.parent.name:continue
        row=read(p);costs.append(dict(id=p.parent.name,status=row['status'],wall_seconds=row['wall_seconds'],
            charged_cpu_seconds=row['charged_cpu_seconds'],gpu_stage_seconds=row['gpu_stage_seconds'],receipt=str(p)))
    artifacts={}
    for key,rows in [('sources',sources),('metrics',metrics),('paired-effects',effects),('costs',costs)]:
        b=io.StringIO()
        if rows:
            writer=csv.DictWriter(b,fieldnames=list(dict.fromkeys(k for row in rows for k in row)));writer.writeheader();writer.writerows(rows)
        p=ROOT/'delivery'/('window-actual-support-'+key+'.csv');p.write_text(b.getvalue());artifacts[key]=bind(p)
    lines=['# Flow and union windows at actual 2M and 4M support','',
        'The earlier 4M-reference gates admitted the 0.1% loss-budget arm for both flow and the four-family union. These transfers keep that decision fixed, then build each window family on its own actual-2M/4M-support parent. Each uses the same 4M projection-reference population and a direct512 root hierarchy. No new source-proxy outcome removes a transferred arm.','',
        'Geometry and two-sweep query placement are scored separately against each map\'s own occupancy parent and METIS/PageRank portfolio. A passing gate checks loading, coverage, B15 and B2000; all FFR, density and tail diagnostics remain separate. The original fixed-support nested256-to512 controls have different roots and cannot serve as a clean support-size comparison.','',
        f'{len(gates)}/8 policy/support/query-rule readouts are complete.'+(' Missing outcomes remain pending.' if len(gates)<8 else ' Every registered transfer is retained.'),'',
        '| Policy | Support | Query rule | Loading / parent | Loading / portfolio | Coverage change | Original gate |',
        '| --- | ---: | --- | ---: | ---: | ---: | --- |']
    for row in gates:
        lines.append(f"| {row['mode']} | {row['source_support_rows']:,} | {row['method']} | {row['parent_loading_ratio']:.6f} | {row['portfolio_loading_ratio']:.6f} | {100*row['source_coverage_change']:+.4f} pp | {'Pass' if row['gate_passed'] else 'Fail: '+', '.join(row['failed_components'])} |")
    lines+=['','Paired changes from each occupancy parent, in percentage points:',
        '','| Policy | Support | Query rule | Budget | Change | Paired 95% interval |',
        '| --- | ---: | --- | --- | ---: | --- |']
    for row in effects:
        if row['comparator']!='parent':continue
        lines.append(f"| {row['mode']} | {row['source_support_rows']:,} | {row['method']} | {row['budget']} | {100*row['difference']:+.4f} | [{100*row['ci95_low']:+.4f}, {100*row['ci95_high']:+.4f}] |")
    lines+=['',
        'Intervals use the existing identity-family bootstrap. They are pointwise public-development uncertainty, not adjustment for adaptive selection or optimizer seeds. The paired-effects CSV retains both parent and portfolio comparisons at all six budgets. The metrics CSV retains every completed query rule and global/tile view, plus available reference density.','',
        'Window proposal work is shared between the two transferred families. The cost CSV lists each matching window scheduler receipt once, including failures. It covers proposal/materialization/readout stages, not the entire inherited parent fit and downstream generic query/metric pipeline; summed stage times are not makespan or interactive latency.','',
        '[Protocol](window-actual-support-transfer.md) · [Four-start search combinations](four-start-windows.md) · [All metrics](window-actual-support-metrics.csv) · [Paired effects](window-actual-support-paired-effects.csv) · [Source proxies](window-actual-support-sources.csv) · [Window-stage costs](window-actual-support-costs.csv) · [Metric definitions](metric-card.md)','']
    document=ROOT/'delivery/window-actual-support-results.md';document.write_text('\n'.join(lines))
    stamp=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ');out=ROOT/'reports/window-actual-support-deliveries'/(stamp+'.json')
    immutable(out,dict(status='complete',source=bind(Path(__file__)),registration=bind(study.REG),
        states=states,gates=gates,sources=sources,metrics=metrics,effects=effects,costs=costs,
        document=bind(document),csv=artifacts,observed_utc=now()))
    write(ROOT/'reports/window-actual-support-delivery-latest.json',dict(report=bind(out),document=bind(document),csv=artifacts))
    print('Actual-support window delivery:',len(gates),'of 8 readouts;',len(metrics),'metric views.',flush=True)


if __name__=='__main__':run()
