"""All R34 coordinate-order controls and separately charged transport work."""
from .common import *
from . import triangular_density_transport_probe as experiment
import csv
import io
import numpy as np


def run():
    bindings=[bind(experiment.INTENT),bind(experiment.qualification.QUAL),bind(experiment.QUAL)]
    sources=[];metrics=[];owners=[];gates=[];costs=[]
    for scope,path in [('sixteen-owners',experiment.OUT),('all-owners',ROOT/'reports/round34-triangular-density-transport-full-source-v1.json')]:
        if not path.exists():continue
        s=read(path);bindings.append(bind(path));sources.append(dict(scope=scope,path=str(path),result=s))
        for a in ['native',*experiment.ARMS]:
            metrics.append(dict(scope=scope,reference_rows=s['reference_rows'],arm=a,source_B15=s['source_recall'][a],
                owner_graph_radius_spearman=s['owner_graph_radius_spearman'][a],
                transport_CPU_seconds=None if a=='native' else s['transport_CPU_mean_repetition_totals'][a],report=str(path)))
        for v in s['candidates']:
            gates.append(dict(scope=scope,arm=v['arm'],source_gate_passed=v['source_gate_passed'],
                source_B15_difference_from_linear=v['source_B15_difference_from_linear'],
                radius_proxy_difference_from_linear=v['radius_proxy_difference_from_linear'],
                radius_proxy_advantage_over_uniform=v['radius_proxy_advantage_over_uniform'],
                total_transport_CPU_ratio=v['total_transport_CPU_ratio'],median_owner_transport_CPU_ratio=v['median_owner_transport_CPU_ratio'],
                failed_guards=';'.join(k for k,x in v['source_gate_components'].items() if not x)))
        for v in s['owners']:
            for j,a in enumerate(experiment.ARMS):owners.append(dict(scope=scope,owner=v['owner'],population=v['population'],arm=a,
                source_B15=v['source_recalls'][a],transport_CPU_seconds=v['CPU_means'][j],transport_wall_seconds=v['wall_means'][j],
                minimum_continuous_Jacobian_bound=v['jacobian_lower_bounds'].get(a),receipt=v['receipt']['path']))
    for p in sorted((ROOT/'jobs').glob('r34-*/receipt.json')):
        v=read(p);bindings.append(bind(p));costs.append(dict(id=p.parent.name,status=v['status'],wall_seconds=v['wall_seconds'],
            charged_cpu_seconds=v['charged_cpu_seconds'],gpu_stage_seconds=v['gpu_stage_seconds'],receipt=str(p)))
    tables={}
    for name,rows in [('source-metrics',metrics),('source-gates',gates),('owners',owners),('costs',costs)]:
        buf=io.StringIO();w=csv.DictWriter(buf,fieldnames=list(dict.fromkeys(k for r in rows for k in r)) or ['status']);w.writeheader();w.writerows(rows)
        p=ROOT/'delivery'/('triangular-density-'+name+'.csv');p.write_text(buf.getvalue());tables[name]=bind(p)
    figures=[]
    if sources:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'svg.fonttype':'none'})
        fig,axes=plt.subplots(len(sources),2,figsize=(12,4*len(sources)+1),squeeze=False)
        colors=['#555555','#aaaaaa','#26756d','#2e608e','#8abcb4','#8faed0']
        short=['Linear radius','Linear uniform','CDF xy radius','CDF yx radius','CDF xy uniform','CDF yx uniform']
        for i,s in enumerate(sources):
            result=s['result'];axis=axes[i,0]
            for a,c in zip(experiment.ARMS,colors):axis.scatter(result['source_recall'][a]*100,result['owner_graph_radius_spearman'][a],color=c,s=55,label=a)
            axis.scatter(result['source_recall']['native']*100,result['owner_graph_radius_spearman']['native'],marker='x',color='black',s=55)
            axis.set_xlabel('Source15 recall (%)');axis.set_ylabel('Owner-graph radius correlation');axis.grid(alpha=.15)
            axis.set_title(f"{s['scope']} · {result['reference_rows']:,} references")
            ratios=[result['transport_CPU_mean_repetition_totals'][a]/result['transport_CPU_mean_repetition_totals']['linear_radius'] for a in experiment.ARMS]
            axes[i,1].barh(np.arange(6),ratios,color=colors);axes[i,1].set_yticks(np.arange(6),short);axes[i,1].invert_yaxis()
            axes[i,1].axvline(.5,linestyle=':',color='.5');axes[i,1].set_xlabel('Transport CPU / linear-radius CPU');axes[i,1].grid(axis='x',alpha=.15)
        from matplotlib.lines import Line2D
        fig.legend(handles=[Line2D([],[],marker='o',color=c,linestyle='',label=l) for c,l in zip(colors,short)]+[
            Line2D([],[],marker='x',color='black',linestyle='',label='Native')],loc='upper center',bbox_to_anchor=(.5,.94),ncol=4,frameon=False)
        fig.suptitle('Triangular CDF transport: source quality and measured work',fontsize=14,y=.995)
        fig.text(.06,.018,'Source-only proxies; not independent-query or exact global-density results. Transport timers exclude field construction, fitting and evaluation.\nBoth coordinate orders and both uniform-target controls remain visible; one transform is not an RK4 integration step.',fontsize=9,color='.3')
        fig.subplots_adjust(top=.78 if len(sources)==1 else .86,bottom=.2 if len(sources)==1 else .12,left=.08,right=.98,wspace=.52,hspace=.6)
        for ext in ['png','svg']:
            p=ROOT/'delivery'/('triangular-density-source.'+ext);fig.savefig(p,dpi=170,bbox_inches='tight');figures.append(bind(p))
        plt.close(fig)
    lines=['# Triangular density transport inside fixed tiles','',f'Observed {now()}. The initial screen uses the same sixteen owners and31,403 reference points as R29/R32.','',
        'The related idea is the continuous [Rosenblatt transformation described by Brockwell](https://www.stat.cmu.edu/tr/tr834/tr834.pdf): map the first coordinate through its marginal CDF, then the second through its conditional CDF. We apply this to the existing positive tile correction field, separately in xy and yx order. The two maps are never averaged. This is a geometric adaptation of a statistical residual transform; it does not use randomized discrete residuals or claim a minimum-displacement map.','',
        'The48x48 field, strength.25, smoothing1.5cells,5% background and clipped radius targets are identical to R32. Constant edge extension yields a positive bilinear field with the original total mass. Piecewise quadratic integrals evaluate both CDFs directly. The continuous Jacobian determinant equals interpolated field divided by total mass away from derivative knots, and is positive. The existing final half-open world-coordinate inset preserves original owners.','',
        'Before real outcomes, qualification verifies analytic separable/nonseparable maps, exact field mass, finite-difference and analytic Jacobians, inverse round trips, axis transpose consistency, closed boundaries, and independent/reversed requests. Both existing linear maps replay bit-for-bit on allsixteen owners. Synthetic six-arm workers and the full source-summary path also pass.','',
        'A source candidate must retain source B15 and radius correlation within.001 of linear-radius, beat its same-order uniform control by.005 radius correlation, and use at mosthalf the total and median-owner linear transport CPU. Any initial pass admits allsix arms on512 owners. A full source pass requires exact whole-reference density and independent-query guards before4M extension. All orders and controls remain in any admitted roster.','']
    if not sources:lines+=['The initial source screen is queued. No real triangular coordinate, source-quality, exact-density or query result is available yet.','']
    for s in sources:
        result=s['result'];lines+=[f"## {s['scope']} source readout",'',
            '| Arm | Source B15 | Owner-graph radius correlation | Transport CPU seconds |','|---|---:|---:|---:|']
        for v in [r for r in metrics if r['scope']==s['scope']]:
            cost='Inherited' if v['transport_CPU_seconds'] is None else f"{v['transport_CPU_seconds']:.6f}"
            lines.append(f"| {v['arm']} | {100*v['source_B15']:.4f}% | {v['owner_graph_radius_spearman']:.6f} | {cost} |")
        lines+=['','| Candidate | Source gate | Total CPU ratio | Median-owner CPU ratio | Failed guards |','|---|---|---:|---:|---|']
        for v in [r for r in gates if r['scope']==s['scope']]:lines.append(f"| {v['arm']} | {v['source_gate_passed']} | {v['total_transport_CPU_ratio']:.4f} | {v['median_owner_transport_CPU_ratio']:.4f} | {v['failed_guards'] or 'None'} |")
        lines+=['','Source admission to the next stage: '+str(result['full_owner_replication_admitted'])+'.','']
    if figures:lines+=['![Source quality and transport CPU](triangular-density-source.png)','']
    lines+=['[Source metrics](triangular-density-source-metrics.csv) · [Every gate](triangular-density-source-gates.csv) · [Owner costs and Jacobian bounds](triangular-density-owners.csv) · [All charged jobs](triangular-density-costs.csv)','',
        'Three cyclic-order timing repetitions are averaged for each owner, including deterministic replays. Timers isolate transport only; source fields, inherited fitting, source-radius lookup, readout and independent insertion are separate costs. Iteration counts across the CDF and RK4 methods are different work units.','',
        'Source graph radii and source-neighbor recall are fitting proxies. They do not establish exact global density, independent-query retrieval, FFR, visual quality or end-to-end latency. The [metric card](metric-card.md) and [density uncertainty audit](density-owner-bootstrap.md) retain those distinctions. Protected/test numerical outcomes remain closed.','']
    doc=ROOT/'delivery/triangular-density-transport.md';doc.write_text('\n'.join(lines))
    write(ROOT/'reports/triangular-density-delivery-latest.json',dict(status='complete',source=bind(Path(__file__)),inputs=bindings,
        source_scopes=[s['scope'] for s in sources],tables=tables,figures=figures,document=bind(doc),observed_utc=now()))
    print('R34 delivery',len(sources),'source scopes;',len(costs),'charged jobs.',flush=True)


if __name__=='__main__':run()
