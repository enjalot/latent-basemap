"""R35 composed corrections, every frozen control and residual mass error."""
from .common import *
from . import composed_density_transport_probe as experiment
import csv
import io
import numpy as np


def run():
    bindings=[bind(experiment.INTENT),bind(experiment.qualification.QUAL),bind(experiment.QUAL)]
    sources=[];metrics=[];owners=[];gates=[];costs=[]
    for scope,path in [('sixteen-owners',experiment.OUT),('all-owners',ROOT/'reports/round35-composed-density-transport-full-source-v1.json')]:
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
                maximum_owner_residual_relative_mass_error=v['maximum_owner_residual_relative_mass_error'],
                failed_guards=';'.join(k for k,x in v['source_gate_components'].items() if not x)))
        for v in s['owners']:
            for j,a in enumerate(experiment.ARMS):owners.append(dict(scope=scope,owner=v['owner'],population=v['population'],arm=a,
                source_B15=v['source_recalls'][a],transport_CPU_seconds=v['CPU_means'][j],transport_wall_seconds=v['wall_means'][j],
                minimum_continuous_Jacobian_bound=v['jacobian_lower_bounds'].get(a),
                residual_relative_mass_error=v['residual_relative_mass_errors'].get(a),receipt=v['receipt']['path']))
    for p in sorted((ROOT/'jobs').glob('r35-*/receipt.json')):
        v=read(p);bindings.append(bind(p));costs.append(dict(id=p.parent.name,status=v['status'],wall_seconds=v['wall_seconds'],
            charged_cpu_seconds=v['charged_cpu_seconds'],gpu_stage_seconds=v['gpu_stage_seconds'],receipt=str(p)))
    tables={}
    for name,rows in [('source-metrics',metrics),('source-gates',gates),('owners',owners),('costs',costs)]:
        buf=io.StringIO();w=csv.DictWriter(buf,fieldnames=list(dict.fromkeys(k for r in rows for k in r)) or ['status']);w.writeheader();w.writerows(rows)
        p=ROOT/'delivery'/('composed-density-'+name+'.csv');p.write_text(buf.getvalue());tables[name]=bind(p)
    figures=[]
    if sources:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'svg.fonttype':'none'})
        fig,axes=plt.subplots(len(sources),2,figsize=(14,5*len(sources)+1),squeeze=False)
        colors=['#333333','#aaaaaa','#26756d','#2e608e','#8abcb4','#8faed0','#bf4e30','#954d9a','#e9af9d','#caa1cd']
        short=['Linear radius','Linear uniform','CDF xy radius','CDF yx radius','CDF xy uniform','CDF yx uniform',
            'Composed xy-yx radius','Composed yx-xy radius','Composed xy-yx uniform','Composed yx-xy uniform']
        for i,s in enumerate(sources):
            result=s['result'];axis=axes[i,0]
            for a,c in zip(experiment.ARMS,colors):axis.scatter(result['source_recall'][a]*100,result['owner_graph_radius_spearman'][a],color=c,s=55,label=a)
            axis.scatter(result['source_recall']['native']*100,result['owner_graph_radius_spearman']['native'],marker='x',color='black',s=55)
            axis.set_xlabel('Source15 recall (%)');axis.set_ylabel('Owner-graph radius correlation');axis.grid(alpha=.15)
            axis.set_title(f"{s['scope']} · {result['reference_rows']:,} references")
            ratios=[result['transport_CPU_mean_repetition_totals'][a]/result['transport_CPU_mean_repetition_totals']['linear_radius'] for a in experiment.ARMS]
            axes[i,1].barh(np.arange(len(experiment.ARMS)),ratios,color=colors);axes[i,1].set_yticks(np.arange(len(experiment.ARMS)),short);axes[i,1].invert_yaxis()
            axes[i,1].axvline(.5,linestyle=':',color='.5');axes[i,1].set_xlabel('Transport CPU / linear-radius CPU');axes[i,1].grid(axis='x',alpha=.15)
        from matplotlib.lines import Line2D
        fig.legend(handles=[Line2D([],[],marker='o',color=c,linestyle='',label=l) for c,l in zip(colors,short)]+[
            Line2D([],[],marker='x',color='black',linestyle='',label='Native')],loc='upper center',bbox_to_anchor=(.5,.96),ncol=3,frameon=False)
        fig.suptitle('Composed density correction: source quality and measured work',fontsize=14,y=.995)
        fig.text(.06,.018,'Source-only proxies; not independent-query or exact global-density results. Transport timers exclude field construction, fitting and evaluation.\nAll ten arms remain visible; the composed map includes residual-field preparation and is not an RK4 integration step.',fontsize=9,color='.3')
        fig.subplots_adjust(top=.70 if len(sources)==1 else .82,bottom=.2 if len(sources)==1 else .12,left=.08,right=.98,wspace=.52,hspace=.6)
        for ext in ['png','svg']:
            p=ROOT/'delivery'/('composed-density-source.'+ext);fig.savefig(p,dpi=170,bbox_inches='tight');figures.append(bind(p))
        plt.close(fig)
    lines=['# Composed density correction inside fixed tiles','',f'Observed {now()}. The initial screen uses the same sixteen owners and31,403 reference points as R29/R32/R34.','',
        'The related idea is [composition of invertible maps with change-of-variables density accounting](https://proceedings.mlr.press/v37/rezende15.html), described by Rezende and Mohamed(2015). We use half of an existing triangular CDF displacement, push the original positive correction density through that partial map using its exact inverse and Jacobian determinant, then apply a full residual CDF in the opposite axis order. The primary order is xy then yx; the other order and both uniform targets remain controls. This geometric adaptation makes no neural-fitting, variational-bound, minimum-displacement or Strang-order claim.','',
        'The original48x48 field, strength.25, smoothing1.5cells,5% background and clipped radius targets remain unchanged. The residual is sampled at the same cell centers and reconstructed as a positive bilinear field. Its integrated mass is approximate: the per-owner discrepancy before any normalization is retained and guarded at0.5%. The two continuous maps have positive determinants and preserve tile walls. Final half-open world insetting preserves ownership.','',
        'Before actual composed outcomes, qualification checks partial-map endpoints, inverse roundtrips, analytic and independent finite-difference chain Jacobians, positive bounds, residual-density formula consistency, axis transposes, independent requests and a manufactured smooth-field refinement. All96existing source-owner/control coordinates replay bit-for-bit. Synthetic ten-arm workers and full independent source-summary checks also pass.','',
        'Each composed radius candidate must retain source B15 and radius correlation within.001 of linear-radius, beat its same-order uniform control by.005 radius correlation, use at mosthalf the total and median-owner linear transport CPU, and keep every residual relative mass discrepancy at most.005. Any initial pass admits allten source arms on512 owners. Exact global density and independent-query guards still precede any4M extension. The failed single-CDF maps remain controls; they are not separately admitted for transfer.','']
    if not sources:lines+=['The initial source screen is queued. No real composed coordinate, source-quality, exact-density or query result is available yet.','']
    for s in sources:
        result=s['result'];lines+=[f"## {s['scope']} source readout",'',
            '| Arm | Source B15 | Owner-graph radius correlation | Transport CPU seconds |','|---|---:|---:|---:|']
        for v in [r for r in metrics if r['scope']==s['scope']]:
            cost='Inherited' if v['transport_CPU_seconds'] is None else f"{v['transport_CPU_seconds']:.6f}"
            lines.append(f"| {v['arm']} | {100*v['source_B15']:.4f}% | {v['owner_graph_radius_spearman']:.6f} | {cost} |")
        lines+=['','| Candidate | Source gate | Total CPU ratio | Median-owner CPU ratio | Max residual mass error | Failed guards |','|---|---|---:|---:|---:|---|']
        for v in [r for r in gates if r['scope']==s['scope']]:lines.append(f"| {v['arm']} | {v['source_gate_passed']} | {v['total_transport_CPU_ratio']:.4f} | {v['median_owner_transport_CPU_ratio']:.4f} | {v['maximum_owner_residual_relative_mass_error']:.6f} | {v['failed_guards'] or 'None'} |")
        lines+=['','Source admission to the next stage: '+str(result['full_owner_replication_admitted'])+'.','']
    if figures:lines+=['![Source quality and transport CPU](composed-density-source.png)','']
    lines+=['[Source metrics](composed-density-source-metrics.csv) · [Every gate](composed-density-source-gates.csv) · [Owner costs and Jacobian bounds](composed-density-owners.csv) · [All charged jobs](composed-density-costs.csv)','',
        'Three cyclic-order timing repetitions are averaged for each owner, including deterministic replays. Timers isolate transport only; source fields, inherited fitting, source-radius lookup, readout and independent insertion are separate costs. Iteration counts across the CDF and RK4 methods are different work units.','',
        'Source graph radii and source-neighbor recall are fitting proxies. They do not establish exact global density, independent-query retrieval, FFR, visual quality or end-to-end latency. The [metric card](metric-card.md) and [density uncertainty audit](density-owner-bootstrap.md) retain those distinctions. Protected/test numerical outcomes remain closed.','']
    doc=ROOT/'delivery/composed-density-transport.md';doc.write_text('\n'.join(lines))
    write(ROOT/'reports/composed-density-delivery-latest.json',dict(status='complete',source=bind(Path(__file__)),inputs=bindings,
        source_scopes=[s['scope'] for s in sources],tables=tables,figures=figures,document=bind(doc),observed_utc=now()))
    print('R35 delivery',len(sources),'source scopes;',len(costs),'charged jobs.',flush=True)


if __name__=='__main__':run()
