"""Paired source-quality and measured-work readout for the linear-flow screen."""
from .common import *
from . import linear_density_flow_probe as experiment
import csv
import io
import numpy as np


def run():
    experiment.validate();r=read(experiment.MASTER);bindings=[bind(experiment.MASTER),bind(experiment.INTENT)]
    result=read(experiment.OUT) if experiment.OUT.exists() else None
    if result:assert result['registration']==bind(experiment.MASTER);bindings.append(bind(experiment.OUT))
    owners=[];costs=[];artifacts=[]
    if result:
        for o in result['owners']:
            receipt=read(o['receipt']['path'])
            for j,arm in enumerate(experiment.ARMS):
                owners.append(dict(owner=o['owner'],population=o['population'],arm=arm,source_recall=o['source_recalls'][arm],
                    mean_flow_cpu_seconds=o['CPU_means'][j],mean_flow_wall_seconds=o['wall_means'][j],steps=o['steps'][arm],
                    flow_cpu_repetitions=json.dumps(receipt['flow_cpu_seconds'][j]),
                    flow_wall_repetitions=json.dumps(receipt['flow_wall_seconds'][j]),receipt=o['receipt']['path']))
    cost_paths=set((ROOT/'jobs').glob('r32-*/receipt.json'))
    for arm in ['linear_radius','linear_uniform']:
        cost_paths.update((ROOT/'jobs').glob('matched-support2m-reference1m-direct512-'+arm+'-*/receipt.json'))
    for p in sorted(cost_paths):
        q=read(p);bindings.append(bind(p));costs.append(dict(id=p.parent.name,status=q['status'],wall_seconds=q['wall_seconds'],
            charged_cpu_seconds=q['charged_cpu_seconds'],gpu_stage_seconds=q['gpu_stage_seconds'],receipt=str(p)))
    for name,values in [('owners',owners),('costs',costs)]:
        buf=io.StringIO();w=csv.DictWriter(buf,fieldnames=list(dict.fromkeys(k for v in values for k in v)) or ['status'])
        w.writeheader();w.writerows(values);p=ROOT/'delivery'/('linear-density-flow-'+name+'.csv');p.write_text(buf.getvalue());artifacts.append(bind(p))
    lines=['# A cheaper density flow inside fixed tiles','',f'Observed {now()}. This source-only screen reuses the original sixteen population-ranked R29 owners: '+f"{sum(o['population'] for o in r['owners']):,} reference rows from the actual2M-support, heldout1M-reference map.",'',
        'The unusual connection is [Gastner, Seguy and More (2018)](https://arxiv.org/abs/1802.07625). Their cartogram method makes density approach its mean linearly in time. Here a finite-volume Neumann Poisson solve supplies a fixed flux; dividing that flux by the evolving density gives particle velocity. We reuse the existing radius-ratio target and staggered interpolation inside each owner. This adaptation does not inherit the paper\'s geographic speed or accuracy results, and finite-grid checks do not prove global invertibility.','',
        'Both source-radius and uniform targets use the exact existing 48×48 fields, strength .25 and Gaussian sigma 1.5. Heat and linear flow each run three times per owner in a fixed cyclic order. The heat coordinates must replay the saved original arrays exactly. Source15 recall and owner-graph radius correlation are measured separately from flow CPU/wall work; queries and exact global-density truth do not select the new fields.','',
        'Advance only if linear source-radius flow loses at most.001 source15 recall and.001 radius-proxy correlation versus heat, beats its own uniform target by at least.005 radius correlation, and both total and median-owner CPU ratios are at most.75. Every point must keep its owner. A source pass only permits a separately qualified full512-owner replication; exact density and all-budget query guards are still required before4M transfer.','',
        'Source screen: '+('pending.' if result is None else 'passes every frozen component.' if result['full_owner_replication_admitted'] else 'fails; full-owner transfer is closed.'),'']
    if result:
        lines+=['| Condition | Source15 recall | Owner-graph radius Spearman | Mean-repeat flow CPU total |','|---|---:|---:|---:|']
        for arm in ['native',*experiment.ARMS]:
            cpu=result['flow_CPU_mean_repetition_totals'].get(arm)
            lines.append(f"| {arm} | {100*result['source_recall'][arm]:.5f}% | {result['owner_graph_radius_spearman'][arm]:.6f} | "+('Inherited' if cpu is None else f'{cpu:.4f}s')+' |')
        lines+=['',f"For the source-radius target, the total flow CPU ratio is {result['source_target_total_flow_CPU_ratio']:.5f}; median per-owner ratio is {result['source_target_median_owner_flow_CPU_ratio']:.5f}.",'',
            '| Frozen component | Result |','|---|---|']
        for key,value in result['source_gate_components'].items():lines.append('| '+key.replace('_',' ')+' | '+('Pass' if value else 'Fail')+' |')
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'svg.fonttype':'none'})
        fig,axes=plt.subplots(1,2,figsize=(11.6,5.8))
        colors=dict(zip(['native',*experiment.ARMS],['#666666','#397cb0','#d99136','#287b59','#a95668']))
        for arm,color in colors.items():axes[0].scatter(100*result['source_recall'][arm],result['owner_graph_radius_spearman'][arm],c=color,label=arm,s=55)
        axes[0].set_xlabel('Reference source15 recall (%)');axes[0].set_ylabel('Owner-graph radius Spearman')
        x=np.asarray([o['CPU_means'][0] for o in result['owners']]);y=np.asarray([o['CPU_means'][2] for o in result['owners']])
        axes[1].scatter(x,y,c='#287b59',s=35);bounds=np.array([min(x.min(),y.min())*.8,max(x.max(),y.max())*1.2])
        axes[1].plot(bounds,bounds,color='.6',label='Equal CPU');axes[1].plot(bounds,.75*bounds,'--',color='#ad7836',label='0.75 ratio')
        axes[1].set_xscale('log');axes[1].set_yscale('log');axes[1].set_xlabel('Heat flow CPU seconds / owner');axes[1].set_ylabel('Linear flow CPU seconds / owner');axes[1].legend(frameon=False)
        for ax in axes:ax.grid(alpha=.15)
        fig.legend(*axes[0].get_legend_handles_labels(),loc='upper center',bbox_to_anchor=(.5,.92),ncol=5,frameon=False)
        fig.suptitle('Sixteen fixed tiles: source quality and transport work',fontsize=14,y=.99)
        fig.text(.08,.035,'Source proxies on 31,403 reference rows; no independent-query result or exact whole-map density estimate.\n'
            'Three runs per arm and owner, cyclic order, shared host. Transport timers exclude source preparation and evaluation.\n'
            'The cost gate uses both total and median-owner ratios. Pointwise timing observations are not end-to-end latency.',fontsize=9,color='.3')
        fig.subplots_adjust(left=.08,right=.98,top=.79,bottom=.28,wspace=.32)
        for ext in ['png','svg']:
            p=ROOT/'delivery'/('linear-density-flow-probe.'+ext);fig.savefig(p,dpi=160,bbox_inches='tight');artifacts.append(bind(p))
        plt.close(fig);lines+=['','![Source quality and paired transport work](linear-density-flow-probe.png)','']
    from . import linear_density_flow_full as full
    from . import linear_density_flow_evaluation as evaluation
    if full.OUT.exists():
        f=read(full.OUT);assert f['registration']==bind(full.MASTER);bindings.extend([bind(full.OUT),bind(full.MASTER)])
        lines+=['','Full 512-owner source replication on all 1M references: '+('all source/cost guards pass.' if f['full_owner_replication_admitted'] else 'the unchanged guards fail.'),'',
            '| Condition | Source15 recall | Owner-graph radius Spearman | Mean-repeat flow CPU total |','|---|---:|---:|---:|']
        for arm in ['native',*experiment.ARMS]:
            cpu=f['flow_CPU_mean_repetition_totals'].get(arm)
            lines.append(f"| {arm} | {100*f['source_recall'][arm]:.5f}% | {f['owner_graph_radius_spearman'][arm]:.6f} | "+('Inherited' if cpu is None else f'{cpu:.4f}s')+' |')
        lines+=['',f"Full-map source-target total transport CPU ratio: {f['source_target_total_flow_CPU_ratio']:.5f}; median-owner ratio: {f['source_target_median_owner_flow_CPU_ratio']:.5f}. These savings apply to transport, excluding inherited cold fitting, source-radius construction and evaluation.",'']
    if evaluation.REG.exists():
        bindings.append(bind(evaluation.REG));labels=['B15','B250','B2000','FFR 0.01%','FFR 0.1%','FFR 1%']
        lines+=['Exact whole-reference density and independent four-start query evaluation is registered for both new targets. Each is compared with the native map and its matching heat target. Only the source-radius arm can authorize scale transfer.','',
            '| Map | B15 | B250 | B2000 | FFR 0.01% | FFR 0.1% | FFR 1% | Exact density Spearman |','|---|---:|---:|---:|---:|---:|---:|---:|']
        for arm in ['native','heat_radius','heat_uniform',*full.ARMS]:
            c=evaluation.case(arm);sp=evaluation.original.inherited.score_path(c,evaluation.PRIMARY)
            dp=evaluation.original.inherited.density_path(c)
            values=['Pending']*6;rho='Pending'
            if sp.exists():
                s=read(sp);bindings.append(bind(sp));values=[f'{100*x:.4f}%' for x in s['global_recall']]
            if dp.exists():
                d=read(dp);bindings.append(bind(dp));value=d['density']['0.001'].get('spearman');rho='Undefined' if value is None else f'{value:.6f}'
            lines.append('| '+arm+' | '+' | '.join(values)+' | '+rho+' |')
        lines+=['','The frozen full-map guards require native density gain at least .01 with positive paired lower bound; density loss versus matching heat at most .001 with lower bound at least −.002; B15 mean loss versus heat at most .001; every query-budget lower bound and tile-B15 lower bound at least −.002; unchanged loading/coverage; and total transport CPU ratio at most .75.','']
        density_pairs=[]
        for arm in full.ARMS:
            for control in ['native','heat']:
                p=evaluation.BASE/(arm+'-vs-'+control+'-density-comparison.json')
                if not p.exists():continue
                d=read(p);assert d['registration']==bind(evaluation.REG);bindings.append(bind(p));a=d['paired']
                density_pairs.append(dict(arm=arm,control=control,control_spearman=a['estimates'][0],
                    candidate_spearman=a['estimates'][1],difference=a['estimates'][2],
                    ci95_low=a['interval95'][2][0],ci95_high=a['interval95'][2][1],comparison=str(p)))
        if density_pairs:
            lines+=['| Exact density comparison | Spearman difference | Paired 95% interval |','|---|---:|---|']
            for d in density_pairs:
                lines.append(f"| {d['arm']} versus {d['control']} | {d['difference']:+.6f} | [{d['ci95_low']:+.6f}, {d['ci95_high']:+.6f}] |")
            lines+=['','These are pointwise paired anchor-bootstrap intervals. The uniform target remains a control and cannot authorize transfer. Query guards remain separate from density and transport cost.','']
            buf=io.StringIO();w=csv.DictWriter(buf,fieldnames=list(density_pairs[0]));w.writeheader();w.writerows(density_pairs)
            p=ROOT/'delivery/linear-density-flow-density.csv';p.write_text(buf.getvalue());artifacts.append(bind(p))
            lines+=['[Exact density differences](linear-density-flow-density.csv)','']
        for arm in full.ARMS:
            p=evaluation.BASE/(arm+'-gate.json')
            if p.exists():
                g=read(p);bindings.append(bind(p));failures=[k for k,v in g['gate_components'].items() if not v]
                lines.append(arm+': '+('passes all exact density/query/cost guards.' if g['gate_passed'] else 'fails: '+', '.join(failures)+'.'))
            else:lines.append(arm+': exact density/query gate pending.')
        decision=evaluation.BASE/'transfer-admitted.json'
        if decision.exists():
            d=read(decision);bindings.append(bind(decision));lines+=['','Matched scale transfer '+('admitted, subject to its separately qualified dispatch.' if d['transfer_admitted'] else 'closed by the frozen primary gate.')]
    metadata=ROOT/'registrations/linear-density-flow-query-metadata-admission-v2.json'
    if metadata.exists():
        bindings.append(bind(metadata));lines+=['','Two initial micro-query placements failed before output because the source registration omitted its query-method list. A qualified adapter recovers that list from each existing frozen fit, preserving all numerical routines and original registration bytes. Both replacement placements completed; their failed attempts remain in the cost ledger.','']
    geometry_metadata=ROOT/'registrations/linear-density-flow-geometry-metadata-admission-v3.json'
    if geometry_metadata.exists():
        bindings.append(bind(geometry_metadata));lines+=['The same recovered method list is supplied to both unstarted geometry placements through a separately qualified context adapter. Their numerical functions also remain unchanged.','']
    transfer_qualification=ROOT/'reports/linear-density-flow-scaling-evaluation-qualification-v1.json'
    if transfer_qualification.exists():
        bindings.append(bind(transfer_qualification));q=read(transfer_qualification)
        lines+=['The conditional matched-scale implementation is qualified on every reference row in the three remaining cells, with bitwise assembly replay on the original two maps and '+str(q['write_free_total_jobs'])+' virtual source/evaluation jobs. The replay includes all six base-query admissions and persisted JSON metadata. A false initial query gate is rejected before any scale job is written. Qualification alone does not admit a scale run.','']
    lines+=['','The numerical qualification checks discrete continuity and exactly zero normal wall flux, constant-field identity, an analytic separable-density map across16/32/64 grids, tighter RK4 integration, and independent/reversed requests. Manufactured maximum coordinate errors fall from.000309 to.0000725 to.0000175. No reference or query outcome was opened for those checks.','',
        f"Completed incremental jobs use {sum(v['charged_cpu_seconds'] for v in costs)/3600:.5f} charged CPU core-hours. Field preparation, transport, source readout and scheduler work are separate quantities; the original map and source graph remain prerequisites.",'',
        '[Per-owner quality and timing](linear-density-flow-owners.csv) · [Incremental costs](linear-density-flow-costs.csv) · [Original density transport](round29-density-transport.md) · [Matched heat scaling](density-transport-scaling.md) · [Complete linear-flow scale comparison](linear-density-flow-scaling.md)','']
    p=ROOT/'delivery/linear-density-flow.md';p.write_text('\n'.join(lines));stamp=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    report=ROOT/'reports/linear-density-flow-deliveries'/(stamp+'.json')
    immutable(report,dict(status='complete',source=bind(Path(__file__)),inputs=bindings,source_screen_complete=result is not None,
        full_owner_replication_admitted=None if result is None else result['full_owner_replication_admitted'],
        document=bind(p),artifacts=artifacts,observed_utc=now()))
    write(ROOT/'reports/linear-density-flow-delivery-latest.json',dict(report=bind(report),document=bind(p),artifacts=artifacts))
    print('Linear-flow delivery:', 'pending source screen' if result is None else result['full_owner_replication_admitted'],flush=True)


if __name__=='__main__':run()
