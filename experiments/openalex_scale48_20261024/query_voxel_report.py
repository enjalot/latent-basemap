"""R26 query gains, missing cells and incremental query work."""
from .common import *
from . import query_voxel_search as experiment
from . import reference_voxel_evaluation as voxel
import csv
import io


def plot_matched(gates):
    selected=[g for g in gates if g['initial'] and g['arm']!='baseline']
    if not selected:return {}
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np
    fig,axes=plt.subplots(1,len(selected),figsize=(11,4.8),sharex=True,sharey=True,squeeze=False)
    labels=['B15','B250','B2000','FFR 0.01%','FFR 0.1%','FFR 1%']
    for ax,item in zip(axes[0],selected):
        g=item['gate'];r=g['matched_native2d_global'];mean=np.asarray(r['differences'])*100;ci=np.asarray(r['ci95'])*100
        y=np.arange(6);color='#247d8e' if item['arm']=='voxel3d' else '#a76346'
        ax.errorbar(mean,y,xerr=np.vstack([mean-ci[:,0],ci[:,1]-mean]),fmt='o',color=color,capsize=3)
        ax.axvline(0,color='#666666',lw=.8)
        for j in range(1,6):ax.plot([-.2,-.2],[j-.3,j+.3],color='#b83d4b',lw=2)
        ax.set_yticks(y,labels);ax.set_ylim(5.6,-.6);ax.set_xlim(-2.1,2.3)
        ax.set_title(('3D voxels' if item['arm']=='voxel3d' else 'PCA planes')+' vs native 2D')
        ax.set_xlabel('Paired change (percentage points)');ax.grid(axis='x',alpha=.15)
        ax.spines[['top','right']].set_visible(False)
    fig.suptitle('More local recovery can coexist with a broader-budget tradeoff',fontsize=13)
    fig.text(.5,.02,'Actual 2M support · 1M heldout references · four-start queries\nPointwise 95% paired intervals; red marks show the −0.2 pp guard for non-B15 budgets.',ha='center',fontsize=9)
    fig.tight_layout(rect=[0,.1,1,.94]);outputs={}
    for ext in ['png','svg']:
        p=ROOT/'delivery'/('query-voxel-paired-budgets.'+ext);fig.savefig(p,dpi=170,bbox_inches='tight');outputs[ext]=bind(p)
    plt.close(fig);return outputs


def run():
    registration=read(experiment.MASTER);rows=[];states=[];gates=[];costs=[]
    transfer=read(experiment.TRANSFER) if experiment.TRANSFER.exists() else None
    for support,count in voxel.CASES:
        for arm in experiment.ARMS:
            c=experiment.case(support,count,arm)
            state=dict(support_rows=support*1000000,reference_rows=count,arm=arm,name=c['name'],
                initial=(support,count)==voxel.CASES[0],fit_complete=c['fit'].exists(),
                case_registered=c['registration'].exists(),gate_complete=c['gate'].exists())
            if c['gate'].exists():
                g=read(c['gate']);assert g['registration']==bind(experiment.MASTER)
                state['query_gate_passed']=g['query_gate_passed'];gates.append(dict(state,report=bind(c['gate']),gate=g))
            states.append(state)
            for method in [voxel.PRIMARY,*experiment.METHODS]:
                for view,getpath in [('global',voxel.score_path),('tile',voxel.tile_path)]:
                    p=getpath(c,method)
                    if not p.exists():continue
                    s=read(p);assert s['status']=='complete'
                    row=dict(state,method=method,view=view,score_path=str(p))
                    b=s['arrays']['budget_labels'];assert bind(b['path'])==b
                    import numpy as np
                    labels=np.load(b['path'])
                    if view=='global':values=s['global_recall']
                    else:
                        b=s['arrays']['recall'];assert bind(b['path'])==b;values=np.load(b['path']).mean(0)
                        b=s['arrays']['coverage'];assert bind(b['path'])==b;row['source_coverage']=float(np.load(b['path']).mean())
                        row['mean_eligible_owner_load']=s['loaded_references']['mean']
                    row.update({str(k):float(v) for k,v in zip(labels,values)})
                    rows.append(row)
    for p in sorted((ROOT/'jobs').glob('r26-*/receipt.json')):
        r=read(p);costs.append(dict(id=p.parent.name,status=r['status'],wall_seconds=r['wall_seconds'],
            charged_cpu_seconds=r['charged_cpu_seconds'],gpu_stage_seconds=r['gpu_stage_seconds'],
            peak_sampled_rss_bytes=r['peak_sampled_rss_bytes'],receipt_path=str(p)))
    outputs={}
    for label,data in [('metrics',rows),('query-costs',costs)]:
        buffer=io.StringIO()
        if data:
            writer=csv.DictWriter(buffer,fieldnames=list(dict.fromkeys(k for r in data for k in r)))
            writer.writeheader();writer.writerows(data)
        p=ROOT/'delivery'/('query-voxel-'+label+'.csv');p.write_text(buffer.getvalue());outputs[label]=bind(p)
    new_scores=sum(r['method']==experiment.PRIMARY and r['view']=='global' for r in rows)
    figures=plot_matched(gates)
    transfer_text='The initial three maps are admitted; the other nine remain conditional until the initial 3D gate passes.'
    if transfer is not None:
        transfer_text='The initial gate passed and the remaining nine primary panels are admitted.' if transfer['transfer_admitted'] else 'The initial 3D gate failed; the remaining nine panels are not admitted.'
    lines=['# Independent queries in 2D and 3D charts','',
        f'{new_scores}/12 possible four-start primary panels are complete. {transfer_text}','',
        'The three maps are native 2D, fitted 3D and a per-owner PCA projection of the 3D fit. Each receives the same centroid, bounded-line and dispersed-anchor search stages. Two-dimensional directions remain unchanged; three-dimensional directions use the registered golden-angle hemisphere sequence. Reference coordinates and owners do not change.','',
        'The primary 3D gate compares four-start placement both with its own Fermi baseline and with native 2D using the full search pipeline. All six global budgets and tile B15 retain the frozen guards. Candidate count, loading, source coverage and reference density stay distinct.','',
        '| Support | Reference population | Map | Case registered | Primary score | Query gate |',
        '| ---: | --- | --- | --- | --- | --- |']
    for s in states:
        available=any(r['name']==s['name'] and r['method']==experiment.PRIMARY and r['view']=='global' for r in rows)
        gate='Pass' if s.get('query_gate_passed') else 'Fail' if s['gate_complete'] else 'Pending'
        if not s['initial'] and transfer and not transfer['transfer_admitted']:gate='Not admitted'
        lines.append(f"| {s['support_rows']:,} | {s['reference_rows']:,} {'heldout' if s['reference_rows']==1000000 else 'projection'} | {s['arm']} | {'Yes' if s['case_registered'] else 'No'} | {'Complete' if available else 'Pending'} | {gate} |")
    if gates:
        lines+=['','| Support / references | Map | B15 change from own Fermi | Paired 95% interval | B15 change from matched 2D four-start | Gate |',
            '| --- | --- | ---: | --- | ---: | --- |']
        for item in gates:
            g=item['gate'];own=g['within_map_global'];matched=g['matched_native2d_global'];interval=own['ci95'][0]
            change='—' if matched is None else f"{100*matched['differences'][0]:+.4f} pp"
            lines.append(f"| {item['support_rows']:,} / {item['reference_rows']:,} | {item['arm']} | {100*own['differences'][0]:+.4f} pp | [{100*interval[0]:+.4f}, {100*interval[1]:+.4f}] pp | {change} | {'Pass' if g['query_gate_passed'] else 'Fail'} |")
        lines+=['','All six global-budget changes versus native 2D with the same four-start query rule:',
            '','| Map | Metric | Change | Paired 95% interval |','| --- | --- | ---: | --- |']
        for item in gates:
            other=item['gate']['matched_native2d_global']
            if other is None:continue
            for label,delta,ci in zip(['B15','B250','B2000','FFR 0.01%','FFR 0.1%','FFR 1%'],other['differences'],other['ci95']):
                lines.append(f"| {item['arm']} ({item['support_rows']:,}/{item['reference_rows']:,}) | {label} | {100*delta:+.4f} pp | [{100*ci[0]:+.4f}, {100*ci[1]:+.4f}] pp |")
        if figures:lines+=['','![Paired changes across every retrieval budget](query-voxel-paired-budgets.png)','']
        for item in gates:
            failed=[group+': '+name for group,checks in item['gate']['gate_components'].items() for name,value in checks.items() if not value]
            if failed:lines.append(f"Failed components for {item['arm']} ({item['support_rows']:,}/{item['reference_rows']:,}): "+', '.join(failed)+'.')
    lines+=['',f"Measured R26 query/admission work so far: {sum(r['wall_seconds'] for r in costs):,.2f} summed wall seconds, {sum(r['charged_cpu_seconds'] for r in costs):,.2f} charged CPU seconds, and {sum(r['gpu_stage_seconds'] for r in costs):,.2f} GPU-stage seconds. These are work sums, not elapsed makespan or per-query latency.",'',
        'The CSV preserves every completed global/tile budget for both restart checkpoints and the original Fermi baseline. Reference-map construction and shared preparation costs belong to the linked reference-fit dossier; they are not counted a second time as new query work. Density, pool sensitivity, shape and corrected tissue reuse each frozen map\'s own reports.','',
        'Paired intervals are exploratory and conditional on these maps and public development queries. The 1M heldout and 4M projection populations are different; support comparisons hold population fixed.','',
        '[Protocol and qualifications](next-query-voxel-search.md) · [All metrics](query-voxel-metrics.csv) · [Incremental query costs](query-voxel-query-costs.csv) · [Reference fits and density](reference-voxel.md) · [Within-owner effort](tile-budget-denominators.md)','']
    doc=ROOT/'delivery/query-voxel.md';doc.write_text('\n'.join(lines))
    stamp=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ');out=ROOT/'reports/query-voxel-deliveries'/(stamp+'.json')
    immutable(out,dict(status='complete',registration=bind(experiment.MASTER),source=bind(Path(__file__)),
        states=states,gates=gates,metrics=rows,incremental_query_costs=costs,primary_panels_complete=new_scores,
        transfer=transfer,document=bind(doc),csv=outputs,figures=figures,observed_utc=now()))
    write(ROOT/'reports/query-voxel-delivery-latest.json',dict(report=bind(out),document=bind(doc),csv=outputs))
    print('R26 delivery:',new_scores,'primary panels;',len(gates),'gates.',flush=True)


if __name__=='__main__':run()
