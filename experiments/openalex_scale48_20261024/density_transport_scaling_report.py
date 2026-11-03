"""All cells and controls for the admitted R29 matched scale replication."""
from .common import *
from . import density_transport_full as initial_fit
from . import density_transport_evaluation as initial
from . import density_transport_scaling as experiment
from . import density_transport_scaling_evaluation as evaluation
import csv
import io
import numpy as np

LABELS=['B15','B250','B2000','fraction_0.01pct','fraction_0.1pct','fraction_1pct']
DISPLAY=['B15','B250','B2000','FFR 0.01%','FFR 0.1%','FFR 1%']
CASES=[(2,1000000),*experiment.CASES]


def run():
    inputs=[bind(experiment.MASTER)];states=[];metrics=[];effects=[];sources=[];costs=[];densities=[];owner_parts=[]
    def observed(path):
        inputs.append(bind(path));return read(path)
    owner_lookup={}
    for p in (ROOT/'reports/density-owner-decomposition').glob('*/summary.json'):
        d=read(p);owner_lookup[d['density']['path']]=(p,d)
    for support,count in CASES:
        first=(support,count)==(2,1000000)
        folder=initial.BASE if first else evaluation.folder(support,count)
        registration=initial.REG if first else evaluation.REG
        source_path=initial_fit.OUT if first else experiment.case(support,count)['source_report']
        if source_path.exists():
            source=observed(source_path)
            for a in [dict(arm='native',source_recall=source['native_source_recall'],source_B15_difference=0.,
                           owner_graph_radius_spearman=source['native_owner_graph_radius_spearman']),*source['arms']]:
                sources.append(dict(support_rows=support*1000000,reference_rows=count,arm=a['arm'],
                    source_B15=a['source_recall'],source_B15_difference=a['source_B15_difference'],
                    owner_graph_radius_spearman=a['owner_graph_radius_spearman'],report=str(source_path)))
        for arm in ['native',*experiment.ARMS]:
            c=initial.case(arm) if first else evaluation.case(support,count,arm)
            gp=folder/(arm+'-gate.json');gate=observed(gp) if gp.exists() else None
            if gate:assert gate['registration']==bind(registration)
            states.append(dict(support_rows=support*1000000,reference_rows=count,arm=arm,
                fit_complete=c['fit'].exists(),gate_complete=gate is not None,
                gate_passed=None if gate is None else gate['gate_passed'],
                failed_components=[] if gate is None else [k for k,v in gate['gate_components'].items() if not v]))
            dp=initial.inherited.density_path(c)
            rho=observed(dp)['density']['0.001'].get('spearman') if dp.exists() else None
            densities.append(dict(support_rows=support*1000000,reference_rows=count,arm=arm,
                density_complete=dp.exists(),density_spearman=rho,report=str(dp)))
            if str(dp) in owner_lookup:
                op,d=owner_lookup[str(dp)];assert d['density']==bind(dp) and d['fit']==bind(c['fit'])
                inputs.append(bind(op));rank=d['result']['rank']
                assert abs(rank['correlation']-rho)<1e-14
                owner_parts.append(dict(support_rows=support*1000000,reference_rows=count,arm=arm,
                    density_spearman=rho,within_component=rank['within_component'],between_component=rank['between_component'],
                    within_centered_correlation=rank['within_centered_correlation'],between_mean_correlation=rank['between_mean_correlation'],
                    source_within_variance_fraction=rank['source_within_variance_fraction'],map_within_variance_fraction=rank['map_within_variance_fraction'],
                    anchors=d['anchors'],eligible_position_sha256=d['eligible_position_sha256'],
                    partition_sha256=d['partition']['sha256'],report=str(op)))
            for method in initial_fit.METHODS:
                for view,p in [('global',initial.inherited.score_path(c,method)),('tile',initial.inherited.tile_path(c,method))]:
                    if not p.exists():continue
                    r=observed(p);assert r['status']=='complete'
                    labels=np.load(r['arrays']['budget_labels']['path'])
                    values=r['global_recall'] if view=='global' else np.load(r['arrays']['recall']['path']).mean(0).tolist()
                    row=dict(support_rows=support*1000000,reference_rows=count,
                        reference_role='heldout_1m' if count==1000000 else 'proj_8m',arm=arm,method=method,view=view,
                        density_spearman=rho,score=str(p),**{str(k):float(v) for k,v in zip(labels,values)})
                    if view=='tile':
                        row.update(mean_loading=r['loaded_references']['mean'],
                            mean_coverage=float(np.load(r['arrays']['coverage']['path']).mean()))
                    metrics.append(row)
        for p in sorted(folder.glob('*-recall.json')):
            r=observed(p);assert r['status']=='complete'
            for record in r['records']:
                for label,value,ci in zip(DISPLAY,record['differences'],record['ci95']):
                    effects.append(dict(scope='within-cell',support_rows=support*1000000,reference_rows=count,
                        comparison=p.name.removesuffix('-recall.json'),measure=label,
                        difference=value,ci95_low=ci[0],ci95_high=ci[1],report=str(p)))
        for p in sorted(folder.glob('*-density-comparison.json')):
            r=observed(p);assert r['status']=='complete' and r['registration']==bind(registration)
            paired=r['paired'];ci=paired['interval95'][2]
            effects.append(dict(scope='within-cell',support_rows=support*1000000,reference_rows=count,
                comparison=p.name.removesuffix('-density-comparison.json'),measure='density Spearman',
                control_value=paired['estimates'][0],candidate_value=paired['estimates'][1],difference=paired['estimates'][2],
                ci95_low=None if ci is None else ci[0],ci95_high=None if ci is None else ci[1],report=str(p)))
    for p in sorted(evaluation.BASE.glob('ref*m-*.json')):
        density=p.name.endswith('-density-comparison.json')
        if not density and not p.name.endswith('-recall.json'):continue
        r=observed(p);assert r['status']=='complete'
        count=int(p.name.split('-')[0][3:-1])*1000000
        common=dict(scope='support2m-to4m',support_rows=4000000,reference_rows=count,
            comparison=p.name.removesuffix('-density-comparison.json').removesuffix('-recall.json'),report=str(p))
        if density:
            assert r['registration']==bind(evaluation.REG);paired=r['paired'];ci=paired['interval95'][2]
            effects.append(dict(common,measure='density Spearman',control_value=paired['estimates'][0],
                candidate_value=paired['estimates'][1],difference=paired['estimates'][2],
                ci95_low=None if ci is None else ci[0],ci95_high=None if ci is None else ci[1]))
        else:
            assert len(r['records'])==1;record=r['records'][0]
            for label,value,ci in zip(DISPLAY,record['differences'],record['ci95']):
                effects.append(dict(common,measure=label,difference=value,ci95_low=ci[0],ci95_high=ci[1]))
    for p in sorted((ROOT/'jobs').glob('r29-scale-*/receipt.json')):
        r=observed(p);costs.append(dict(id=p.parent.name,status=r['status'],wall_seconds=r['wall_seconds'],
            charged_cpu_seconds=r['charged_cpu_seconds'],gpu_stage_seconds=r['gpu_stage_seconds'],receipt=str(p)))
    tables={}
    for key,rows in [('metrics',metrics),('density',densities),('density-owner-parts',owner_parts),('effects',effects),('sources',sources),('costs',costs)]:
        buffer=io.StringIO();w=csv.DictWriter(buffer,fieldnames=list(dict.fromkeys(k for row in rows for k in row)) or ['status'])
        w.writeheader();w.writerows(rows);p=ROOT/'delivery'/('density-transport-scaling-'+key+'.csv')
        p.write_text(buffer.getvalue());tables[key]=bind(p)
    primary=[r for r in metrics if r['method']==initial.PRIMARY and r['view']=='global']
    lines=['# Density transport at matched support and reference scales','',
        f'Observed {now()}. The initial 2M-support / heldout1M-reference source-radius treatment passes the registered density and query guards. '
        'Its uniform-target control fails the density-improvement threshold. This admits the same two treatments at the three remaining matched cells, without parameter changes.', '',
        'Every transferred map is evaluated even if its source-proxy improvement fails. Actual support is 2M or 4M; reference populations are heldout1M or projection4M. '
        'The two reference populations are not a nested ladder. Within each population, support contrasts share reference and query identities. '
        'Each cell retains its own native cold map, the uniform-target control and the source-radius treatment. All points keep their original owner.', '',
        '| Support | References | Arm | Fit | Density/query gate |', '|---:|---:|---|---|---|']
    for r in states:
        gate='Control' if r['arm']=='native' else 'Pending' if r['gate_passed'] is None else 'Pass' if r['gate_passed'] else 'Fail'
        lines.append(f"| {r['support_rows']:,} | {r['reference_rows']:,} | {r['arm']} | "+('Complete' if r['fit_complete'] else 'Pending')+' | '+gate+' |')
    lines+=['','Four-start independent-query outcomes. Existing native results may appear before a new treatment completes.', '',
        '| Support | References | Map | B15 | B250 | B2000 | FFR 0.01% | FFR 0.1% | FFR 1% | Density Spearman |',
        '|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|']
    primary_lookup={(r['support_rows'],r['reference_rows'],r['arm']):r for r in primary}
    for d in densities:
        r=primary_lookup.get((d['support_rows'],d['reference_rows'],d['arm']))
        density=('Undefined' if d['density_complete'] else 'Pending') if d['density_spearman'] is None else f"{d['density_spearman']:.6f}"
        values=['Pending']*6 if r is None else [f'{100*r[k]:.4f}%' for k in LABELS]
        lines.append(f"| {d['support_rows']:,} | {d['reference_rows']:,} | {d['arm']} | "+' | '.join(values)+' | '+density+' |')
    lines+=['','The unchanged gate requires density Spearman gain ≥.01 with a positive paired lower bound, B15 mean loss no worse than .001, '
        'all six query-budget lower bounds ≥−.002, and tile-B15 lower bound ≥−.002. Loading and source coverage must remain identical. '
        'The transfer-cell gates are descriptive replications; they do not authorize another scale. No 8M transport is registered.', '',
        '| Matched comparison | Measure | Difference | Pointwise 95% interval |', '|---|---|---:|---|']
    for r in effects:
        if r['measure'] not in ['B15','FFR 1%','density Spearman']:continue
        if r['scope']=='within-cell' and '-vs-native' not in r['comparison'] and r['comparison']!='source-vs-uniform':continue
        factor=1 if r['measure']=='density Spearman' else 100;unit='' if factor==1 else ' pp'
        delta='Undefined' if r['difference'] is None else f"{factor*r['difference']:+.5f}{unit}"
        ci='Undefined' if r['ci95_low'] is None else f"[{factor*r['ci95_low']:+.5f}, {factor*r['ci95_high']:+.5f}]{unit}"
        label=(f"{r['support_rows']//1000000}M support / {r['reference_rows']//1000000}M refs / " if r['scope']=='within-cell' else 'Support 2M→4M / ')+r['comparison']
        lines.append(f"| {label} | {r['measure']} | {delta} | {ci} |")
    plots=[]
    if primary:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        fig,axes=plt.subplots(2,3,figsize=(12,7),constrained_layout=True)
        for row,count in enumerate([1000000,4000000]):
            for col,(key,title,factor) in enumerate([('B15','B15 (%)',100),('fraction_0.1pct','FFR 0.1% (%)',100),('density_spearman','Density Spearman',1)]):
                ax=axes[row,col]
                for arm,label,color in zip(['native','diffusion_uniform','diffusion_radius'],
                        ['Native','Uniform target','Source-radius target'],['#737373','#dd8a16','#1f77b4']):
                    records=densities if key=='density_spearman' else primary
                    lookup={r['support_rows']:r[key] for r in records if r['reference_rows']==count and r['arm']==arm}
                    vals=[lookup.get(n) for n in [2000000,4000000]]
                    ax.plot([2,4],[np.nan if v is None else factor*v for v in vals],'o--',color=color,label=label)
                ax.set_xlim(1.8,4.2);ax.set_xticks([2,4],['2M','4M']);ax.set_xlabel('Actual source support')
                ax.set_ylabel(title);ax.grid(alpha=.2)
                ax.set_title(('Heldout 1M references' if count==1000000 else 'Projection 4M references')+'\n'+title,fontsize=11)
        handles,labels=axes[0,0].get_legend_handles_labels();fig.legend(handles,labels,loc='outside upper center',ncol=3,frameon=False)
        for suffix in ['png','svg']:
            p=ROOT/'delivery'/('density-transport-scaling.'+suffix);fig.savefig(p,dpi=160,bbox_inches='tight');plots.append(bind(p))
        plt.close(fig);lines+=['','![Matched support comparisons](density-transport-scaling.png)','',
            'Dashed segments connect two observed support sizes; they are not a fitted scaling law. Missing treatment outcomes remain gaps. Exact density appears as soon as measured, independently of query-score availability.']
    owner_effects=[]
    parts={(r['support_rows'],r['reference_rows'],r['arm']):r for r in owner_parts}
    for support,count in CASES:
        parent=parts.get((support*1000000,count,'native'))
        if parent is None:continue
        for arm in ['diffusion_radius','diffusion_uniform']:
            child=parts.get((support*1000000,count,arm))
            if child is None:continue
            for k in ['anchors','eligible_position_sha256','partition_sha256']:assert child[k]==parent[k]
            a=child['within_component']-parent['within_component'];b=child['between_component']-parent['between_component']
            delta=child['density_spearman']-parent['density_spearman'];assert abs(a+b-delta)<1e-14
            interval=next((r for r in effects if r['scope']=='within-cell' and r['support_rows']==support*1000000
                and r['reference_rows']==count and r['comparison']==arm+'-vs-native' and r['measure']=='density Spearman'),None)
            owner_effects.append(dict(support_rows=support*1000000,reference_rows=count,arm=arm,
                within_component_change=a,between_component_change=b,density_spearman_change=delta,
                ci95_low=None if interval is None else interval['ci95_low'],ci95_high=None if interval is None else interval['ci95_high']))
    if owner_effects:
        lines+=['','Exact density changes within and between the unchanged owners use the same bound anchor sample. The signed normalized covariance components sum to each map\'s Spearman, and their differences sum to its density change. They are descriptive components, not causal effects or percentages of explained variance.','',
            '| Support / references | Target | Within component change | Between component change | Total Spearman change |','|---|---|---:|---:|---:|']
        for r in owner_effects:
            lines.append(f"| {r['support_rows']//1000000}M / {r['reference_rows']//1000000}M | {r['arm']} | {r['within_component_change']:+.6f} | {r['between_component_change']:+.6f} | {r['density_spearman_change']:+.6f} |")
        buffer=io.StringIO();w=csv.DictWriter(buffer,fieldnames=list(owner_effects[0]));w.writeheader();w.writerows(owner_effects)
        p=ROOT/'delivery/density-transport-scaling-owner-effects.csv';p.write_text(buffer.getvalue());tables['owner-effects']=bind(p)
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        from matplotlib.lines import Line2D
        from matplotlib.patches import Patch
        fig,ax=plt.subplots(figsize=(12,6));x=np.arange(len(owner_effects));positive=np.zeros(len(x));negative=np.zeros(len(x))
        for key,color in [('within_component_change','#347e77'),('between_component_change','#d49a43')]:
            value=np.asarray([r[key] for r in owner_effects]);bottom=np.where(value>=0,positive,negative)
            ax.bar(x,value,bottom=bottom,color=color,width=.68)
            positive+=np.maximum(value,0);negative+=np.minimum(value,0)
        for j,r in enumerate(owner_effects):
            y=r['density_spearman_change'];low,high=r['ci95_low'],r['ci95_high']
            if low is not None:ax.errorbar(j,y,yerr=[[y-low],[high-y]],fmt='D',color='#222222',markersize=4,capsize=3,lw=1)
            else:ax.plot(j,y,'D',color='#222222',markersize=4)
        ax.axhline(0,color='.4',lw=.8);ax.axhline(.01,color='.45',ls='--',lw=1)
        labels=[f"{r['support_rows']//1000000}M / {r['reference_rows']//1000000}M\n"+('Radius' if r['arm']=='diffusion_radius' else 'Uniform') for r in owner_effects]
        ax.set_xticks(x,labels);ax.set_xlabel('Source support / reference count; transport target')
        ax.set_ylabel('Change in density Spearman versus native');ax.grid(axis='y',alpha=.16);ax.set_axisbelow(True)
        ax.spines[['top','right']].set_visible(False)
        handles=[Patch(color='#347e77',label='Within-owner component'),Patch(color='#d49a43',label='Between-owner component'),
            Line2D([],[],color='#222222',marker='D',ls='',label='Total + paired 95% interval'),Line2D([],[],color='.45',ls='--',label='Frozen total-gain threshold')]
        fig.legend(handles=handles,loc='upper center',bbox_to_anchor=(.5,.92),ncol=2,frameon=False)
        fig.suptitle('Density improvement with fixed owners',fontsize=15,y=.99)
        fig.text(.08,.035,'Signed covariance components; changes are not causal attributions. Only the total has a paired anchor-bootstrap interval.\n'
            'Comparisons share anchors and owners within each cell. The 1M heldout and 4M projection populations are different roles.\n'
            'Uniform-target controls and the 2M-support / 4M-reference radius result remain below the frozen total-gain threshold.',fontsize=9,color='.3')
        fig.subplots_adjust(left=.09,right=.98,bottom=.25,top=.76)
        for ext in ['png','svg']:
            p=ROOT/'delivery'/('density-transport-owner-components.'+ext);fig.savefig(p,dpi=160,bbox_inches='tight');plots.append(bind(p))
        plt.close(fig);lines+=['','![Within and between owner density changes](density-transport-owner-components.png)','',
            '[All owner components](density-transport-scaling-density-owner-parts.csv) · [Matched component differences](density-transport-scaling-owner-effects.csv) · [Decomposition definitions](density-owner-decomposition.md)','']
    lines+=['','The source-only proxy uses same-owner graph radii and is exported separately from exact whole-reference density. '
        'Exact density retains the campaign anchor policy and paired IID-anchor reranking. Retrieval intervals use paired public-development identity families. '
        'These pointwise intervals condition on fitted maps and do not include adaptive-selection, optimizer-seed or dataset uncertainty. '
        'All seven placement methods and both global/tile views remain in the metrics CSV; no composite score replaces the measures.', '',
        f"Completed additional transfer work totals {sum(r['charged_cpu_seconds'] for r in costs)/3600:.4f} charged CPU core-hours and "
        f"{sum(r['gpu_stage_seconds'] for r in costs)/3600:.4f} GPU-stage hours. Parent fits and the initial screen retain their original costs; these sums are not makespan or insertion latency.", '',
        '[Initial experiment and literature](round29-density-transport.md) · [All metrics](density-transport-scaling-metrics.csv) · '
        '[Exact density](density-transport-scaling-density.csv) · [All paired effects](density-transport-scaling-effects.csv) · [Source proxies](density-transport-scaling-sources.csv) · '
        '[Additional costs](density-transport-scaling-costs.csv) · [Metric definitions](metric-card.md)','']
    doc=ROOT/'delivery/density-transport-scaling.md';doc.write_text('\n'.join(lines))
    stamp=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ');out=ROOT/'reports/density-transport-scaling-deliveries'/(stamp+'.json')
    immutable(out,dict(status='complete',registration=bind(experiment.MASTER),source=bind(Path(__file__)),inputs=inputs,
        states=states,metrics=metrics,densities=densities,effects=effects,sources=sources,costs=costs,
        density_owner_parts=owner_parts,density_owner_effects=owner_effects,plots=plots,document=bind(doc),csv=tables,observed_utc=now()))
    write(ROOT/'reports/density-transport-scaling-delivery-latest.json',dict(report=bind(out),document=bind(doc),csv=tables))
    print('R29 scale delivery:',len(primary),'four-start conditions;',sum(r['gate_complete'] for r in states),'gates.',flush=True)


if __name__=='__main__':run()
