"""R29 progress with source proxies kept separate from benchmark outcomes."""
from .common import *
from . import density_transport_probe as probe
from . import density_transport_full as full
from . import density_transport_evaluation as evaluation
import csv
import numpy as np


def example_tiles():
    if not full.OUT.exists():return [],[]
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from scipy.stats import rankdata
    # Fixed population-rank positions from the original probe, independent of gains.
    owners=[read(probe.MASTER)['owners'][i] for i in [3,8,12]]
    fig,axes=plt.subplots(3,3,figsize=(10,9),constrained_layout=True);bindings=[]
    for row,owner in enumerate(owners):
        ip=full.BASE/'owners'/f'{owner:04d}'/'input.json';ir=read(ip)
        fp=full.BASE/'owners'/f'{owner:04d}'/'fit.json';fr=read(fp)
        bindings.extend([bind(ip),bind(fp)])
        with np.load(ir['arrays']['path']) as data:
            native=data['world'];h=data['source_radius'];lo=data['lower'];hi=data['upper']
        with np.load(fr['arrays']['path']) as data:
            values=[native,data['diffusion_uniform'].copy(),data['diffusion_radius'].copy()]
        color=(rankdata(h,method='average')-.5)/len(h)
        for col,(points,title) in enumerate(zip(values,['Native cold map','Uniform-target diffusion','Source-radius diffusion'])):
            ax=axes[row,col];unit=(points-lo)/(hi-lo)
            assert np.all((unit>=0)&(unit<=1))
            artist=ax.scatter(unit[:,0],unit[:,1],c=color,cmap='viridis',vmin=0,vmax=1,s=2,alpha=.65,rasterized=True)
            ax.set_xlim(0,1);ax.set_ylim(0,1);ax.set_aspect('equal');ax.set_xticks([]);ax.set_yticks([])
            if row==0:ax.set_title(title,fontsize=10)
            if col==0:ax.set_ylabel(f'Owner {owner}\n{len(h):,} references',fontsize=10)
    bar=fig.colorbar(artist,ax=axes,fraction=.025,pad=.025)
    bar.set_label('Within-owner percentile of source-graph mean radius')
    plots=[]
    for suffix in ['png','svg']:
        p=ROOT/'delivery'/('round29-density-transport-tiles.'+suffix);fig.savefig(p,dpi=160,bbox_inches='tight');plots.append(bind(p))
    plt.close(fig);return plots,bindings


def run():
    rows=[];inputs=[bind(probe.MASTER)];stages=[]
    for label,path in [('16-owner probe',probe.OUT),('512-owner replication',full.OUT)]:
        if not path.exists():stages.append(dict(stage=label,status='pending'));continue
        r=read(path);inputs.append(bind(path));assert r['status']=='complete'
        records=[dict(arm='native',source_recall=r['native_source_recall'],source_B15_difference=0.,
            owner_graph_radius_spearman=r['native_owner_graph_radius_spearman']),*r['arms']]
        for arm in records:
            rows.append(dict(stage=label,reference_rows=r.get('reference_rows',r.get('reference_count')),
                source_radius_eligible_rows=r['source_radius_eligible_rows'],arm=arm['arm'],
                source_B15=arm['source_recall'],source_B15_difference=arm['source_B15_difference'],
                owner_graph_radius_spearman=arm['owner_graph_radius_spearman'],
                density_proxy_gain=arm['owner_graph_radius_spearman']-r['native_owner_graph_radius_spearman']
                    if arm['owner_graph_radius_spearman'] is not None and r['native_owner_graph_radius_spearman'] is not None else None,
                admitted=arm.get('admitted_to_full_source_screen',
                    r.get('independent_query_evaluation_admitted') if arm['arm']=='diffusion_radius' else None),report=str(path)))
        stages.append(dict(stage=label,status='complete',report=bind(path),
            source_screen_checks=r.get('source_screen_checks')))
    density_rows=[];query_rows=[];gates=[];transfer=None
    if evaluation.REG.exists():
        inputs.append(bind(evaluation.REG))
        for p in sorted(evaluation.BASE.glob('*-density-comparison.json')):
            r=read(p);assert r['registration']==bind(evaluation.REG)
            inputs.append(bind(p));paired=r['paired'];ci=paired['interval95'][2]
            density_rows.append(dict(comparison=p.name.removesuffix('-density-comparison.json'),
                control_spearman=paired['estimates'][0],candidate_spearman=paired['estimates'][1],
                difference=paired['estimates'][2],ci95_low=ci[0] if ci else None,ci95_high=ci[1] if ci else None,
                anchors=paired['anchors'],draws=paired['draws'],report=str(p)))
        for arm in ['native',*evaluation.ARMS]:
            c=evaluation.case(arm)
            for method in full.METHODS:
                for view,p in [('global',evaluation.inherited.score_path(c,method)),
                               ('tile',evaluation.inherited.tile_path(c,method))]:
                    if not p.exists():continue
                    r=read(p);assert r['status']=='complete';inputs.append(bind(p))
                    values=r['global_recall'] if view=='global' else np.load(r['arrays']['recall']['path']).mean(0).tolist()
                    labels=np.load(r['arrays']['budget_labels']['path'])
                    query_rows.append(dict(arm=arm,method=method,view=view,report=str(p),
                        **{str(k):float(v) for k,v in zip(labels,values)}))
            p=evaluation.BASE/(arm+'-gate.json')
            if p.exists():
                r=read(p);assert r['registration']==bind(evaluation.REG);inputs.append(bind(p))
                gates.append(dict(arm=arm,passed=r['gate_passed'],failed_components=[k for k,v in r['gate_components'].items() if not v],report=str(p)))
        p=evaluation.BASE/'transfer-admitted.json'
        if p.exists():transfer=read(p);assert transfer['registration']==bind(evaluation.REG);inputs.append(bind(p))
    extra_tables={}
    for key,data in [('density',density_rows),('queries',query_rows)]:
        p=ROOT/'delivery'/('round29-density-transport-'+key+'.csv')
        with p.open('w',newline='') as f:
            fields=list(dict.fromkeys(k for r in data for k in r)) or ['status']
            w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(data)
        extra_tables[key]=bind(p)
    plots,examples=example_tiles();inputs+=examples
    table=ROOT/'delivery/round29-density-transport.csv'
    with table.open('w',newline='') as f:
        fields=list(rows[0]) if rows else ['stage','arm','source_B15','owner_graph_radius_spearman']
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)
    lines=['# Density correction inside fixed tiles','',
        f'Observed {now()}. This round separates a change in each owner\'s point-cloud size from a smooth change of spacing inside the owner.', '',
        'The first screen selects sixteen owners solely by population rank and uses all 31,403 of their reference points. '
        'Actual source support remains 2M and the reference role is the original heldout1M population. No query coordinate, '
        'query truth or evaluation-density anchor is used to fit either correction.', '',
        '| Source screen | Arm | Source-neighbor B15 | Difference vs native | Owner-graph radius correlation | Gain vs native |',
        '|---|---|---:|---:|---:|---:|']
    for r in rows:
        density='Undefined' if r['owner_graph_radius_spearman'] is None else f"{r['owner_graph_radius_spearman']:.6f}"
        gain='Undefined' if r['density_proxy_gain'] is None else f"{r['density_proxy_gain']:+.6f}"
        lines.append(f"| {r['stage']} | {r['arm']} | {100*r['source_B15']:.4f}% | "
            f"{100*r['source_B15_difference']:+.4f} pp | {density} | {gain} |")
    lines+=['', 'The frozen source gate requires a density-proxy gain of at least .01 over native and .005 over the matched control, '
        'with source-neighbor recall falling by no more than .002. The size-calibration family fails its density gates and closes. '
        'Source-weighted diffusion passes the sixteen-owner screen, so only that pair receives the full512-owner source replication. '
        'No parameter or threshold changes at the full screen.', '',
        'Size calibration contracts each cloud isotropically inside its owner, using source/map median radii; its control gives every '
        'owner the same population-weighted geometric-mean contraction. Diffusion instead constructs a smoothed radius-ratio field on '
        'a48×48 grid and integrates a no-flux heat-driven transport. Its control uses a constant source-radius target. All four probe '
        'outcomes remain in the table. Uniform-target diffusion itself improves the proxy, which is why the matched control matters.', '',
        'The unusual connection is [Gastner and Newman\'s diffusion cartogram](https://arxiv.org/html/physics/0401102v1): '
        'density-driven transport with no flow through enclosing walls. Our radius-ratio target, finite grid and fixed tile domains '
        'are adaptations, without the continuous algorithm\'s guarantees. [Density-preserving embeddings](https://github.com/hhcho/densvis) '
        'motivate keeping density separate from neighbor recall; this method does not implement the den-SNE or densMAP objective.', '',
        'The numerical core replays a finite-volume Neumann Laplacian, preserves grid mass and wall points, and matches an analytic '
        'one-dimensional cumulative-density transform within2.55×10⁻⁵. Refining the smooth two-dimensional fixture from48 to96 cells '
        'changes positions by at most3.11×10⁻⁵. Synthetic mesh orientation checks are not a proof that every production field is invertible. '
        'Finite coordinates, bounded transport steps and original-owner containment are checked in production.', '',
        'The density column is a source proxy: same-owner graph source radii versus exact same-owner map radii, pooled over source radii>.001. '
        'It differs from the campaign metric, which uses exact whole-reference source neighbors and the frozen8,000-anchor policy. '
        'These are fitted-reference screens, not independently inserted query recall. Point counts weight the source B15 aggregate; '
        'the selected-owner screen is not a representative population estimate.', '']
    if full.OUT.exists():
        r=read(full.OUT)
        lines+=['The full source screen '+('passes; independent-query and exact global-density evaluation is separately registered.'
            if r['independent_query_evaluation_admitted'] else 'fails and closes this transfer. No independent-query or4M transfer is admitted.'),'']
    else:lines+=['The full source replication is pending. It must pass before exact global density and independent-query evaluation are admitted.','']
    if plots:
        lines+=['![Three fixed population-ranked tile examples](round29-density-transport-tiles.png)','',
            'These three examples are fixed positions 3, 8 and 12 in the original population-ranked probe roster, not tiles chosen by improvement. '
            'Rows share identical reference points and colors across the three maps. Color shows the within-owner percentile of the fitted source-graph radius proxy; '
            'it is not exact whole-reference density. Axes normalize each original owner box separately. No point changes owner.', '']
    if density_rows:
        lines+=['Exact global density uses the original 8,000 eligible anchors, with 2,000 paired IID-anchor reranking draws. These intervals condition on the fitted maps and source pool; they do not include optimizer, dataset or adaptive-selection uncertainty.','',
            '| Exact density comparison | Control | Candidate | Difference | Pointwise 95% interval |',
            '|---|---:|---:|---:|---|']
        for r in density_rows:
            def fmt(value):return 'Undefined' if value is None else f'{value:.6f}'
            lines.append(f"| {r['comparison']} | {fmt(r['control_spearman'])} | {fmt(r['candidate_spearman'])} | {fmt(r['difference'])} | [{fmt(r['ci95_low'])}, {fmt(r['ci95_high'])}] |")
        lines+=['','The registered density-first gate requires a global correlation gain of at least .01 with a positive paired lower bound. It also requires B15 mean loss no worse than .001, all six query-budget lower bounds no worse than −.002, and tile-B15 lower bound no worse than −.002. The uniform-target control cannot authorize transfer.','']
    primary=[r for r in query_rows if r['method']==evaluation.PRIMARY and r['view']=='global']
    if primary:
        lines+=['Independent four-start query placement:','',
            '| Map | B15 | B250 | B2000 | FFR 0.01% | FFR 0.1% | FFR 1% |',
            '|---|---:|---:|---:|---:|---:|---:|']
        for r in primary:
            values=read(r['report'])['global_recall']
            lines.append('| '+r['arm']+' | '+' | '.join(f'{100*v:.4f}%' for v in values)+' |')
        lines+=['']
    for r in gates:
        lines+=['The '+r['arm']+' gate '+('passes.' if r['passed'] else 'fails: '+', '.join(r['failed_components'])+'.'),'']
    if transfer is None:
        lines+=['The independent-query decision is pending. A density gain alone does not authorize the 4M transfer.','']
    else:
        lines+=['The matched 2M/4M support by 1M/4M reference transfer is '+('admitted for separate registration.' if transfer['transfer_admitted'] else 'closed by the registered primary gate.'),'']
    from . import density_transport_scaling as scaling
    if scaling.MASTER.exists():
        inputs.append(bind(scaling.MASTER))
        lines+=['The [matched scale replication](density-transport-scaling.md) is now registered for all three remaining cells. '
            'Both treatments receive independent-query evaluation at every transferred scale, including any failed source-proxy outcome.','']
    lines+=['This evaluation treats density as the primary improvement and retains all six query budgets with explicit '
        'noninferiority limits, plus tile-only recall and unchanged ownership/loading. It would establish a density/recall tradeoff, '
        'not automatically a higher-B15 winner. No8M transport is registered.', '',
        '[Source results CSV](round29-density-transport.csv) · [Exact density comparisons](round29-density-transport-density.csv) · '
        '[All query metrics](round29-density-transport-queries.csv) · [Original density decomposition](density-owner-decomposition.md) · '
        '[Metric definitions](metric-card.md)', '']
    doc=ROOT/'delivery/round29-density-transport.md';doc.write_text('\n'.join(lines))
    stamp=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ');out=ROOT/'reports/density-transport-deliveries'/(stamp+'.json')
    immutable(out,dict(status='complete',source=bind(Path(__file__)),inputs=inputs,stages=stages,
        rows=rows,density=density_rows,queries=query_rows,gates=gates,transfer=transfer,
        plots=plots,document=bind(doc),csv=bind(table),additional_csv=extra_tables,observed_utc=now()))
    write(ROOT/'reports/density-transport-delivery-latest.json',dict(report=bind(out),document=bind(doc),csv=bind(table)))
    print('R29 delivery:',len(rows),'source-proxy rows;',len(density_rows),'exact density contrasts;',len(gates),'query gates.',flush=True)


if __name__=='__main__':run()
