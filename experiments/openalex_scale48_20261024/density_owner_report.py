"""Readable density covariance components without attributing causal effects."""
from .common import *
from . import density_owner as audit
from . import support_reference_transfer as matched
from . import dimensional_annealing as annealing
from . import reference_voxel_refit as voxel
import csv
import io


def reference_ladder():
    pairs=[]
    for count,prefix in [(1000000,'reference1m-projection'),(2000000,'reference2m-projection'),
                         (4000000,'reference4m'),(8000000,'reference8m')]:
        for suffix,label in [('s42','Cold'),('fermi-u65536-s42','Occupancy')]:
            pairs.append((count,label,prefix+'-N2-fixed512-cold1000-'+suffix))
    return pairs


def figures(lookup):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np
    fig,axes=plt.subplots(2,3,figsize=(13,7),sharey=True,constrained_layout=True)
    series=[('correlation','Total Spearman','#202020'),('within_component','Within-owner component','#2377b4'),
            ('between_component','Between-owner component','#d47912')]
    for i,label in enumerate(['Cold','Occupancy']):
        names=[(count/1e6,name) for count,kind,name in reference_ladder() if kind==label]
        conditions=[(names,'2M fixed support; nested projection references','References (millions)')]
        for count,role in [(1000000,'heldout1M'),(4000000,'projection4M')]:
            names=[(support,matched.paths(support,count)['cold' if label=='Cold' else 'occupancy']) for support in [2,4]]
            conditions.append((names,role+' references; direct512 owners','Support (millions)'))
        for j,(names,title,xlabel) in enumerate(conditions):
            ax=axes[i,j]
            for field,legend,color in series:
                values=[(n,lookup[name].get(field)) for n,name in names if name in lookup]
                values=[(n,v) for n,v in values if v is not None]
                if values:
                    x,y=zip(*values);ax.plot(x,y,'o-',color=color,label=legend,linewidth=1.5,markersize=4)
            for _,name in names:
                if name in lookup and lookup[name].get('correlation') is not None:
                    r=lookup[name];np.testing.assert_allclose(r['correlation'],r['within_component']+r['between_component'],rtol=0,atol=1e-12)
            ax.set_title(label+'\n'+title,fontsize=10);ax.set_xlabel(xlabel);ax.set_xticks([n for n,_ in names])
            ax.set_ylim(0,.52);ax.grid(alpha=.2)
            if j==0:ax.set_ylabel('Normalized rank covariance')
    handles,labels=axes[0,0].get_legend_handles_labels()
    fig.legend(handles,labels,loc='outside upper center',ncol=3,frameon=False)
    paths=[]
    for suffix in ['png','svg']:
        p=ROOT/'delivery'/('density-owner-scaling.'+suffix);fig.savefig(p,dpi=160,bbox_inches='tight');paths.append(bind(p))
    plt.close(fig);return paths


def run():
    rows=[];pending=[];bindings=[]
    for p in sorted((ROOT/'registrations/density-owner-decomposition').glob('*.json')):
        r=read(p);output=Path(r['output'])
        if not output.exists():pending.append(r['labels']);continue
        d=read(output);assert d['status']=='complete' and d['registration']==bind(audit.REG) and d['input_registration']==bind(p)
        assert d['original_density_spearman_replayed'] and d['ordered_reference_ids_and_anchor_routes_replayed']
        bindings.append(bind(output))
        for measure,record in d['result'].items():
            if measure not in ['rank','log_radius']:continue
            row=dict(d['labels'],measure=measure,anchors=d['anchors'],report=str(output))
            row.update({k:v for k,v in record.items() if k!='owner_anchor_counts'})
            row.update({'owner_anchor_'+k:v for k,v in record.get('owner_anchor_counts',{}).items()})
            rows.append(row)
    output=io.StringIO()
    if rows:
        writer=csv.DictWriter(output,fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        writer.writeheader();writer.writerows(rows)
    cp=ROOT/'delivery/density-owner-decomposition.csv';cp.write_text(output.getvalue())
    selected=[]
    for support,count in matched.CASES:
        c=matched.paths(support,count)
        selected.extend([(c['cold'],'Cold'),(c['occupancy'],'Occupancy')])
    c=annealing.case(2,1000000)
    selected.extend((name,arm) for arm,name in c['names'].items())
    c=voxel.paths(2,1000000)
    selected.extend((name,arm) for arm,name in c['names'].items())
    selected.extend(('support2m-reference1m-direct512-density-'+arm,arm) for arm in ['diffusion_radius','diffusion_uniform'])
    lookup={r['model']:r for r in rows if r['measure']=='rank'}
    plots=figures(lookup)
    def fmt(value):return 'Undefined' if value is None else f'{value:.5f}'
    lines=['# Density ordering within and between tiles','',
        f'{len(bindings)}/{len(bindings)+len(pending)} registered reference-map density reports are complete.','',
        'This diagnostic reuses the original source/map radii and the same first 8,000 source-eligible anchors. It ranks radii globally, then separates the observed rank covariance into variation around each owner mean and variation between those means. The two signed components, normalized by the original total-rank standard deviations, sum to the existing density Spearman. They are not fractions of explained variance or causal effects.','',
        '![Density covariance components across separate scaling axes](density-owner-scaling.png)','',
        'The left column holds 2M coarse support and the original nested owner hierarchy fixed while projection-reference prefixes grow from 1M to 8M. The two right columns hold the indicated reference population fixed and compare actual 2M/4M support with direct512 owners. These columns are distinct studies, not one curve. Each map uses its original source-eligible density anchors; the selected anchors and exact source neighborhoods may change across reference prefixes. Lines are descriptive connections, without fitted scaling laws or uncertainty intervals.','',
        'Nested projection-reference ladder:', '',
        '| References | Map | Density Spearman | Within-owner component | Between-owner component | Within-centered rank correlation |',
        '| ---: | --- | ---: | ---: | ---: | ---: |']
    for count,label,name in reference_ladder():
        if name not in lookup:continue
        r=lookup[name]
        lines.append(f'| {count:,} | {label} | '+' | '.join(fmt(r.get(k)) for k in ['correlation','within_component','between_component','within_centered_correlation'])+' |')
    lines+=['','Matched support/reference maps, dimensional-collapse controls and diffusion corrections:',
        '','| Support | References | Map | Density Spearman | Within-owner component | Between-owner component | Within-centered rank correlation |',
        '| ---: | ---: | --- | ---: | ---: | ---: | ---: |']
    for name,label in selected:
        if name not in lookup:continue
        r=lookup[name]
        lines.append(f"| {r['support_rows']:,} | {r['reference_rows']:,} | {label} | "+
            ' | '.join(fmt(r.get(k)) for k in ['correlation','within_component','between_component','within_centered_correlation'])+' |')
    lines+=['','The within-centered correlation rescales the within-owner cross-product by the remaining within-owner variances. It is not the average of per-owner Spearman correlations: ranks are computed on the full anchor sample before centering. The between-mean correlation weights owners by their observed anchor counts. Neither statistic is a new primary score or advancement criterion.','',
        'The CSV retains every eligible map, both normalized components, source/map within-owner rank-variance fractions, and owner anchor counts. Small owner samples can contribute sampling variation to the between-owner component; no uncertainty or population decomposition is claimed. Empty cells mark undefined quantities. The separate log-radius view uses natural logs without winsorization and becomes undefined if any retained map radius is zero. It does not replace the existing winsorized log-density diagnostic.','',
        'A positive homothety preserves mathematical within-owner neighbor ranks, but it can change cross-owner neighborhoods and whole-map density. This decomposition does not predict the outcome of that intervention. Local layout changes can affect both components. Source-support size and reference population remain separate, and heldout1M/projection4M are not a nested scale sequence.','',
        '[All components and anchor counts](density-owner-decomposition.csv) · [Metric definitions](metric-card.md) · [Dimensional-annealing controls](dimensional-annealing.md)','']
    doc=ROOT/'delivery/density-owner-decomposition.md';doc.write_text('\n'.join(lines))
    stamp=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ');rp=ROOT/'reports/density-owner-deliveries'/(stamp+'.json')
    immutable(rp,dict(status='complete',registration=bind(audit.REG),source=bind(Path(__file__)),
        completed_maps=len(bindings),pending=pending,input_reports=bindings,rows=rows,plots=plots,document=bind(doc),csv=bind(cp),observed_utc=now()))
    write(ROOT/'reports/density-owner-delivery-latest.json',dict(report=bind(rp),document=bind(doc),csv=bind(cp)))
    print('Density owner delivery:',len(bindings),'complete;',len(pending),'pending.',flush=True)


if __name__=='__main__':run()
