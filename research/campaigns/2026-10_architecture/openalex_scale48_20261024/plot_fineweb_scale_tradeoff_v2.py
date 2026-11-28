"""Keep the first completed4M baseline's conflicting diagnostics visible."""
from .common import *
from .stage_benchmarks import job
from .scheduler_phase_v3 import validate
import numpy as np
import csv
import sys


REG=ROOT/'registrations/fineweb-scale-tradeoff-figure-v2.json'
OUT=ROOT/'reports/fineweb-scale-tradeoff-figure-v2.json'


def stage():
    maps=[]
    for p in (ROOT/'reports/global-structure-maps').glob('*.json'):
        m=read(p)
        if m['dataset']=='jina-fineweb-en' and m['model']=='U2-d' and m['reference_panel']=='ref-heldout':maps.append((m['training_support_rows'],p))
    maps.sort();assert [n for n,_ in maps]==[524288,2000000,4000000]
    dr=read(ROOT/'registrations/canonical-density-contrasts-v1.json')
    dc=next(c for c in dr['comparisons'] if c['dataset']=='jina-fineweb-en' and c['label']=='U2-d 4000000 minus 2000000')
    er=read(ROOT/'registrations/diagnostic-contrast-extension-v1.json')
    ec=next(c for c in er['roster'] if c['dataset']=='jina-fineweb-en' and c['label']=='U2-d 4M minus 2M')
    inputs=dict(retrieval=str(ROOT/'reports/benchmark-support-scaling/jina-fineweb-en-U2-d.json'),
        fitted_audit=str(ROOT/'reports/fineweb-u2d-regression-audit-v1.json'),density_comparison=dc['output'],
        geometry_comparison=str(ROOT/'reports/diagnostic-contrast-extension'/f"{ec['index']:03d}.geometry.json"),
        geometry=[str(p) for _,p in maps],
        density=[str(ROOT/'reports/benchmark-density'/f'jina-fineweb-en-{n}-U2-d/ref_heldout.json') for n,_ in maps])
    deps=[v for v in inputs.values() if isinstance(v,str)]+inputs['geometry']+inputs['density']
    immutable(REG,dict(status='registered',inputs=inputs,post_outcome_diagnostic=True,
        predecessor=bind(ROOT/'registrations/fineweb-scale-tradeoff-figure-v1.json'),
        presentation_correction='Square plotting bounds keep equal data aspect and legible ticks for highly anisotropic maps. Cropped displayed mass is recomputed; the metric estimates remain identical.',
        plot='Three observed training sizes against the same heldout1M references. Keep tight recall, FFR, false-neighbor severity, density and broad ordering on separate axes. Connect observed points without a fitted scaling law.',
        coordinate_view='All1M heldout coordinates, centered at coordinatewise median and divided by p90 radial distance for each map. Square full extent and a square enclosing the central0.1%-99.9% per-axis bounds retain equal data aspect. Bin color is fraction of all1M points, not renormalized within the crop; display retained mass. No labels or protected roles.',
        uncertainty='Annotate existing paired4M-minus2M intervals. Retrieval and geometry use their declared query-family samples; density uses the separate IID-anchor interval. Fitted-query B15 is descriptive only.',
        producer=bind(Path(__file__)),registered_utc=now()))
    job('fineweb-scale-tradeoff-figure-v2',[PYTHON,'-m',MODULE+'.plot_fineweb_scale_tradeoff_v2','run'],seconds=180,
        threads=2,memory=4,disk=.04,outputs=[OUT],dependencies=[REG,*deps],priority=95)
    validate(read(ROOT/'specs/fineweb-scale-tradeoff-figure-v2.job.json'),read(ROOT/'campaign.json'))


def run():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.colors import LogNorm
    reg=read(REG);assert reg['producer']==bind(Path(__file__))
    inputs=reg['inputs'];q=read(inputs['retrieval']);f=read(inputs['fitted_audit']);d=read(inputs['density_comparison']);g=read(inputs['geometry_comparison'])
    assert q['status']==d['status']==g['status']=='complete' and f['status']=='passed'
    scales=np.asarray(q['scales']);assert scales.tolist()==[524288,2000000,4000000]
    density=[read(p) for p in inputs['density']];geometry=[read(p) for p in inputs['geometry']]
    for v in density:assert v['status']=='complete' and v['reference_count']==1000000 and v['source_radii']==density[0]['source_radii']
    means=np.asarray(q['means']);geo=np.asarray([m['views'][0]['family_summary']['mean'] for m in geometry])
    values=[means[:,0]*100,means[:,4]*100,np.asarray(q['source_excess_means']),
        np.asarray([v['density']['0.001']['spearman'] for v in density]),geo[:,0]*100,geo[:,-1]]
    changes=[q['four_million_minus_two_million'][0]*100,q['four_million_minus_two_million'][4]*100,q['source_excess_change'],
        d['primary']['estimates'][2],g['result']['paired_difference']['mean'][0]*100,g['result']['paired_difference']['mean'][-1]]
    ci=np.asarray(q['paired_ci95']);gc=np.asarray(g['result']['paired_difference']['ci95'])
    intervals=[ci[:,0]*100,ci[:,4]*100,q['source_excess_change_ci95'],d['primary']['interval95'][2],gc[:,0]*100,gc[:,-1]]
    np.testing.assert_allclose([v[-1]-v[-2] for v in values],changes,atol=1e-12,rtol=0)
    plt.rcParams.update({'svg.fonttype':'none','font.family':'DejaVu Sans'})
    fig,axes=plt.subplots(2,3,figsize=(12.5,7.6));rows=[]
    titles=['Tight source-neighbor recall (B15)','Recall at 0.1% of references (FFR)','Source-distance excess of map top15',
        'Local density ordering','Broad distance ordering','Sampled distance-rank correlation']
    units=['Recall (%)','Recall (%)','Mean excess (lower is better)','Spearman rho','Triplet agreement (%)','Mean within-query Spearman rho']
    for i,ax in enumerate(axes.flat):
        ax.plot(scales,values[i],'-o',color='#35699a',label='Independent dev queries' if i==0 else None)
        if i==0:
            fitted=np.asarray([v['fitted_means'][0] for v in f['records']])*100
            ax.plot(scales,fitted,'--s',color='#aa743c',label='Fitted queries (diagnostic)');ax.legend(fontsize=8,frameon=False,loc='upper left')
        ax.set_xscale('log',base=2);ax.set_xticks(scales,['512K','2M','4M']);ax.minorticks_off();ax.set_xlabel('Training support')
        ax.set_title(titles[i],fontsize=11);ax.set_ylabel(units[i]);ax.grid(alpha=.15);ax.spines[['top','right']].set_visible(False)
        lo,hi=intervals[i]
        unit=' pp' if i in [0,1,4] else ''
        annotation=f'4M − 2M: {changes[i]:+.3f}{unit}\nPaired 95% interval: [{lo:+.3f}, {hi:+.3f}]{unit}'
        if i==3:annotation+=' (IID anchors)'
        ax.text(.02,-.38,annotation,transform=ax.transAxes,fontsize=8,color='.25')
    for i,n in enumerate(scales):
        row=dict(training_rows=int(n),reference_rows=1000000,dev_queries=4096,
            B15=float(means[i,0]),B250=float(means[i,1]),B2000=float(means[i,2]),FFR_001pct=float(means[i,3]),FFR_01pct=float(means[i,4]),FFR_1pct=float(means[i,5]),
            fitted_query_B15=float(f['records'][i]['fitted_means'][0]),source_distance_excess=float(values[2][i]),density_spearman=float(values[3][i]),
            triplet_agreement=float(geo[i,0]),sampled_distance_spearman=float(geo[i,-1]));rows.append(row)
    fig.suptitle('Fineweb UMAP-default: 4M changes depend on the measure',fontsize=15,y=.99)
    fig.text(.07,.025,'Same heldout1M identities; separate metric samples. Retrieval:4,096 queries. Geometry:256 queries ×128 fixed pairs. Density:8,000 anchors.\n'
        'Pointwise intervals omit fit-seed and adaptive-selection uncertainty. One fit seed per scale; lines connect observations and are not a scaling-law fit.',fontsize=9,color='.3')
    fig.subplots_adjust(left=.07,right=.98,top=.89,bottom=.20,hspace=.95,wspace=.36);artifacts=[]
    for ext in ['png','svg']:
        p=ROOT/'delivery'/('fineweb-scale-tradeoff-v2.'+ext);fig.savefig(p,dpi=170,bbox_inches='tight');artifacts.append(bind(p))
    plt.close(fig)
    p=ROOT/'delivery/fineweb-scale-tradeoff-v2.csv'
    with p.open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    artifacts.append(bind(p));mapnotes=[]
    fig,axes=plt.subplots(2,3,figsize=(12.5,8.2))
    for column,(n,m) in enumerate(zip(scales,density)):
        b=m['coordinates'];assert bind(b['path'])==b;z=np.asarray(np.load(b['path']),np.float64);assert z.shape==(1000000,2)
        center=np.median(z,axis=0);radius=float(np.quantile(np.linalg.norm(z-center,axis=1),.9));assert radius>0
        z=(z-center)/radius;crop=np.quantile(z,[.001,.999],axis=0);eigen=np.linalg.eigvalsh(np.cov(z,rowvar=False,bias=True))
        note=dict(training_rows=int(n),coordinates=b,center=center.tolist(),p90_radius=radius,variance_ratio=float(eigen[0]/eigen[-1]),views=[])
        for row in range(2):
            lo,hi=(z.min(0),z.max(0)) if row==0 else crop
            midpoint=(lo+hi)/2;halfspan=float(np.max(hi-lo))/2*1.000001
            lo,hi=midpoint-halfspan,midpoint+halfspan
            hist,xe,ye=np.histogram2d(z[:,0],z[:,1],bins=160,range=[[lo[0],hi[0]],[lo[1],hi[1]]]);mass=hist.sum()/len(z)
            im=axes[row,column].pcolormesh(xe,ye,np.ma.masked_equal(hist.T/len(z),0),cmap='magma',norm=LogNorm(vmin=1e-6,vmax=.2),rasterized=True)
            ax=axes[row,column];ax.set_aspect('equal');ax.set_title(f'{["512K","2M","4M"][column]} support · {mass:.2%} displayed',fontsize=10)
            ax.set_xlabel('Centered x / p90 radius');ax.set_ylabel('Centered y / p90 radius')
            note['views'].append(dict(label='full' if row==0 else 'square_enclosing_central_99_8pct_per_axis',lower=lo.tolist(),upper=hi.tolist(),retained_mass=float(mass)))
        mapnotes.append(note)
    fig.suptitle('Fineweb: full map extent and central detail of the same1M heldout points',fontsize=14,y=.99)
    fig.text(.02,.72,'Full\nextent',fontsize=10,rotation=90,ha='center');fig.text(.02,.30,'Square around\ncentral 99.8%',fontsize=10,rotation=90,ha='center')
    fig.text(.07,.02,'Each map uses one isotropic normalization; equal axis units preserve its shape. Outliers remain in the full views.\n'
        'The cropped squares enclose the central99.8% per-axis bounds and display their actual retained mass. Bin colors show fraction of all1M references and do not renormalize away cropped mass.',fontsize=9,color='.3')
    fig.subplots_adjust(left=.09,right=.88,top=.90,bottom=.13,hspace=.45,wspace=.38)
    colorax=fig.add_axes([.92,.24,.015,.5]);fig.colorbar(im,cax=colorax,label='Fraction of all1M rows per bin')
    for ext in ['png','svg']:
        p=ROOT/'delivery'/('fineweb-coordinate-views-v2.'+ext);fig.savefig(p,dpi=170,bbox_inches='tight');artifacts.append(bind(p))
    plt.close(fig)
    flat=[v for v in inputs.values() if isinstance(v,str)]+inputs['geometry']+inputs['density']
    immutable(OUT,dict(status='complete',registration=bind(REG),inputs=[bind(p) for p in flat],artifacts=artifacts,map_views=mapnotes,
        source=bind(Path(__file__)),completed_utc=now(),protected_roles_opened=False))


if __name__=='__main__':{'stage':stage,'run':run}[sys.argv[1]]()
