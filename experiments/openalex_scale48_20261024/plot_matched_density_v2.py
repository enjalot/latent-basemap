"""Matched-anchor radius anddensity diagnostics across the reference ladder."""
from .common import *
import csv
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import NullFormatter


def run():
    path=ROOT/'reports/nested-density-matched-anchors-v1.json';r=read(path)
    assert r['status']=='complete' and r['identical_original_owner_bounds']
    primary=next(x for x in r['results'] if x['epsilon']==.001)
    assert primary['status']=='complete' and primary['eligible']==1024
    counts=np.asarray(r['counts'])/1e6;rho=np.asarray(primary['spearman'])
    arms=r['arms'];labels=['Cold 1,000','Cold + occupancy'];colors=['#37699a','#23856c']
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,
        'svg.fonttype':'none','font.family':'DejaVu Sans'})
    fig,axes=plt.subplots(2,2,figsize=(12.5,8.6));rows=[]
    ax=axes[0,0]
    for i,arm in enumerate(arms):
        ci=np.asarray([x['interval95'] for x in primary['pointwise_anchor_bootstrap'][i]])
        ax.plot(counts,rho[i],marker='o',color=colors[i],label=labels[i])
        ax.fill_between(counts,ci[:,0],ci[:,1],color=colors[i],alpha=.12)
        radii=np.asarray(r['map_radius_quantiles'][arm])[:,2]
        for j,n in enumerate(r['counts']):
            rows.append(dict(reference_count=n,arm=arm,spearman=rho[i,j],
                anchor_resampling_low=ci[j,0],anchor_resampling_high=ci[j,1],
                median_map_radius=radii[j],median_map_radius_relative_to1m=radii[j]/radii[0],
                median_source_radius=r['source_radius_quantiles'][j][2]))
    ax.set_title('Density rank agreement changes little');ax.set_ylabel('Spearman correlation');ax.set_ylim(.3,.51)
    ax.legend(frameon=False,loc='upper right',fontsize=9)
    ax=axes[0,1]
    source=np.asarray(r['source_radius_quantiles'])[:,2]
    ax.plot(counts,source/source[0],color='#ad6d2b',marker='s',label='Source space')
    for i,arm in enumerate(arms):
        radii=np.asarray(r['map_radius_quantiles'][arm])[:,2]
        ax.plot(counts,radii/radii[0],color=colors[i],marker='o',label=labels[i])
    ax.plot(counts,counts**-.5,color='.5',ls='--',label='N⁻¹ᐟ² reference')
    ax.set_yscale('log');ax.set_ylim(.2,1.18);ax.set_yticks([.25,.5,1],['0.25','0.5','1.0'])
    ax.yaxis.set_minor_formatter(NullFormatter())
    ax.set_title('Map radii shrink faster than source radii');ax.set_ylabel('Median mean-15 radius / its 1M value')
    ax.legend(frameon=False,fontsize=9,loc='lower left')
    ax=axes[1,0]
    distributions=[r['source_radius_exponents'],*[r['map_radius_exponents'][arm] for arm in arms]]
    for i,(d,color) in enumerate(zip(distributions,['#ad6d2b',*colors])):
        q=np.asarray(d['quantiles']);assert d['positive_at_every_scale']==1024
        ax.plot([q[0],q[4]],[i,i],color=color,lw=1,alpha=.35)
        ax.plot([q[1],q[3]],[i,i],color=color,lw=7,solid_capstyle='round')
        ax.scatter(q[2],i,color='white',edgecolor=color,s=48,zorder=3)
    ax.axvline(0,color='.7',lw=.8);ax.axvline(-.5,color='.5',lw=.8,ls='--')
    ax.set_yticks([0,1,2],['Source space',*labels]);ax.set_ylim(2.5,-.7)
    ax.set_xlabel('Per-anchor log-radius slope versus log N')
    ax.set_title('Individual radius changes vary widely')
    ax.text(.01,.02,'Thick: 5th–95th percentiles; circle: median; thin: full range.\nDescriptive four-map slopes, not intrinsic dimensions.',transform=ax.transAxes,fontsize=8,color='.35')
    ax=axes[1,1]
    change=np.asarray(primary['occupancy_minus_cold'])[0]
    ci=np.asarray([x['interval95'] for x in primary['occupancy_minus_cold_bootstrap'][0]])
    ax.errorbar(counts,change,yerr=np.stack([change-ci[:,0],ci[:,1]-change]),color=colors[1],fmt='o-',capsize=4)
    ax.axhline(0,color='.5',lw=.8);ax.set_title('No resolved density gain from occupancy')
    ax.set_ylabel('Occupancy minus cold Spearman')
    for ax in [axes[0,0],axes[0,1],axes[1,1]]:
        ax.set_xscale('log',base=2);ax.set_xticks([1,2,4,8],['1M','2M','4M','8M']);ax.set_xlim(.85,9.4)
        ax.set_xlabel('Fitted reference count');ax.grid(alpha=.15)
    axes[1,0].grid(axis='x',alpha=.15)
    fig.suptitle('Following the same points as the reference map grows',fontsize=15,y=.99)
    fig.text(.07,.03,'1,024 uniformly sampled points from the first 1M prefix, followed through all four maps; fixed 2M support and original owner bounds.\nShading and error bars are conditional IID-anchor resampling sensitivity (2,000 draws), not seed or whole-population confidence intervals.\nAll 1,024 anchors pass the common source-radius > 0.001 mask. Whole-universe density-v3 is reported separately.',fontsize=9,color='.3')
    fig.subplots_adjust(left=.11,right=.98,bottom=.18,top=.91,wspace=.3,hspace=.48)
    out=ROOT/'delivery';artifacts=[]
    for ext in ['png','svg']:
        p=out/('matched-reference-density-scaling-v2.'+ext);fig.savefig(p,dpi=170,bbox_inches='tight',pad_inches=.15);artifacts.append(bind(p))
    plt.close(fig)
    cp=out/'matched-reference-density-scaling-v2.csv'
    with cp.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    artifacts.append(bind(cp))
    write(ROOT/'reports/matched-reference-density-figure-v2.json',dict(status='complete',input=bind(path),
        artifacts=artifacts,source=bind(Path(__file__)),completed_utc=now()))


if __name__=='__main__':run()
