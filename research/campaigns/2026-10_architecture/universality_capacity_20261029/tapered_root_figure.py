"""Bound figure for completed H48 quality, movement and request costs."""
from .common import *
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def run():
    files=[];data=[];fig,axes=plt.subplots(2,2,figsize=(13,9.3));colors={16:'#8557a8',64:'#167d9a'}
    owner=[];timing=[]
    for column,(ds,title) in enumerate([('openalex','OpenAlex'),('monet','MONET')]):
        out=ROOT/'hierarchy'/ds/'tapered-root-bulk-v1';cp=out/'contrasts.json';mp=out/'movement.json';pp=out/'performance.json'
        files += [bind(cp),bind(mp),bind(pp)];c=read(cp);m=read(mp);p=read(pp);ax=axes[0,column]
        for entry in c['comparisons']:
            n=entry['windows'];g=entry['groups']['all'];mean=100*np.asarray(g['mean'][:3]);ci=100*np.asarray(g['ci95_percentile'][:3]);y=np.arange(3)+(0.13 if n==16 else -.13)
            ax.errorbar(mean,y,xerr=np.stack([mean-ci[:,0],ci[:,1]-mean]),fmt='o',color=colors[n],capsize=3,label=f'{n} windows')
            data.append(dict(dataset=ds,windows=n,recall_delta_pp=mean.tolist(),ci95_pp=ci.tolist()))
        ax.set_yticks(range(3),['B15','B250','B2000']);ax.invert_yaxis();ax.axvline(0,color='#777',lw=.8);ax.set_xlim(-1.6,4.6)
        ax.set_title(title+' — repaired minus original');ax.set_xlabel('Recovery change, percentage points [95% family interval]');ax.grid(axis='x',alpha=.18);ax.legend(loc='lower right',fontsize=9)
        for entry in m['records']:
            owner.append(dict(label=title+f' / {entry["windows"]}',query=100*entry['mean_intervals']['mean'][0],reference=100*entry['reference_owner_change_fraction']))
        for n in (16,64):
            pairs={x['taper']:1000*x['summary']['complete_request_seconds']['median'] for x in p['warm'] if x['windows']==n and x['rows']==1024}
            timing.append(dict(label=title+f' / {n}',original=pairs[False],taper=pairs[True]))
    ax=axes[1,0];y=np.arange(4)
    ax.barh(y-.16,[x['query'] for x in owner],height=.29,color='#8557a8',label='1,024 query families')
    ax.barh(y+.16,[x['reference'] for x in owner],height=.29,color='#167d9a',label='1M references')
    ax.set_yticks(y,[x['label'] for x in owner]);ax.invert_yaxis();ax.set_xlim(0,32);ax.set_xlabel('Points changing window, %');ax.set_title('A version change moves routing');ax.legend(fontsize=9,loc='lower right');ax.grid(axis='x',alpha=.18)
    ax=axes[1,1]
    ax.barh(y-.16,[x['original'] for x in timing],height=.29,color='#aaa',label='Original rule')
    ax.barh(y+.16,[x['taper'] for x in timing],height=.29,color='#167d9a',label='Cutoff taper')
    ax.set_yticks(y,[x['label'] for x in timing]);ax.invert_yaxis();ax.set_xlabel('Warm whole 1,024-point request median, ms');ax.set_title('Source/PCA + overview + routing + local insertion');ax.legend(fontsize=9,loc='lower right');ax.grid(axis='x',alpha=.18)
    for ax in axes.flat:ax.spines[['top','right']].set_visible(False)
    fig.suptitle('A fixed overview repair: quality, ownership and request cost',fontsize=15,y=.985)
    fig.subplots_adjust(left=.10,right=.98,bottom=.14,top=.92,hspace=.42,wspace=.29)
    fig.text(.10,.075,'Same 1M references and 1,024 exposed query families. Fits stay fixed; each map version preserves existing coordinates under arrivals.',fontsize=9)
    fig.text(.10,.05,'No cell establishes the original zero-B15 noninferiority guard. Finite root jumps are suppressed; learned-head seams remain a separate question.',fontsize=9)
    fig.text(.10,.025,'Timing: three alternating observations on this host; no encoder, coordinate index, rendering, network or production-tail claim.',fontsize=9)
    target=DOCS/'figures/tapered-root-bulk-v1';svg=target.with_suffix('.svg');png=target.with_suffix('.png')
    assert not svg.exists() and not png.exists();fig.savefig(svg);fig.savefig(png,dpi=140);plt.close(fig)
    immutable(target.with_suffix('.sources.json'),dict(created_utc=now(),renderer=bind(__file__),sources=files,figure=bind(svg),preview=bind(png),plot_data=dict(quality=data,owner_changes=owner,timing=timing)))
    print(str(png))


if __name__=='__main__':run()
