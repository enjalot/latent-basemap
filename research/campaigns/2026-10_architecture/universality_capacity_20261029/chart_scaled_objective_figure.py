"""Standalone H43 loss-scale comparison, with conditional family intervals."""
from .common import *
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def run():
    fig,axes=plt.subplots(2,3,figsize=(12,7.7),layout='constrained');bindings=[];data=[]
    colors=['#b35e49','#327b83']
    for row,(ds,title) in enumerate([('openalex','OpenAlex'),('monet','MONET')]):
        folders=[ROOT/'hierarchy'/ds/'chart-neighbor-objective-v1',ROOT/'hierarchy'/ds/'chart-scaled-objective-v1']
        values=[]
        for folder in folders:
            p=folder/'contrasts.json';bindings.append(bind(p));values.append(read(p))
        for col,metric in enumerate((0,2)):
            ax=axes[row,col]
            for j,v in enumerate(values):
                c=next(c for c in v['comparisons'] if c['name'].endswith('_minus_baseline'));g=c['groups']['all'];m=100*g['mean'][metric];lo,hi=100*np.array(g['ci95_percentile'][metric])
                ax.errorbar(j,m,yerr=[[m-lo],[hi-m]],fmt='o',color=colors[j],capsize=4)
                data.append(dict(dataset=ds,comparison=c['name'],metric=metric,mean_pp=m,ci95_pp=[lo,hi]))
            ax.axhline(0,color='#777',lw=.8)
            ax.axhline(.5 if metric==0 else -.5,color='#999',ls=':',lw=1)
            ax.set_xticks([0,1],['Original\n0.01 weight','Training\ncalibrated']);ax.set_xlim(-.5,1.5);ax.set_ylabel('Recovery change vs H25 (percentage points)')
            ax.set_title(title+' · '+('B15' if metric==0 else 'B2000'));ax.grid(axis='y',alpha=.15)
        ax=axes[row,2]
        diagnostics=[values[1]['query_diagnostics'][0],values[0]['query_diagnostics'][1],values[1]['query_diagnostics'][1]]
        for j,v in enumerate(diagnostics):
            g=v['groups']['all'];m=g['mean'][0];lo,hi=g['ci95_percentile'][0]
            ax.errorbar(j,m,yerr=[[m-lo],[hi-m]],fmt='o',color=['#606b75',*colors][j],capsize=4)
        ax.set_yscale('log');ax.set_xticks([0,1,2],['H25\ncoordinate only','Original\n0.01 weight','Training\ncalibrated']);ax.set_xlim(-.5,2.5)
        ax.set_ylabel('Unseen normalized coordinate MSE');ax.set_title(title+' · coordinate error');ax.grid(axis='y',alpha=.15)
    fig.suptitle('Calibrating the ordering loss recovers damage but does not improve the baseline',fontsize=14)
    fig.supxlabel('Error bars: 95% conditional family intervals on fixed exposed fits. Dotted lines: registered +0.5pp B15 and −0.5pp B2000 margins.\nH43 changes only the H41 coefficient; comparison with H25 includes additional pair inputs and compute.',fontsize=9)
    out=DOCS/'figures';svg=out/'chart-scaled-objective-v1.svg';png=out/'chart-scaled-objective-v1.png';assert not svg.exists() and not png.exists()
    fig.savefig(svg);fig.savefig(png,dpi=150);plt.close(fig)
    immutable(out/'chart-scaled-objective-v1.sources.json',dict(renderer=bind(__file__),sources=bindings,plot_data=data,figure=bind(svg),preview=bind(png),created_utc=now()))
    immutable(ROOT/'accounting/chart-scaled-objective-figure-v1.json',dict(category='preparation',card='U4',cpu_seconds=20.,gpu_stage_seconds=0.,created_utc=now(),scope='Standalone source-quality and coordinate-error loss-scale figure.'))
    print(png)


if __name__=='__main__':run()
