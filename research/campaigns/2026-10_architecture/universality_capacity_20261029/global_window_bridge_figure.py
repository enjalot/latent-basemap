"""Standalone H45 visibility decomposition; paired intervals, no cost matching."""
from .common import *
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def run():
    fig,axes=plt.subplots(2,2,figsize=(12,8),layout='constrained');bindings=[];data=[]
    roster=[(f'native_{n}_minus_global',f'{n} windows: total','#305e82') for n in (16,64)]
    roster=[(name,label,color) for n in (16,64) for name,label,color in [(f'native_{n}_minus_global',f'{n}: native minus global','#305e82'),(f'visibility_{n}',f'{n}: visibility restriction','#bd6d45'),(f'local_geometry_bundle_{n}',f'{n}: local map bundle','#4e886f')]]
    for row,(ds,title) in enumerate([('openalex','OpenAlex'),('monet','MONET')]):
        p=ROOT/'hierarchy'/ds/'global-window-bridge-v1/contrasts.json';bindings.append(bind(p));v=read(p)
        for col,metric in enumerate((0,2)):
            ax=axes[row,col]
            for j,(name,label,color) in enumerate(roster):
                g=next(c for c in v['comparisons'] if c['name']==name)['groups']['all'];m=100*g['mean'][metric];lo,hi=100*np.array(g['ci95_percentile'][metric]);ax.errorbar(m,j,xerr=[[m-lo],[hi-m]],fmt='o',color=color,capsize=3)
                data.append(dict(dataset=ds,comparison=name,metric=metric,mean_pp=m,ci95_pp=[lo,hi]))
            ax.axvline(0,color='#777',lw=.8);ax.axhline(2.5,color='#ddd',lw=.8)
            ax.set_yticks(range(6),[x[1] for x in roster]);ax.invert_yaxis();ax.set_xlabel('Paired recovery change (percentage points)');ax.set_title(title+' · '+('B15' if metric==0 else 'B2000'));ax.grid(axis='x',alpha=.15)
    fig.suptitle('Boundary exclusion accounts for most broad-recovery loss at one million points',fontsize=14)
    fig.supxlabel('Same queries, source targets and reference identities. Total = visibility + local map bundle per query.\nIntervals condition on fixed exposed families. The local bundle changes fitting, support, geometry and insertion; computation is not matched.',fontsize=9)
    out=DOCS/'figures';svg=out/'global-window-bridge-v1.svg';png=out/'global-window-bridge-v1.png';assert not svg.exists() and not png.exists()
    fig.savefig(svg);fig.savefig(png,dpi=150);plt.close(fig)
    immutable(out/'global-window-bridge-v1.sources.json',dict(renderer=bind(__file__),sources=bindings,plot_data=data,figure=bind(svg),preview=bind(png),created_utc=now()))
    immutable(ROOT/'accounting/global-window-bridge-figure-v1.json',dict(category='preparation',card='U6',cpu_seconds=20.,gpu_stage_seconds=0.,created_utc=now(),scope='Standalone matched global/window visibility and local-map decomposition figure.'))
    print(png)


if __name__=='__main__':run()
