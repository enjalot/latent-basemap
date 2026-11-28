"""Presentation only: retain fixed and proportional budgets in H27's figure."""
from .common import *
import numpy as np
import resource
import time


def run():
    start=time.monotonic();usage=resource.getrusage(resource.RUSAGE_SELF)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    sources=[];results={}
    for ds in ('openalex','monet'):
        p=ROOT/'hierarchy'/ds/'finer-full-population-v1/contrasts.json';v=read(p)
        assert v['scientific_status']=='complete';sources.append(bind(p));results[ds]={x['name']:x for x in v['comparisons']}
    names=['B15','B250','B2000','Budget 0.01%','Budget 0.1%','Budget 1%','Coverage'];ix=[0,1,2,3,4,5,12]
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'svg.fonttype':'none'})
    fig,axes=plt.subplots(1,2,figsize=(11.8,5.4),sharey=True)
    for ax,ds,title in zip(axes,('openalex','monet'),('OpenAlex: 6.28M full','MONET: 69.72M full')):
        for key,offset,color,label in [('partition_small',-.13,'#8b6d47','4M references'),('partition_current',.13,'#276b8b','Full clean population')]:
            g=results[ds][key]['groups']['all'];mean=np.asarray(g['mean'])[ix]*100;ci=np.asarray(g['ci95_percentile'])[ix]*100
            ax.errorbar(mean,np.arange(len(ix))+offset,xerr=np.stack([mean-ci[:,0],ci[:,1]-mean]),fmt='o',markersize=5,capsize=3,color=color,label=label)
        ax.axvline(0,color='#707070',lw=.8)
        ax.set_title(title,pad=12,fontweight='bold');ax.grid(axis='x',alpha=.2)
        ax.set_xlabel('64 minus 16 windows (percentage points)')
        ax.set_yticks(np.arange(len(ix)),names)
        ax.tick_params(axis='y',labelleft=True)
    axes[0].invert_yaxis()
    handles,labels=axes[0].get_legend_handles_labels();fig.legend(handles,labels,ncol=2,loc='upper center',bbox_to_anchor=(.5,.92),frameon=False)
    fig.suptitle('Finer windows: fixed-budget crowding and coverage remain distinct',x=.08,y=.99,ha='left',fontsize=14,fontweight='bold')
    fig.text(.08,.045,'Native 3D, 262k support, fixed 2D overview. Bars: conditional 95% family intervals; 1,024 exposed families.\nEach population uses its full-source denominator. No refit or coordinate changes when the population grows.',fontsize=9,color='#444444')
    fig.subplots_adjust(left=.13,right=.97,bottom=.21,top=.81,wspace=.42)
    folder=DOCS/'figures';folder.mkdir(exist_ok=True)
    paths=[]
    for suffix in ('svg','png'):
        p=folder/('finer-full-population.'+suffix);fig.savefig(p,dpi=170,facecolor='white');paths.append(bind(p))
    plt.close(fig)
    p=folder/'finer-full-population.sources.json'
    write(p,dict(status='complete',revision=2,sources=sources,figure_source=bind(__file__),outputs=paths,
        scope='Presentation of alreadyregisteredpartition contrasts; no new numericalhypothesis or gate. Fixedandproportionalbudgets retained, no cross-dataset matchedgrowth claim.',created_utc=now()))
    u=resource.getrusage(resource.RUSAGE_SELF)
    immutable(ROOT/'accounting/finer-full-population-figure-v2.json',dict(card='U8',category='preparation',cpu_seconds=max(10.,u.ru_utime+u.ru_stime-usage.ru_utime-usage.ru_stime+1),gpu_stage_seconds=0.,scope='H27figure rendering fromalreadycompletedcontrasts; no new scientificcalculation.',elapsed_seconds=time.monotonic()-start,created_utc=now()))
    print(json.dumps(dict(outputs=paths,source_receipt=bind(p)),indent=2))


if __name__=='__main__':run()
