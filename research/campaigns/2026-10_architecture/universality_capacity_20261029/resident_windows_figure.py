"""Bound descriptive timing figure; ranges are not confidence intervals."""
from .common import *
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def run():
    fig,axes=plt.subplots(2,2,figsize=(12,8));sources=[];data=[]
    modes=[('uncached','Uncached','#55555b'),('root_resident','Root resident','#8055a3'),('all_resident','All resident','#137e9b')]
    for col,(ds,title) in enumerate([('openalex','OpenAlex'),('monet','MONET')]):
        path=ROOT/'hierarchy'/ds/'resident-windows-v1/performance.json';p=read(path);assert p['scientific_status']=='complete';sources.append(bind(path))
        for row,count in enumerate((1,1024)):
            ax=axes[row,col]
            for offset,(mode,label,color) in zip((-.25,0,.25),modes):
                values=[next(a for a in p['warm'] if a['rows']==count and a['windows']==n and a['mode']==mode)['summary']['complete_request_seconds'] for n in (16,64)]
                mean=np.asarray([a['median']*1000 for a in values]);low=np.asarray([a['minimum']*1000 for a in values]);high=np.asarray([a['maximum']*1000 for a in values])
                ax.bar(np.arange(2)+offset,mean,width=.23,label=label,color=color,yerr=np.stack((mean-low,high-mean)),capsize=3)
                data.append(dict(dataset=ds,rows=count,mode=mode,windows=[16,64],median_ms=mean.tolist(),minimum_ms=low.tolist(),maximum_ms=high.tolist()))
            ax.set_xticks(range(2),['16 windows','64 windows']);ax.set_ylabel('Complete request time, ms');ax.set_title(title+(' · one new point' if count==1 else ' · 1,024 new points'))
            ax.spines[['top','right']].set_visible(False);ax.grid(axis='y',alpha=.15);ax.set_axisbelow(True)
    handles,labels=axes[0,0].get_legend_handles_labels();fig.legend(handles,labels,loc='upper center',bbox_to_anchor=(.5,.935),ncol=3,frameon=False)
    fig.suptitle('Observed insertion cost for exactly unchanged window maps',fontsize=15,y=.985)
    fig.subplots_adjust(top=.84,bottom=.18,left=.08,right=.98,hspace=.35,wspace=.28)
    fig.text(.08,.10,'Bars: median of three ordered observations; whiskers: observed min/max, not uncertainty intervals or production tails.',fontsize=9)
    fig.text(.08,.065,'Includes source loading/PCA, root, routing and native insertion. Excludes encoder, coordinate index, network and rendering.',fontsize=9)
    fig.text(.08,.03,'Root payload 0.188 GiB; root plus both layouts 1.694 GiB. Both layouts/all caches stay resident in every timing arm.',fontsize=9)
    path=DOCS/'figures/resident-windows-v1';svg=path.with_suffix('.svg');png=path.with_suffix('.png');assert not svg.exists() and not png.exists()
    fig.savefig(svg);fig.savefig(png,dpi=140);plt.close(fig)
    immutable(path.with_suffix('.sources.json'),dict(created_utc=now(),renderer=bind(__file__),sources=sources,figure=bind(svg),preview=bind(png),plot_data=data));print(str(png))


if __name__=='__main__':run()
