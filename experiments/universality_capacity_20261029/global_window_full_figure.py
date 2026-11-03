"""Bound H50 absolute population trajectories, including uncertainty."""
from .common import *
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def run():
    fig,axes=plt.subplots(2,2,figsize=(12.5,8));sources=[];data=[];colors={'global':'#343434','native16':'#8557a8','native64':'#167d9a'}
    names={'global':'Global3D','native16':'Native16','native64':'Native64'}
    for col,(ds,title) in enumerate([('openalex','OpenAlex'),('monet','MONET')]):
        p=ROOT/'hierarchy'/ds/'global-window-full-v1/contrasts.json';v=read(p);sources.append(bind(p));pop=v['populations']
        for model in ('global','native16','native64'):
            points=[]
            for row in v['profiles']:
                b=row['profiles'][model];r=read(checked(b));sources.append(b);g=r['readouts']['current'] if model=='global' else r['groups']['all'];points.append(g['recall_uncertainty'])
            for row,metric in enumerate((0,2)):
                mean=100*np.asarray([x['mean'][metric] for x in points]);ci=100*np.asarray([x['ci95_percentile'][metric] for x in points]);ax=axes[row,col]
                ax.errorbar(pop,mean,yerr=np.stack([mean-ci[:,0],ci[:,1]-mean]),fmt='o-',capsize=4,color=colors[model],label=names[model],lw=1.8)
                data.append(dict(dataset=ds,model=model,metric=metric,populations=pop,mean_percent=mean.tolist(),ci95_percent=ci.tolist()))
        for row,budget in enumerate(('B15','B2000')):
            ax=axes[row,col];ax.set_xscale('log');ax.set_xticks(pop,[f'{n/1e6:.2f}M' for n in pop]);ax.minorticks_off();ax.set_xlim(pop[0]/1.08,pop[1]*1.08)
            ax.set_ylabel(budget+' source-neighbor recovery, %');ax.set_xlabel('Clean unseen reference population');ax.grid(alpha=.18);ax.spines[['top','right']].set_visible(False)
            ax.set_ylim(bottom=0)
        axes[0,col].set_title(title)
    handles,labels=axes[0,0].get_legend_handles_labels();fig.legend(handles,labels,loc='upper center',bbox_to_anchor=(.5,.935),ncol=3,frameon=False)
    fig.suptitle('Frozen maps retain different advantages as unseen populations grow',fontsize=14,y=.985)
    fig.subplots_adjust(top=.85,bottom=.15,left=.08,right=.98,hspace=.34,wspace=.25)
    fig.text(.08,.065,'Same 1,024 exposed query families; exact shared CPU-FP64 source targets within each population. Error bars: conditional95% family intervals.',fontsize=9)
    fig.text(.08,.035,'All fits and overlapping coordinates stay fixed. Source targets change with population; these trajectories are not a pure competition effect.',fontsize=9)
    target=DOCS/'figures/global-window-full-v1';svg=target.with_suffix('.svg');png=target.with_suffix('.png');assert not svg.exists() and not png.exists()
    fig.savefig(svg);fig.savefig(png,dpi=140);plt.close(fig)
    immutable(target.with_suffix('.sources.json'),dict(created_utc=now(),renderer=bind(__file__),sources=sources,figure=bind(svg),preview=bind(png),plot_data=data));print(str(png))


if __name__=='__main__':run()
