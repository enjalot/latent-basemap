"""Present H30's two boundary classes together."""
from .common import *
import numpy as np
import resource,time


def run():
    started=time.monotonic();usage=resource.getrusage(resource.RUSAGE_SELF)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'svg.fonttype':'none'})
    fig,axes=plt.subplots(1,2,figsize=(11.6,5.1),sharey=True);sources=[]
    for ax,ds,title in zip(axes,('openalex','monet'),('OpenAlex','MONET')):
        p=ROOT/'hierarchy'/ds/'cross-parent-seams-family-v2/seams.json';v=read(p);assert v['scientific_status']=='complete';sources.append(bind(p))
        for c,color,label in zip(v['adjacency_classes'],('#3479a8','#b95e38'),('Within parent','Across parents')):
            groups=[a['groups']['all']['mean_intervals'] for a in c['arms']]
            mean=np.array([g['mean'][0] for g in groups]);ci=np.array([g['ci95_percentile'][0] for g in groups])
            ax.errorbar(np.arange(3),mean,yerr=np.stack([mean-ci[:,0],ci[:,1]-mean]),color=color,marker='o',capsize=4,lw=1.8,label=label)
            if c['kind']=='cross_parent':
                ax.axhline(groups[0]['mean'][1],color='#888888',ls='--',lw=1,label='Parent discrepancy')
                ax.text(.03,.94,f"Cross-parent eligibility: {c['eligible_queries']}/1,024",transform=ax.transAxes,fontsize=9,color='#555555')
        ax.set_title(title,fontweight='bold');ax.set_xticks(np.arange(3),['Existing\noverview frame','Parent\nrigid frame','Parent\nsimilarity frame']);ax.set_xlim(-.2,2.2);ax.grid(axis='y',alpha=.2)
    axes[0].set_ylabel('Mean same-point discrepancy (overview RMS)');axes[0].set_ylim(0,.66)
    handles,labels=axes[0].get_legend_handles_labels();fig.legend(handles,labels,ncol=3,loc='upper center',bbox_to_anchor=(.5,.91),frameon=False)
    fig.suptitle('Parent alignment reduces local seams and exposes parent boundaries',x=.075,y=.99,ha='left',fontsize=14,fontweight='bold')
    fig.text(.075,.035,'Nearest shared-face neighbor per class, chosen from fixed overview geometry. Owner coordinates and retrieval stay exact.\nCorrected family labels; conditional 95% intervals; counterfactual same-point views, not continuous navigation paths.',fontsize=9,color='#444444')
    fig.subplots_adjust(left=.09,right=.98,bottom=.22,top=.78,wspace=.13)
    folder=DOCS/'figures';outputs=[]
    for ext in ('svg','png'):
        p=folder/('cross-parent-seams-family-v2.'+ext);fig.savefig(p,dpi=170,facecolor='white');outputs.append(bind(p))
    plt.close(fig);p=folder/'cross-parent-seams-family-v2.sources.json';write(p,dict(status='complete',revision=2,sources=sources,figure_source=bind(__file__),outputs=outputs,scope='Completed H30 paired-view profiles; absolute intervals do not replace paired-change intervals.',created_utc=now()))
    u=resource.getrusage(resource.RUSAGE_SELF);immutable(ROOT/'accounting/cross-parent-seams-figure-v2.json',dict(card='U8',category='preparation',cpu_seconds=max(10.,u.ru_utime+u.ru_stime-usage.ru_utime-usage.ru_stime+1),gpu_stage_seconds=0.,scope='H30 figure from completed profiles',elapsed_seconds=time.monotonic()-started,created_utc=now()))
    print(json.dumps(dict(outputs=outputs,source_receipt=bind(p)),indent=2))


if __name__=='__main__':run()
