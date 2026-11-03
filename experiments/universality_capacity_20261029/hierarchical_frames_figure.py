"""Presentation of H29's joint parent, sibling and overview movement profile."""
from .common import *
import numpy as np
import resource,time


def run():
    start=time.monotonic();usage=resource.getrusage(resource.RUSAGE_SELF)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'svg.fonttype':'none'})
    fig,axes=plt.subplots(1,2,figsize=(11.6,5.1),sharey=True);sources=[]
    for ax,ds,title in zip(axes,('openalex','monet'),('OpenAlex','MONET')):
        p=ROOT/'hierarchy'/ds/'parent-frames-v1/frames.json';v=read(p);assert v['scientific_status']=='complete';sources.append(bind(p))
        groups=[v['baseline_groups']['all']['mean_intervals'],*[a['groups']['all']['mean_intervals'] for a in v['arms']]]
        for j,color,label in [(0,'#386da3','Parent / child'),(1,'#777777','Overview / child'),(2,'#b66135','Fine siblings')]:
            mean=np.array([g['mean'][j] for g in groups]);ci=np.array([g['ci95_percentile'][j] for g in groups])
            ax.errorbar(np.arange(3),mean,yerr=np.stack([mean-ci[:,0],ci[:,1]-mean]),color=color,marker='o',capsize=4,label=label,lw=1.8)
        ax.set_title(title,fontweight='bold');ax.set_xticks(np.arange(3),['Existing\noverview frame','Parent\nrigid frame','Parent\nsimilarity frame']);ax.set_xlim(-.2,2.2);ax.grid(axis='y',alpha=.2)
    axes[0].set_ylabel('Mean same-point discrepancy (overview RMS)');axes[0].set_ylim(0,.37)
    handles,labels=axes[0].get_legend_handles_labels();fig.legend(handles,labels,ncol=3,loc='upper center',bbox_to_anchor=(.5,.91),frameon=False)
    fig.suptitle('Better agreement with the 3D parent comes with an overview tradeoff',x=.075,y=.99,ha='left',fontsize=14,fontweight='bold')
    fig.text(.075,.035,'Frames use only training correspondences. Rigid alignment keeps internal distances; raw retrieval stays unchanged.\nConditional 95% intervals, 1,024 exposed families. Sibling pairs stay within parents; no continuous-seam guarantee.',fontsize=9,color='#444444')
    fig.subplots_adjust(left=.09,right=.98,bottom=.22,top=.78,wspace=.13)
    folder=DOCS/'figures';folder.mkdir(exist_ok=True);outputs=[]
    for ext in ('svg','png'):
        p=folder/('parent-frames.'+ext);fig.savefig(p,dpi=170,facecolor='white');outputs.append(bind(p))
    plt.close(fig);p=folder/'parent-frames.sources.json';write(p,dict(status='complete',revision=1,sources=sources,figure_source=bind(__file__),outputs=outputs,scope='AlreadyregisteredH29 profiles; allthreejointmovementmeasures, no new gates or outcomes.',created_utc=now()))
    u=resource.getrusage(resource.RUSAGE_SELF);immutable(ROOT/'accounting/parent-frames-figure-v1.json',dict(card='U8',category='preparation',cpu_seconds=max(10.,u.ru_utime+u.ru_stime-usage.ru_utime-usage.ru_stime+1),gpu_stage_seconds=0.,scope='H29figure fromcompletedimmutableprofiles.',elapsed_seconds=time.monotonic()-start,created_utc=now()))
    print(json.dumps(dict(outputs=outputs,source_receipt=bind(p)),indent=2))


if __name__=='__main__':run()
