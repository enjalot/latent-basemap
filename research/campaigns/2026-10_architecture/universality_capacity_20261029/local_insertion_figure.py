"""Unbound H31/H32 figure: unseen quality and fitted-point compatibility."""
from .common import *
import numpy as np
import resource,time


def run():
    start=time.monotonic();usage=resource.getrusage(resource.RUSAGE_SELF)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'svg.fonttype':'none'})
    fig,axes=plt.subplots(2,2,figsize=(11.6,8.1));sources=[]
    for column,(ds,title) in enumerate([('openalex','OpenAlex'),('monet','MONET')]):
        out=ROOT/'hierarchy'/ds/'local-affine-v2';p=out/'contrasts.json';v=read(p);sources.append(bind(p))
        ax=axes[0,column]
        for comparison,color,offset,label in [('affine_minus_bary','#bb633d',-.06,'Affine minus barycentric'),('affine_minus_attraction','#536aa0',.06,'Affine minus attraction')]:
            c=next(c for c in v['comparisons'] if c['population']=='4000000' and c['name']==comparison);g=c['groups']['all']
            m=100*np.array(g['mean'][:3]);ci=100*np.array(g['ci95_percentile'][:3])
            ax.errorbar(np.arange(3)+offset,m,yerr=np.stack([m-ci[:,0],ci[:,1]-m]),color=color,marker='o',capsize=4,label=label,lw=1.7)
        ax.axhline(0,color='#777777',lw=1);ax.set_title(title,fontweight='bold');ax.set_xticks(range(3),['B15','B250','B2000']);ax.grid(axis='y',alpha=.2)
        ax.set_ylim(-12,1);ax.set_ylabel('Recovery change (percentage points)' if column==0 else '')
        out=ROOT/'hierarchy'/ds/'fitted-roundtrip-evaluation-v2';ax=axes[1,column]
        for method,color in [('fitted','#444444'),('bary','#ba903d'),('attraction','#388475'),('affine','#bb633d')]:
            p=out/f'd3_{method}.json';v=read(p);sources.append(bind(p));g=v['groups']['all']['recall_uncertainty']
            x=['fitted','bary','attraction','affine'].index(method);m=100*g['mean'][0];lo,hi=100*np.array(g['ci95_percentile'][0])
            ax.errorbar([x],[m],yerr=[[m-lo],[hi-m]],marker='o',markersize=7,capsize=4,color=color,lw=1.7)
        ax.set_xticks(range(4),['Fitted','Barycentric','Attraction','Affine']);ax.set_xlim(-.35,3.35);ax.set_ylim(0,32);ax.grid(axis='y',alpha=.2)
        ax.set_ylabel('B15 recovery (%)' if column==0 else '')
    handles,labels=axes[0,0].get_legend_handles_labels();fig.legend(handles,labels,ncol=2,loc='upper center',bbox_to_anchor=(.52,.91),frameon=False)
    fig.suptitle('Better source reconstruction does not guarantee a better chart position',x=.075,y=.985,ha='left',fontsize=14,fontweight='bold')
    fig.text(.075,.925,'Unseen queries and four million inserted references: matched 3D insertion rules',fontsize=11,fontweight='bold')
    fig.text(.075,.485,'Training-only diagnostic: self-excluded 3D queries against identical fitted references',fontsize=11,fontweight='bold')
    fig.text(.075,.035,'Top: paired 95% intervals on 1,024 exposed families. Bottom: absolute intervals on 512 fixed training probes, 32 per window.\nTraining probes influenced the native fit; the bottom row does not estimate an unseen generalization gap. Both rows retain full source-target mass.',fontsize=9,color='#444444')
    fig.subplots_adjust(left=.09,right=.98,bottom=.15,top=.81,hspace=.65,wspace=.2)
    folder=DOCS/'figures';outputs=[]
    for ext in ('svg','png'):
        p=folder/('local-insertion-compatibility.'+ext);fig.savefig(p,dpi=170,facecolor='white');outputs.append(bind(p))
    plt.close(fig);p=folder/'local-insertion-compatibility.sources.json'
    write(p,dict(status='complete',revision=1,sources=sources,figure_source=bind(__file__),outputs=outputs,
        scope='Completed H31 unseen insertion and H32 training-only compatibility; separate populations and estimands, no cross-row causal comparison.',created_utc=now()))
    u=resource.getrusage(resource.RUSAGE_SELF)
    immutable(ROOT/'accounting/local-insertion-figure-v1.json',dict(card='U4',category='preparation',cpu_seconds=max(10.,u.ru_utime+u.ru_stime-usage.ru_utime-usage.ru_stime+1),gpu_stage_seconds=0.,
        scope='H31/H32 figure from completed profiles',elapsed_seconds=time.monotonic()-start,created_utc=now()))
    print(json.dumps(dict(outputs=outputs,source_receipt=bind(p)),indent=2))


if __name__=='__main__':run()
