"""One-time H37 source-quality and teacher-radius tradeoff figure."""
from .common import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def run():
    stem=DOCS/'figures/chart-resolution-depth-v1'
    assert not stem.with_suffix('.sources.json').exists()
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'svg.fonttype':'none'})
    fig,axes=plt.subplots(2,2,figsize=(11.5,8));sources=[];values=[]
    colors={'baseline':'#777777','resolution':'#c36a29','depth':'#2467a5'}
    for col,(ds,title) in enumerate([('openalex','OpenAlex'),('monet','MONET')]):
        p=ROOT/'hierarchy'/ds/'chart-resolution-depth-v1/contrasts.json';v=read(p)
        assert v['scientific_status']=='complete';sources.append(bind(p));row={'dataset':ds,'primary':[],'radius_cohorts':[]}
        ax=axes[0,col]
        for cell,offset in [('resolution',-.08),('depth',.08)]:
            c=next(c for c in v['comparisons'] if c['name']==cell+'_minus_baseline');g=c['groups']['all']
            y=[100*x for x in g['mean'][:3]];ci=[[100*z for z in x] for x in g['ci95_percentile'][:3]]
            ax.errorbar([i+offset for i in range(3)],y,yerr=[[a-b[0] for a,b in zip(y,ci)],[b[1]-a for a,b in zip(y,ci)]],
                fmt='o',color=colors[cell],capsize=4,label=cell)
            row['primary'].append(dict(cell=cell,mean_pp=y,ci95_pp=ci))
        ax.axhline(0,color='#555555',linewidth=.8);ax.plot([-.25,.25],[.5,.5],':',color='#555555')
        ax.set_xticks([0,1,2],['B15','B250','B2000']);ax.set_ylabel('Source-neighbor recovery change, pp')
        ax.set_title(title+' — candidate minus H25');ax.grid(axis='y',alpha=.2)
        if col==0:ax.legend(frameon=False,loc='lower left')
        ax=axes[1,col]
        for cell in ('baseline','resolution','depth'):
            d=next(d for d in v['query_diagnostics'] if d['cell']==cell)
            groups=[d['groups']['teacher_radius_quartile_'+str(i)] for i in range(4)]
            y=[g['mean'][0] for g in groups];ci=[g['ci95_percentile'][0] for g in groups]
            ax.errorbar([1,2,3,4],y,yerr=[[a-b[0] for a,b in zip(y,ci)],[b[1]-a for a,b in zip(y,ci)]],
                color=colors[cell],marker='o',capsize=3,label=cell)
            row['radius_cohorts'].append(dict(cell=cell,mean_normalized_mse=y,ci95=ci))
        ax.set_xticks([1,2,3,4],['1: densest','2','3','4: sparsest']);ax.set_ylabel('Normalized teacher-coordinate MSE')
        ax.set_xlabel('Teacher-radius quartile, 256 fixed query families each');ax.grid(axis='y',alpha=.2)
        if col==0:ax.legend(frameon=False,loc='upper left')
        values.append(row)
    fig.suptitle('Same labels and updates: depth helps; radius weighting redistributes error',fontsize=14,y=.985)
    fig.subplots_adjust(left=.09,right=.98,top=.92,bottom=.19,hspace=.43,wspace=.27)
    fig.text(.09,.065,'Top: paired conditional 95% family intervals. The short dotted B15 line is the registered +0.5 pp usefulness margin;\nits lower bound must exceed that line, and neither depth result does. Teacher preservation still fails.\nBottom: per-cell descriptive cohort intervals, not paired tests of cohort differences or semantic rarity.\nAll results condition on one fixed fit and the exposed development role; no fit/draw replication or confirmation.',fontsize=9)
    for suffix in ('svg','png'):fig.savefig(stem.with_suffix('.'+suffix),dpi=160)
    plt.close(fig)
    immutable(stem.with_suffix('.sources.json'),dict(status='complete',created_utc=now(),renderer=bind(__file__),inputs=sources,plotted_values=values,
        outputs=[bind(stem.with_suffix('.svg')),bind(stem.with_suffix('.png'))]))
    immutable(ROOT/'accounting/chart-resolution-depth-figure-v1.json',dict(card='U4',category='preparation',cpu_seconds=15.,gpu_stage_seconds=0.,scope='Completed registered source-quality and teacher-radius cohort results, standalone figure rendering.',created_utc=now()))
    print(stem.with_suffix('.png'))


if __name__=='__main__':run()
