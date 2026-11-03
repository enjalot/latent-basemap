"""One-time completed H40 population/target decomposition figure."""
from .common import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def run():
    stem=DOCS/'figures/chart-population-v1';assert not stem.with_suffix('.sources.json').exists()
    reg=ROOT/'registrations/hierarchy-chart-population-v1.json';r=read(reg);inputs=[bind(reg)];values=[]
    colors=dict(teacher='#333333',baseline='#999999',depth='#2467a5',piecewise='#c36a29')
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'svg.fonttype':'none'})
    fig,axes=plt.subplots(2,2,figsize=(11.5,8))
    for col,(ds,title) in enumerate([('openalex','OpenAlex'),('monet','MONET')]):
        for cell in ('teacher','baseline','depth','piecewise'):
            profiles=[]
            for pop in ('1000000','4000000-fixed1000000','4000000'):
                b=r['teacher_profiles'][ds][pop] if cell=='teacher' else r['one_million'][ds][cell]['profile'] if pop=='1000000' else bind(ROOT/'hierarchy'/ds/'chart-population-v1'/f'{pop}-{cell}.json')
                v=read(checked(b));assert v['status']=='complete';profiles.append(v['groups']['all']['recall_uncertainty']);inputs.append(b)
            for row,index in [(0,0),(1,2)]:
                ax=axes[row,col];y=[100*v['mean'][index] for v in profiles];ci=[[100*x for x in v['ci95_percentile'][index]] for v in profiles]
                ax.errorbar([0,1,2],y,yerr=[[a-b[0] for a,b in zip(y,ci)],[b[1]-a for a,b in zip(y,ci)]],
                    marker='o',capsize=3,color=colors[cell],linestyle='--' if cell=='teacher' else '-',label=cell)
                values.append(dict(dataset=ds,cell=cell,budget=(15 if index==0 else 2000),means_percent=y,conditional_ci95_percent=ci))
        for row in (0,1):
            ax=axes[row,col];ax.set_xticks([0,1,2],['1M\ncurrent targets','4M\noriginal1M targets','4M\ncurrent targets'])
            ax.set_ylabel(f'Source-neighbor recovery at B{15 if row==0 else 2000}, %');ax.grid(axis='y',alpha=.2)
            if row==0:ax.set_title(title)
        if col==0:axes[0,col].legend(frameon=False,ncol=2,loc='upper right')
    fig.suptitle('Frozen coordinates: crowding loses detail; depth retains a broad advantage',fontsize=14,y=.985)
    fig.subplots_adjust(left=.09,right=.98,top=.92,bottom=.19,hspace=.40,wspace=.25)
    fig.text(.09,.065,'First → middle: more candidates with the old source targets fixed. Middle → last: replace those targets with the4M source neighbors.\nAll original1M reference coordinates and all5,120 query coordinates reproduce exactly; the16 visible windows stay fixed.\nBars are conditional per-cell95% family intervals, not paired difference intervals. Paired contrasts and original gates are in the report.\nEach function has one fixed fit per dataset; no new fit, query/draw replication, confirmation or learned-scale-sharing claim.',fontsize=9)
    for suffix in ('svg','png'):fig.savefig(stem.with_suffix('.'+suffix),dpi=160)
    plt.close(fig)
    immutable(stem.with_suffix('.sources.json'),dict(status='complete',created_utc=now(),renderer=bind(__file__),inputs=inputs,values=values,outputs=[bind(stem.with_suffix('.svg')),bind(stem.with_suffix('.png'))]))
    immutable(ROOT/'accounting/chart-population-figure-v1.json',dict(card='U3',category='preparation',cpu_seconds=15.,gpu_stage_seconds=0.,created_utc=now(),scope='Completed H40 population/target decomposition standalone figure.'))
    print(stem.with_suffix('.png'))


if __name__=='__main__':run()
