"""Presentation of matched source arithmetic and fixed-target density readouts."""
from .common import *
import resource


def render():
    reg=ROOT/'registrations/hierarchy-full-window-population-v1.json';r=read(reg);rows=[];bindings=[bind(reg)]
    for ds in ('openalex','monet'):
        n=r['counts'][ds];folder=ROOT/'hierarchy'/ds/'full-window-population-v1';data={}
        for dim in (2,3):
            for key,count,target in [('small',4000000,'current'),('current',n,'current'),('fixed',n,'fixed4000000')]:
                p=folder/f'{count}-d{dim}-{target}.json'
                if not p.exists():return False
                v=read(p);assert v['status']=='complete';bindings.append(bind(p));data[(dim,key)]=v['groups']['all']['recall_uncertainty']
        rows.append((ds,n,data))
    initial=resource.getrusage(resource.RUSAGE_SELF)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np
    from matplotlib.lines import Line2D
    folder=DOCS/'figures';stem='full-window-population';cache=folder/(stem+'.sources.json')
    identity=dict(render_revision=1,scientific_inputs=bindings,plot='MatchedCPU64 source targets at4M and fullclean population. Current-target and fixed-old4M-target readouts in frozen2D/3D16-window dense charts; absolute conditional intervals.')
    if cache.exists():assert read(cache)==identity;return True
    fig,axes=plt.subplots(2,3,figsize=(12.5,8.4));colors={2:'#0072B2',3:'#D55E00'}
    for row,(ds,n,data) in enumerate(rows):
        for col in range(3):
            ax=axes[row,col];top=0
            for dim in (2,3):
                points=[data[(dim,k)] for k in ('small','current')];means=np.array([a['mean'][col] for a in points])*100;cis=np.array([a['ci95_percentile'][col] for a in points])*100
                ax.errorbar([4,n/1e6],means,yerr=np.stack([means-cis[:,0],cis[:,1]-means]),fmt='o-',color=colors[dim],capsize=4,ms=7,lw=1.5)
                fixed=data[(dim,'fixed')];m=fixed['mean'][col]*100;lo,hi=np.array(fixed['ci95_percentile'][col])*100
                ax.plot([4,n/1e6],[means[0],m],ls='--',color=colors[dim],alpha=.7,lw=1.2)
                ax.errorbar([n/1e6],[m],yerr=[[m-lo],[hi-m]],fmt='^',mfc='white',mec=colors[dim],color=colors[dim],capsize=4,ms=7)
                top=max(top,float(cis[:,1].max()),float(hi))
            ax.set_xscale('log');ax.set_xticks([4,n/1e6],['4M',f'{n/1e6:.2f}M']);ax.minorticks_off();ax.set_xlim(4/(n/4e6)**.15,(n/1e6)*(n/4e6)**.15);ax.set_ylim(0,max(1,top*1.14));ax.grid(axis='y',alpha=.2)
            ax.set_xlabel('Clean unseen reference population')
            if col==0:ax.set_ylabel(('OpenAlex' if ds=='openalex' else 'MONET')+'\nSource-neighbor recovery, %',fontweight='bold')
            if row==0:ax.set_title(['B15: fine detail','B250: intermediate','B2000: broader recovery'][col])
    handles=[Line2D([0],[0],color=colors[d],marker='o',label=f'{d}D chart') for d in (2,3)]+[Line2D([0],[0],color='#555555',marker='o',ls='-',label='Current source targets'),Line2D([0],[0],color='#555555',marker='^',mfc='white',ls='--',label='Fixed old4M targets')]
    fig.legend(handles=handles,ncol=4,loc='upper center',bbox_to_anchor=(.5,.935),frameon=False)
    fig.suptitle('Fixed native charts at the full unseen populations',fontsize=15,y=.98)
    fig.text(.5,.025,'Same16 windows,262k support and frozen map functions; all overlapping4M coordinates are unchanged.\nBoth tiers use matchedCPU-float64 source targets. Hollow triangles isolate competition for the old4M targets.\n95% intervals condition on fixed fits and1,024 exposed families; fixed targets are a diagnostic, not current-neighbor quality.',ha='center',fontsize=10)
    fig.tight_layout(rect=(0,.12,1,.88));fig.savefig(folder/(stem+'.svg'));fig.savefig(folder/(stem+'.png'),dpi=150);plt.close(fig);immutable(cache,identity)
    final=resource.getrusage(resource.RUSAGE_SELF);immutable(ROOT/'accounting/full-window-population-figure-v1.json',dict(category='reporting',card='U8',cpu_seconds=final.ru_utime+final.ru_stime-initial.ru_utime-initial.ru_stime,gpu_stage_seconds=0.,scope='Presentation from completed profiles; no new ranks or scientific outcomes.',created_utc=now()));return True


if __name__=='__main__':print(render())
