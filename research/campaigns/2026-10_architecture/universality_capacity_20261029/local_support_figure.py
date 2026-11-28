"""Presentation-only paired support decomposition at four million references."""
from .common import *
import resource


def render():
    initial=resource.getrusage(resource.RUSAGE_SELF)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np
    folder=DOCS/'figures';stem='local-support-four-million';cache=folder/(stem+'.sources.json');bindings=[];rows=[]
    for ds in ('openalex','monet'):
        p=ROOT/'hierarchy'/ds/'local-support-v1/4000000-contrasts.json';bindings.append(bind(p));v=read(p);assert v['scientific_status']=='complete'
        rows.append((ds,[next(c for c in v['comparisons'] if c['name']==f'd{d}_{effect}') for d in (2,3) for effect in ('fitted_support_at_fixed_anchors','anchor_density_in_new_geometry')]))
    identity=dict(render_revision=1,scientific_inputs=bindings,plot='Paired sequential support effects at4M: newgeometry witholdanchors, then denseanchors withnewgeometry;2D/3D, same16windows/coverage,1024conditionalfamilies.')
    if cache.exists():assert read(cache)==identity;return
    fig,axes=plt.subplots(2,3,figsize=(12.5,7.8));colors=['#0072B2','#0072B2','#D55E00','#D55E00'];labels=['2D: geometry','2D: dense anchors','3D: geometry','3D: dense anchors']
    for col in range(3):
        cis=np.array([c['groups']['all']['ci95_percentile'][col] for _,cs in rows for c in cs])*100;limits=(min(-.6,float(cis.min())-1.2),float(cis.max())+1.2)
        for row,(ds,cs) in enumerate(rows):
            ax=axes[row,col]
            for i,c in enumerate(cs):
                a=c['groups']['all'];m=a['mean'][col]*100;lo,hi=np.array(a['ci95_percentile'][col])*100
                ax.errorbar([m],[3-i],xerr=[[m-lo],[hi-m]],fmt='o' if i%2 else 's',color=colors[i],mfc=colors[i] if i%2 else 'white',capsize=4,ms=7)
            ax.axvline(0,color='#666666',lw=1,ls='--');ax.set_xlim(*limits);ax.set_ylim(-.6,3.6);ax.set_yticks([3,2,1,0],labels if col==0 else ['']*4);ax.grid(axis='x',alpha=.18);ax.set_xlabel('Recovery change (percentage points)')
            if row==0:ax.set_title(['B15: fine detail','B250: intermediate','B2000: broader recovery'][col])
            if col==0:ax.set_ylabel('OpenAlex' if ds=='openalex' else 'MONET',fontweight='bold')
    fig.suptitle('Denser anchors provide the clearer gain behind the same 16 windows',fontsize=15,y=.98)
    fig.text(.5,.025,'65,536 → 262,144 training support; candidate coverage stays fixed. Hollow squares: geometry change at old anchors.\nFilled circles: denser anchors within the new geometry. 95% intervals condition on fixed fits and 1,024 exposed families.\nSequential decomposition, not a complete fit/index factorial or equal-compute comparison.',ha='center',fontsize=10)
    fig.tight_layout(rect=(0,.10,1,.95));fig.savefig(folder/(stem+'.svg'));fig.savefig(folder/(stem+'.png'),dpi=150);plt.close(fig);immutable(cache,identity)
    final=resource.getrusage(resource.RUSAGE_SELF);immutable(ROOT/'accounting/local-support-figure-v1.json',dict(category='reporting',card='U8',cpu_seconds=final.ru_utime+final.ru_stime-initial.ru_utime-initial.ru_stime,gpu_stage_seconds=0.,scope='Presentation from completed paired statistics; no scientific rescore.',created_utc=now()))

if __name__=='__main__':render()
