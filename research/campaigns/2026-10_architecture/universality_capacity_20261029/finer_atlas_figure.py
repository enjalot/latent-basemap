"""Presentation-only plot of the completed paired 64-versus16 contrast."""
from .common import *
import resource


def render():
    initial=resource.getrusage(resource.RUSAGE_SELF)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np
    folder=DOCS/'figures';stem='finer-atlas-four-million';cache=folder/(stem+'.sources.json');bindings=[];rows=[]
    for ds in ('openalex','monet'):
        root=ROOT/'hierarchy'/ds/'finer-atlas-v1';path=root/'4000000-contrasts.json';bindings.append(bind(path));v=read(path);assert v['scientific_status']=='complete'
        chosen=[next(c for c in v['comparisons'] if c['name']=='partition_'+m) for m in ('local_attraction','d3_attraction')]
        coverage=[]
        for p in (ROOT/'hierarchy'/ds/'window-four-million-reference-cache-v2/4000000-local_attraction.json',root/'4000000-local_attraction.json'):
            bindings.append(bind(p));coverage.append(read(p)['groups']['all']['coverage_uncertainty']['mean'][0]*100)
        rows.append((ds,chosen,coverage))
    identity=dict(render_revision=1,scientific_inputs=bindings,plot='Paired64minus16-owner attraction recovery at4M current references;2D/3D, conditional1024family intervals. Coverage stated separately; not fit/draw or simultaneous inference.')
    if cache.exists():assert read(cache)==identity;return
    fig,axes=plt.subplots(2,3,figsize=(12,6.8));colors=['#0072B2','#D55E00'];limits=[]
    for j in range(3):
        allci=np.array([c['groups']['all']['ci95_percentile'][j] for _,cs,_ in rows for c in cs])*100;lo=min(-.2,float(allci.min())*1.16);hi=max(.2,float(allci.max())*1.16);limits.append((lo,hi))
    for row,(ds,cs,cov) in enumerate(rows):
        for col,ax in enumerate(axes[row]):
            for i,c in enumerate(cs):
                a=c['groups']['all'];m=a['mean'][col]*100;lo,hi=np.array(a['ci95_percentile'][col])*100
                ax.errorbar([m],[1-i],xerr=[[m-lo],[hi-m]],fmt='o',color=colors[i],capsize=4,ms=7)
                ax.text(.02,.93-i*.12,f'{m:+.2f} [{lo:+.2f}, {hi:+.2f}] pp',transform=ax.transAxes,color=colors[i],fontsize=10,va='top')
            ax.axvline(0,color='#666666',lw=1,ls='--');ax.set_xlim(*limits[col]);ax.set_ylim(-.45,1.9);ax.set_yticks([1,0],['2D attraction','3D attraction'] if col==0 else ['', '']);ax.grid(axis='x',alpha=.18);ax.set_xlabel('64 minus 16 windows (pp)')
            if row==0:ax.set_title(['B15: fine detail','B250: intermediate','B2000: broader recovery'][col])
            if col==0:ax.set_ylabel(('OpenAlex' if ds=='openalex' else 'MONET')+f'\nCoverage {cov[0]:.2f}% → {cov[1]:.2f}%',fontweight='bold')
    fig.suptitle('More regions do not establish a fine-detail gain at four million points',fontsize=15,y=.985)
    fig.text(.5,.025,'Same persistent 2D overview and 65,536 training points; one nested partition change.\n95% intervals condition on fixed fits and 1,024 exposed query families. Coverage losses remain in the denominator.',ha='center',fontsize=10)
    fig.tight_layout(rect=(0,.075,1,.95));fig.savefig(folder/(stem+'.svg'));fig.savefig(folder/(stem+'.png'),dpi=150);plt.close(fig);immutable(cache,identity)
    final=resource.getrusage(resource.RUSAGE_SELF);immutable(ROOT/'accounting/finer-atlas-figure-v1.json',dict(category='reporting',card='U8',cpu_seconds=final.ru_utime+final.ru_stime-initial.ru_utime-initial.ru_stime,gpu_stage_seconds=0.,scope='Presentation from completed paired statistics only; no scientific rescore.',created_utc=now()))

if __name__=='__main__':render()
