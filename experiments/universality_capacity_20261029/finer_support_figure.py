"""Presentation of the completed support-by-partition endpoints."""
from .common import *
import resource


def render():
    reg=ROOT/'registrations/hierarchy-finer-support-v1.json';r=read(reg);bindings=[bind(reg)];rows=[]
    for ds in ('openalex','monet'):
        paths={k:Path(b['path']) for k,b in r['inputs'][ds]['baseline_profiles']['4000000'].items()}
        paths.update({f'large64_{v}':ROOT/'hierarchy'/ds/'finer-support-v1'/('4000000-'+v+'.json') for v in ('fixed','dense')})
        if not all(p.exists() for p in paths.values()):return False
        data={}
        for key,p in paths.items():
            v=read(p);assert v['status']=='complete';bindings.append(bind(p));data[key]=v['groups']['all']['recall_uncertainty']
        rows.append((ds,data))
    initial=resource.getrusage(resource.RUSAGE_SELF)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np
    from matplotlib.lines import Line2D
    folder=DOCS/'figures';stem='finer-support-four-million';cache=folder/(stem+'.sources.json')
    identity=dict(render_revision=1,scientific_inputs=bindings,plot='Native3D at4M clean references:16/64 windows and65k/262k fitted support, including old-anchor controls. Absolute conditional family intervals; paired interactions remain in numerical reports.')
    if cache.exists():assert read(cache)==identity;return True
    fig,axes=plt.subplots(2,3,figsize=(12.5,8.4));colors={16:'#0072B2',64:'#D55E00'}
    for row,(ds,data) in enumerate(rows):
        for col in range(3):
            ax=axes[row,col];top=0.
            for windows in (16,64):
                points=[data[f'small{windows}'],data[f'large{windows}_dense']];mean=np.array([v['mean'][col] for v in points])*100;ci=np.array([v['ci95_percentile'][col] for v in points])*100
                ax.errorbar([0,1],mean,yerr=np.stack([mean-ci[:,0],ci[:,1]-mean]),fmt='o-',color=colors[windows],capsize=4,ms=7,lw=1.5)
                fixed=data[f'large{windows}_fixed'];m=fixed['mean'][col]*100;lo,hi=np.asarray(fixed['ci95_percentile'][col])*100
                ax.plot([0,1],[mean[0],m],ls='--',color=colors[windows],alpha=.7,lw=1.2)
                ax.errorbar([1],[m],yerr=[[m-lo],[hi-m]],fmt='^',mfc='white',mec=colors[windows],color=colors[windows],capsize=4,ms=7)
                top=max(top,float(ci[:,1].max()),float(hi))
            ax.set_xlim(-.15,1.15);ax.set_xticks([0,1],['65,536','262,144']);ax.set_ylim(0,max(1,top*1.15));ax.set_xlabel('Fitted support points');ax.grid(axis='y',alpha=.2)
            if col==0:ax.set_ylabel(('OpenAlex' if ds=='openalex' else 'MONET')+'\nSource-neighbor recovery, %',fontweight='bold')
            if row==0:ax.set_title(['B15: fine detail','B250: intermediate','B2000: broader recovery'][col])
    handles=[Line2D([0],[0],color=colors[w],marker='o',label=f'{w} windows') for w in (16,64)]+[Line2D([0],[0],color='#555555',marker='o',ls='-',label='All fitted points as anchors'),Line2D([0],[0],color='#555555',marker='^',mfc='white',ls='--',label='Old 65k anchors only')]
    fig.legend(handles=handles,ncol=4,loc='upper center',bbox_to_anchor=(.5,.935),frameon=False)
    fig.suptitle('Does a finer fixed atlas benefit more from added support?',fontsize=15,y=.98)
    fig.text(.5,.025,'Native 3D, four million clean unseen references, unchanged 2D overview and nested window boundaries.\nFull-source denominators retain cross-window exclusions. Hollow triangles isolate new geometry at old anchor density.\n95% intervals condition on fixed fits and 1,024 exposed families. Lines connect endpoints; paired effects are reported separately.',ha='center',fontsize=10)
    fig.tight_layout(rect=(0,.12,1,.88));fig.savefig(folder/(stem+'.svg'));fig.savefig(folder/(stem+'.png'),dpi=150);plt.close(fig);immutable(cache,identity)
    final=resource.getrusage(resource.RUSAGE_SELF);immutable(ROOT/'accounting/finer-support-figure-v1.json',dict(category='reporting',card='U8',cpu_seconds=final.ru_utime+final.ru_stime-initial.ru_utime-initial.ru_stime,gpu_stage_seconds=0.,scope='Presentation of completed profiles; no new ranks or outcomes.',created_utc=now()));return True


if __name__=='__main__':print(render())
