"""One-time H28/H36 static serving cost figure with exact input identities."""
from .common import *
from statistics import median
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def run():
    stem=DOCS/'figures/full-window-index-cost-v1'
    assert not stem.with_suffix('.sources.json').exists()
    records=[];bindings=[]
    for ds,title in [('openalex','OpenAlex'),('monet','MONET')]:
        old_path=ROOT/'hierarchy'/ds/'strong-window-lookup-v1/lookup.json'
        full_path=ROOT/'hierarchy'/ds/'full-window-lookup-v1/lookup.json'
        old=read(old_path);full=read(full_path);bindings.extend([bind(old_path),bind(full_path)])
        assert full['scientific_status']=='complete'
        cells=[x for x in old['cells'] if x['geometry']=='fine64']+[full]
        for cell in cells:
            timings={}
            for k,batch in [(15,1),(2000,1024)]:
                values=[1000*x['seconds'] for x in cell['observations'] if x['k']==k and x['batch']==batch]
                assert len(values)==3
                timings[f'k{k}-batch{batch}']=dict(median=median(values),minimum=min(values),maximum=max(values))
            records.append(dict(dataset=ds,title=title,references=cell['references'],
                index_build_seconds=cell['index_build_seconds'],timings=timings))
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'svg.fonttype':'none'})
    fig,axes=plt.subplots(1,3,figsize=(12,4.4));colors={'openalex':'#2467a5','monet':'#ba5c24'}
    for ds in ('openalex','monet'):
        rows=sorted([v for v in records if v['dataset']==ds],key=lambda v:v['references'])
        x=[v['references']/1e6 for v in rows];color=colors[ds];label=rows[0]['title']
        axes[0].plot(x,[v['index_build_seconds'] for v in rows],'-o',color=color,label=label)
        for ax,key in zip(axes[1:],('k15-batch1','k2000-batch1024')):
            values=[v['timings'][key] for v in rows];y=[v['median'] for v in values]
            error=[[v['median']-v['minimum'] for v in values],[v['maximum']-v['median'] for v in values]]
            ax.errorbar(x,y,yerr=error,color=color,marker='o',capsize=3,label=label)
    for ax in axes:
        ax.set_xscale('log');ax.set_xticks([1,4,10,70],['1','4','10','70']);ax.set_xlabel('Clean reference points, millions')
        ax.grid(axis='y',alpha=.25)
    axes[0].set_yscale('log');axes[0].set_ylabel('Seconds');axes[0].set_title('Build the static index');axes[0].legend(frameon=False)
    axes[1].set_ylabel('Milliseconds');axes[1].set_title('One query, return 15 neighbors')
    axes[2].set_ylabel('Milliseconds');axes[2].set_title('1,024 queries, return 2,000 each')
    fig.suptitle('Fixed 64-window 3D maps: construction grows; measured lookup remains small',fontsize=14,y=.98)
    fig.subplots_adjust(left=.07,right=.98,top=.84,bottom=.27,wspace=.36)
    fig.text(.07,.08,'Warm timings: median and observed range of three ordered measurements on this host; ranges are not confidence intervals.\nExact dense checks in every owner window. Different point configurations; no causal speedup or production-tail claim.\nEmbedding, placement, coordinate reconstruction, update maintenance, rendering and network are outside warm lookup.',fontsize=9)
    for extension in ('svg','png'):
        fig.savefig(stem.with_suffix('.'+extension),dpi=160)
    plt.close(fig)
    immutable(stem.with_suffix('.sources.json'),dict(status='complete',created_utc=now(),renderer=bind(__file__),inputs=bindings,plotted_values=records,
        scope='One fixed64-window map per dataset. Different reference populations;3 ordered timing observations, not scientific replication or confidence intervals.',
        outputs=[bind(stem.with_suffix('.svg')),bind(stem.with_suffix('.png'))]))
    immutable(ROOT/'accounting/full-window-lookup-figure-v1.json',dict(card='U7',category='preparation',cpu_seconds=15.,gpu_stage_seconds=0.,scope='Read-only completed results and standalone cost figure rendering.',created_utc=now()))
    print(stem.with_suffix('.png'))


if __name__=='__main__':run()
