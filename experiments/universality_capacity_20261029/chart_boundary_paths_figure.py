"""Standalone H44 figure; descriptive path quantiles, not confidence bands."""
from .common import *
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def run():
    bindings=[bind(ROOT/'hierarchy'/ds/'chart-boundary-paths-v1/analysis.json') for ds in ('openalex','monet')]
    fig,axes=plt.subplots(2,2,figsize=(11.2,7.6),sharex='col',layout='constrained')
    colors=dict(teacher='#65834c',baseline='#3976ab',depth='#a669b8',piecewise='#cc5f3e')
    levels=np.array([0,4,8,12,16,20,24]);floor=1e-10
    records=[]
    for col,(title,binding) in enumerate(zip(('OpenAlex','MONET'),bindings)):
        v=read(checked(binding));valid={p['path'] for p in v['paths'] if p['status']=='bounded_complete'}
        groups=[[s for s in v['all_snapshots'] if s['path'] in valid and s['step']==level] for level in levels]
        assert all(len(g)==len(valid) for g in groups)
        q=np.array([np.quantile([s['input_distance'] for s in g],[.1,.5,.9]) for g in groups])
        ax=axes[0,col];ax.plot(levels,q[:,1],color='#52616d',marker='o',ms=3)
        ax.fill_between(levels,q[:,0],q[:,2],color='#52616d',alpha=.18)
        ax.set_yscale('log');ax.set_ylabel('Input distance (unit source vectors)');ax.set_title(f'{title} · {len(valid)} completed paths')
        ax=axes[1,col]
        for kind,color in colors.items():
            q=np.array([np.quantile([s['gaps'][kind]['parent_normalized_rms'] for s in g],[.1,.5,.9]) for g in groups])
            ax.plot(levels,np.maximum(q[:,1],floor),color=color,marker='o',ms=3,label=kind)
            ax.fill_between(levels,np.maximum(q[:,0],floor),np.maximum(q[:,2],floor),color=color,alpha=.12)
            records.append(dict(dataset=title,kind=kind,steps=levels.tolist(),quantiles_10_50_90=q.tolist()))
        ax.set_yscale('log');ax.set_ylim(5e-11,3);ax.set_ylabel('Output gap / parent axis scale (RMS)');ax.set_xlabel('Bisections after the initial grid bracket')
        ax.set_xticks(levels);ax.legend(loc='upper right',fontsize=8,frameon=False)
        for row in range(2):axes[row,col].grid(True,alpha=.18)
    fig.suptitle('Internal head switches retain a finite jump as input changes shrink',fontsize=15)
    fig.supxlabel('Lines: medians. Bands: 10th–90th path percentiles, not confidence intervals.\nOnly completed paths shown; 3/64 paths lacked a grid bracket. Zero gaps are displayed at 10⁻¹⁰.',fontsize=9)
    folder=DOCS/'figures';folder.mkdir(exist_ok=True)
    svg=folder/'chart-boundary-paths-v1.svg';png=folder/'chart-boundary-paths-v1.png'
    assert not svg.exists() and not png.exists()
    fig.savefig(svg);fig.savefig(png,dpi=150);plt.close(fig)
    immutable(folder/'chart-boundary-paths-v1.sources.json',dict(created_utc=now(),renderer=bind(__file__),sources=bindings,
        plot_data=records,figure=bind(svg),preview=bind(png),scope='Descriptive completed-path quantiles. Synthetic paths, finite float32 inputs, shared endpoints possible. No mathematical limit or population inference.'))
    immutable(ROOT/'accounting/chart-boundary-paths-figure-v1.json',dict(category='preparation',card='U6',cpu_seconds=20.,gpu_stage_seconds=0.,created_utc=now(),scope='Standalone descriptive boundary-path figure and artifact source binding.'))
    print(png)


if __name__=='__main__':run()
