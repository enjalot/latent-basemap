"""Standalone scientific figure for the fixed-worker cold-layout timing replay."""
from .common import *
import csv
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import NullFormatter


def run():
    rp=ROOT/'reports/reference-cold-timing-v1.json';report=read(rp)
    assert report['status']=='complete' and report['all_originals_replayed_bitwise']
    reg=read(report['registration']['path']);cells=report['analysis']['cells']
    owners=reg['selection']['owners'];quantiles=reg['selection']['quantiles']
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,
                         'svg.fonttype':'none','font.family':'DejaVu Sans'})
    fig,axes=plt.subplots(1,2,figsize=(11.2,4.6))
    colors=plt.get_cmap('viridis')(np.linspace(.08,.9,len(owners)))
    for owner,q,color in zip(owners,quantiles,colors):
        cc=sorted([c for c in cells if c['owner']==owner],key=lambda c:c['reference_count'])
        x=np.array([c['leaf_population'] for c in cc]);y=np.array([c['median_cpu_seconds'] for c in cc])
        axes[0].plot(x,y,'o-',color=color,label=f'{int(100*q)}th percentile tile',ms=4)
        axes[1].plot(x/x[0],y/y[0],'o-',color=color,ms=4)
    grid=np.geomspace(1,8.5,100);p=report['analysis']['within_owner_cpu_power_exponent']
    axes[1].plot(grid,grid,color='.5',ls=':',label='Linear growth')
    axes[1].plot(grid,grid**p,color='.15',ls='--',label=f'Fitted power {p:.2f}')
    for ax in axes:
        ax.set_xscale('log');ax.set_yscale('log');ax.grid(alpha=.17,which='both')
        ax.xaxis.set_minor_formatter(NullFormatter())
        ax.yaxis.set_minor_formatter(NullFormatter())
    axes[0].set(title='Same cold solver, four reference scales',xlabel='Points in tile',ylabel='CPU seconds per tile (median of two)')
    axes[1].set(title='Growth within each selected tile',xlabel='Tile population / population at 1M',ylabel='CPU time / CPU time at 1M')
    axes[1].set_xticks([1,2,4,8],['1×','2×','4×','8×']);axes[1].set_yticks([1,2,4,8,16],['1×','2×','4×','8×','16×'])
    axes[0].set_xticks([1000,2000,4000,8000,16000],['1k','2k','4k','8k','16k'])
    axes[0].set_yticks([5,10,20,50,100,200],['5','10','20','50','100','200'])
    axes[0].legend(frameon=False,fontsize=8,loc='upper left');axes[1].legend(frameon=False,fontsize=8,loc='upper left')
    fig.text(.07,.035,'2 workers × 1 thread; 1,000 updates; all 40 layouts replay bitwise. Input loading and warmup excluded.\nFive population-selected tiles: descriptive finite-range scaling, with concurrent machine activity recorded.',fontsize=9,color='.3')
    fig.subplots_adjust(left=.07,right=.985,bottom=.24,top=.90,wspace=.27)
    out=ROOT/'delivery';out.mkdir(exist_ok=True)
    for suffix in ['png','svg']:fig.savefig(out/('reference-layout-timing.'+suffix),dpi=170)
    plt.close(fig)
    with (out/'reference-layout-timing.csv').open('w') as handle:
        writer=csv.DictWriter(handle,fieldnames=list(cells[0]));writer.writeheader();writer.writerows(cells)
    write(ROOT/'reports/reference-timing-figure-v1.json',dict(status='complete',source_report=bind(rp),
        artifacts=[bind(out/('reference-layout-timing.'+s)) for s in ['png','svg','csv']],
        source=bind(Path(__file__)),created_utc=now()))


if __name__=='__main__':run()
