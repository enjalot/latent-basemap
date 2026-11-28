"""Standalone scientific figures from retained paired development evidence."""
from .common import *
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

NAMES={'openalex-denseon':'OpenAlex','monet-dino-pca768':'DINO'}
COLORS={'parent':'#68737d','insertion':'#be621f','learned':'#176e93','adaptive':'#8662a1'}


def save(fig,name,records):
    out=ROOT/'delivery/figures';out.mkdir(parents=True,exist_ok=True)
    fig.tight_layout()
    for ext in ('png','svg'):
        p=out/f'{name}.{ext}';fig.savefig(p,dpi=180,bbox_inches='tight');records.append(bind(p))
    plt.close(fig)


def run():
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'figure.facecolor':'white'})
    records=[];datasets=list(NAMES);budgets=['B15','B250','B2000']
    fig,axes=plt.subplots(2,3,figsize=(13,7),squeeze=False)
    for row,ds in enumerate(datasets):
        report=read(ROOT/'reports'/f'large-{ds}-v1.json')
        for col,panel in enumerate(('projection-8000000','mixed-10000000','heldout-1000000')):
            ax=axes[row,col]
            for offset,contrast,color,label in [(-.1,'insertion',COLORS['insertion'],'Insertion − parent'),(.1,'learning',COLORS['learned'],'Learning − insertion')]:
                c=next(c for c in report['comparisons'] if c['panel']==panel and c['contrast']==contrast)
                means=np.array([c['budgets'][b]['difference'] for b in budgets])*100
                ci=np.array([c['budgets'][b]['ci95'] for b in budgets])*100
                ax.errorbar(np.arange(3)+offset,means,yerr=[means-ci[:,0],ci[:,1]-means],fmt='o',capsize=3,color=color,label=label)
            ax.axhline(0,color='#8b9298',lw=.7);ax.set_xticks(range(3),budgets);ax.set_title(NAMES[ds]+' · '+{'projection-8000000':'8M unseen','mixed-10000000':'10M mixed','heldout-1000000':'fixed 1M'}[panel])
            ax.set_ylabel('Paired recall difference, pp');ax.grid(axis='y',alpha=.15)
            if row==0 and col==0:ax.legend(frameon=False,fontsize=8)
    fig.suptitle('Actual 2M training support · 4,096 development queries · family 95% intervals',y=1.02)
    save(fig,'large-paired-effects',records)
    dose=read(ROOT/'reports/insertion-dose-readout-v1.json');fig,axes=plt.subplots(2,3,figsize=(13,7))
    for row,ds in enumerate(datasets):
        for col,budget in enumerate(budgets):
            ax=axes[row,col]
            for geometry,color in [('parent',COLORS['insertion']),('learned',COLORS['learned'])]:
                xs=[];ys=[]
                for steps in (0,16,64,256):
                    cost=next(c for c in dose['costs'] if c['dataset']==ds and c['geometry']==geometry and c['steps']==steps)
                    if steps==256:y=lower=upper=0.
                    else:
                        c=next(c for c in dose['dose_comparisons'] if c['candidate_key']==cost['model'])
                        b=c['budgets'][budget];y=100*b['difference'];lower,upper=np.asarray(b['ci95'])*100
                    x=cost['insertion_seconds'];xs.append(x);ys.append(y)
                    ax.errorbar(x,y,yerr=[[y-lower],[upper-y]],fmt='o',capsize=2,color=color)
                    ax.annotate(str(steps),(x,y),xytext=(4,5 if geometry=='parent' else -11),textcoords='offset points',fontsize=8,color=color)
                ax.plot(xs,ys,color=color,lw=.8,alpha=.65,label=geometry+' geometry')
            ax.axhline(0,color='#8b9298',lw=.7)
            ax.axhline(100*dose['dose_tolerances'][budget],color='#8c3333',ls='--',lw=.8,label='Required CI lower bound')
            ax.set_xscale('log');ax.set_xlabel('Insertion seconds, uncaptured');ax.set_ylabel('Recall difference from 256 steps, pp');ax.set_title(NAMES[ds]+' · '+budget);ax.grid(alpha=.15)
            if row==0 and col==0:ax.legend(frameon=False,fontsize=7)
    fig.suptitle('262K dose screen · no shorter schedule passes every tolerance · labels show steps',y=1.02)
    save(fig,'insertion-dose-cost',records)
    fig,axes=plt.subplots(2,3,figsize=(13,7))
    variants=['uniform3','uniform4','uniform5','adaptive'];labels=['Level 3','Level 4','Level 5','Adaptive']
    for row,ds in enumerate(datasets):
        h=read(ROOT/'reports'/f'hierarchy-{ds}-v1.json');global_b15=[];own=[];neighbors=[];cells=[];wall=[]
        for v,z in zip(variants,[3,4,5,6]):
            key=f'{ds}-262144-N2-r2_{v}-s42'
            c=next(c for c in h['comparisons'] if c['candidate_key']==key and c['contrast']=='parent')
            global_b15.append(c['budgets']['B15']['candidate']*100)
            view=read(ROOT/'views'/key/f'z{z}'/'heldout-262144/summary.json')['panels']
            own.append(view['own_tile']['mean_coverage']*100);neighbors.append(view['neighbor_tiles']['mean_coverage']*100)
            diag=next(d for d in h['diagnostics'] if d['model']==key);cells.append(diag['occupied_cells']);wall.append(diag['containment']['ref_heldout'][str(z)]['near_wall_fraction']*100)
        axes[row,0].plot(labels,global_b15,'o-',color=COLORS['learned']);axes[row,0].set_ylabel('Global B15 recall, %')
        axes[row,1].plot(labels,own,'o-',label='Owner leaf');axes[row,1].plot(labels,neighbors,'o-',label='Touching leaves');axes[row,1].set_ylabel('Full source-neighbor coverage, %');axes[row,1].legend(frameon=False,fontsize=8)
        axes[row,2].bar(labels,cells,color=COLORS['adaptive']);axes[row,2].set_ylabel('Occupied training leaves')
        for ax in axes[row]:ax.set_title(NAMES[ds]);ax.grid(axis='y',alpha=.15)
    fig.suptitle('262K hierarchy: global ranking, viewport coverage and occupied leaves',y=1.02)
    save(fig,'hierarchy-tradeoffs',records)
    fig,axes=plt.subplots(2,2,figsize=(10,8))
    for row,ds in enumerate(datasets):
        report=read(ROOT/'reports'/f'boundary-{ds}-v1.json')
        for col,b in enumerate(('B15','B250')):
            vals=np.zeros((2,2))
            for i,pos in enumerate(('local','global')):
                for j,neg in enumerate(('local','mixed')):
                    c=next(c for c in report['parent_comparisons'] if f'boundary_{pos}_{neg}' in c['candidate_key'])
                    vals[i,j]=100*c['budgets'][b]['difference']
            vmax=max(abs(vals).max(),.1);im=axes[row,col].imshow(vals,cmap='RdBu',vmin=-vmax,vmax=vmax)
            for i in range(2):
                for j in range(2):axes[row,col].text(j,i,f'{vals[i,j]:+.2f}',ha='center',va='center',color='white' if abs(vals[i,j])>vmax*.6 else '#222',fontsize=16)
            axes[row,col].set_xticks([0,1],['Local negatives','25% global negatives']);axes[row,col].set_yticks([0,1],['Local positives','Full-graph positives']);axes[row,col].set_title(NAMES[ds]+' · '+b+' change from parent, pp')
            fig.colorbar(im,ax=axes[row,col],shrink=.65)
    fig.suptitle('Boundary 2×2 · fixed positive/negative weight totals · identical insertion',y=1.01)
    save(fig,'boundary-factorial',records)
    # Bound training-only trees drawn over a deterministic 32K training sample.
    from .project import coordinates,parent_path
    fig,axes=plt.subplots(2,4,figsize=(14,7),squeeze=False)
    for row,ds in enumerate(datasets):
        parent=read(parent_path(ds,262144));base=coordinates(parent,'train_2m');chosen=np.linspace(0,len(base)-1,32768,dtype=int)
        for col,(v,z) in enumerate(zip(variants,[3,4,5,6])):
            fit=read(ROOT/'fits'/f'{ds}-262144-N2-r2_{v}-s42/fit_receipt.json');g=read(fit['geometry']['path']);points=coordinates(fit,'train_2m',z)[chosen]
            ax=axes[row,col];ax.hexbin(points[:,0],points[:,1],gridsize=90,bins='log',mincnt=1,cmap='Blues',linewidths=0)
            from .geometry import Geometry
            owner,_,_=Geometry(g['grid'],z,g['tree']).route(base);leaves=np.unique(owner,axis=0)
            from matplotlib.patches import Rectangle
            for leaf in leaves:
                width=g['grid']['root_width']/2**int(leaf[0]);lo=np.array(g['grid']['origin'])+leaf[1:]*width
                ax.add_patch(Rectangle(lo,width,width,fill=False,edgecolor='#555',linewidth=.35,alpha=.5))
            low=np.quantile(base,.001,axis=0);high=np.quantile(base,.999,axis=0);margin=(high-low)*.05
            ax.set_xlim(low[0]-margin[0],high[0]+margin[0]);ax.set_ylim(low[1]-margin[1],high[1]+margin[1]);ax.set_aspect('equal');ax.set_title(NAMES[ds]+' · '+labels[col]);ax.set_xticks([]);ax.set_yticks([])
    fig.suptitle('Frozen owner partitions and fitted coordinates · identical sampled training identities',y=1.02)
    save(fig,'hierarchy-layouts',records)
    write(ROOT/'delivery/figures/manifest.json',dict(status='complete',figures=records,source=bind(Path(__file__)),completed_utc=now()))
    print('Figures written',len(records),flush=True)

if __name__=='__main__':run()
