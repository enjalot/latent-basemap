"""Review the density figure layout while remaining diagnostics finish."""
from .common import *
from .project import parent_key

def run():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False,
        'axes.titleweight':'bold','axes.grid':True,'grid.alpha':.18,'axes.axisbelow':True})
    series=[('parent',0,'Parent','#555555','-'),('tile_only',2,'Tile only, middle','#2471a3','--'),('tile_only',3,'Tile only, fine','#2471a3','-'),
        ('ghost',2,'Ghost, middle','#d97706','--'),('ghost',3,'Ghost, fine','#d97706','-')]
    fig,axes=plt.subplots(2,3,figsize=(12,7),layout='constrained');sources=[]
    for row,(ds,name) in enumerate([('openalex-denseon','OpenAlex'),('monet-dino-pca768','DINO PCA')]):
        for col,budget in enumerate(('B15','B250','B2000')):
            ax=axes[row,col]
            for arm,z,label,color,style in series:
                key=parent_key(ds,2000000) if arm=='parent' else f'{ds}-2000000-N2-{arm}-s42'
                values=[]
                for count in (1000000,2000000,4000000,8000000):
                    p=ROOT/'scores'/key/f'z{z}'/f'projection-{count}'/'summary.json';s=read(p)
                    assert s['status']=='complete' and s['query_count']==4096
                    values.append(s['score']['budgets'][budget]['mean_recall']*100);sources.append(bind(p))
                ax.plot([1,2,4,8],values,label=label,color=color,ls=style,marker='o',ms=3)
            ax.set_title(f'{name} · {budget}');ax.set_xticks([1,2,4,8]);ax.set_ylim(bottom=0)
            ax.set_xlabel('Unseen references (millions)');ax.set_ylabel('Source neighbors recovered (%)')
    handles,labels=axes[0,0].get_legend_handles_labels();fig.legend(handles,labels,loc='outside lower center',ncol=5,frameon=False)
    fig.suptitle('2M models under increasing reference density\n4,096 development queries; models unchanged across populations',fontsize=14)
    p=ROOT/'reports/density-8m-preview-v1.png';fig.savefig(p,dpi=180,bbox_inches='tight',facecolor='white');plt.close(fig)
    write(ROOT/'reports/density-8m-preview-v1.json',dict(status='complete',image=bind(p),scores=sources,
        scope='8M unseen ladder complete; 10M and auxiliary diagnostics remain in progress',completed_utc=now()))

if __name__=='__main__':run()
