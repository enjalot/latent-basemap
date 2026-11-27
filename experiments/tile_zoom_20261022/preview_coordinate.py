"""Preview the completed coordinate replication while viewport checks finish."""
import numpy as np
from .common import *

def run():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    sources=[ROOT/'reports/coordinate-teacher-readout-v1.json',ROOT/'reports/coordinate-teacher262-readout-v1.json']
    reports=[read(p)['parent_comparisons'] for p in sources]
    fig,axes=plt.subplots(1,2,figsize=(11,5))
    for ax,ds,title in zip(axes,('openalex-denseon','monet-dino-pca768'),('OpenAlex','DINO PCA')):
        for arm,color,label,offset in [('tile_only','#2471a3','Tile only',-.04),('ghost','#d97706','Ghost',.04)]:
            for x,(n,rows) in enumerate(zip((65536,262144),reports)):
                key=f'{ds}-{n}-N2-teacher_{arm}-s42'
                row=next(r for r in rows if r['candidate_key']==key and r['candidate_level']==3)
                b=row['budgets']['B15'];v=b['difference']*100;lo,hi=np.array(b['ci95'])*100
                ax.errorbar(x+offset,v,yerr=[[v-lo],[hi-v]],fmt='o',color=color,capsize=5,label=label if x==0 else None)
        ax.axhline(0,color='#555555',lw=.8);ax.grid(axis='y',alpha=.2);ax.set_title(title,fontweight='bold')
        ax.spines[['top','right']].set_visible(False);ax.set_xlim(-.3,1.3);ax.set_ylim(bottom=0)
        ax.set_xticks([0,1],['65K / 65K','262K / 262K']);ax.set_xlabel('Training / unseen reference rows')
        ax.set_ylabel('Fine B15 gain over parent (percentage points)');ax.legend(frameon=False)
    fig.suptitle('Fixed-tile coordinate placement: the small-scale gain survives 262K\nSource-anchor insertion; paired 95% development-family intervals',fontsize=14)
    fig.text(.5,.025,'262K fine tile-only passes benefit + retention on both datasets.\nGhost passes on DINO; OpenAlex fails a cohort confidence-bound guard.',ha='center',fontsize=10)
    fig.tight_layout(rect=(0,.13,1,.86))
    out=ROOT/'reports/coordinate-replication-preview-v1.png';fig.savefig(out,dpi=160,facecolor='white');plt.close(fig)
    write(ROOT/'reports/coordinate-replication-preview-v1.json',dict(status='complete',figure=bind(out),
        sources=[bind(p) for p in sources],scope='65K uses 1024 development families; 262K uses 4096. Not neural-forward or 2M validation.',completed_utc=now()))

if __name__=='__main__':run()
