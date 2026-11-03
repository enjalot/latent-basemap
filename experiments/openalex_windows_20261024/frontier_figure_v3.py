"""Exportable research snapshot with fitted and unseen populations labeled."""
from .common import *
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import csv


def run():
    rp=ROOT/'registrations/frontier-figure-v3.json';reg=read(rp);records=[]
    for group in ['fitted','unseen','hierarchy','transfer']:
        for item in reg[group]:
            path=item['path'];summary=read(path);value=summary['global_recall'] if 'probe_method'not in item else summary['records'][item['probe_method']]['global_recall']
            records.append(dict(group=group,**item,recall=value[:3],binding=bind(path)))
    fig,axes=plt.subplots(2,2,figsize=(16,12),layout='constrained')
    fig.suptitle('OpenAlex: stronger local layouts and useful hierarchy',fontsize=20,fontweight='bold')
    for ax in axes.ravel():
        ax.spines[['top','right']].set_visible(False);ax.set_axisbelow(True);ax.grid(axis='x',alpha=.13)
    def bars(ax,items,title,maximum,broad_column,ticks):
        y=np.arange(len(items));values=[100*r['recall'][0]for r in items]
        ax.barh(y,values,color=[r['color']for r in items],height=.62)
        ax.set_yticks(y,[r['label']for r in items],fontsize=9)
        ax.invert_yaxis();ax.set_xlim(0,maximum);ax.set_xticks(ticks)
        ax.set_xlabel('B15 recall (%)');ax.set_title(title,fontsize=12,fontweight='bold',pad=25)
        for i,(v,r)in enumerate(zip(values,items)):
            ax.text(v+.3,i,f'{v:.2f}',va='center',fontsize=9)
            ax.text(broad_column,i,f"{100*r['recall'][2]:.2f}",ha='center',va='center',fontsize=9,color='#555555')
        ax.text(broad_column,-.75,'B2000',ha='center',fontsize=9,color='#555555')
    bars(axes[0,0],[r for r in records if r['group']=='fitted'],
        'Fitted panel · 5,000 queries / 250K references',49,46,[0,10,20,30,40])
    bars(axes[1,0],[r for r in records if r['group']=='unseen'],
        'New points · 2M support / 4,096 queries / 1M references',22.5,21,[0,5,10,15,20])
    ax=axes[0,1];h=[r for r in records if r['group']=='hierarchy'];x=np.arange(3);width=.33
    for j,(label,color)in enumerate([('Parent256','#287d8e'),('Children512','#db8b31')]):
        rows=[r for r in h if r['variant']==label];assert len(rows)==3
        v=np.array([r['recall'][0]for r in rows])*100;pos=x+(j-.5)*width
        ax.bar(pos,v,width,label=label,color=color)
        for xx,yy in zip(pos,v):ax.text(xx,yy+.2,f'{yy:.2f}',ha='center',fontsize=9)
    ax.set_xticks(x,['1M unseen\n4.0K → 2.2K / tile','8M unseen\n32.3K → 17.5K / tile','10M mixed\n40.3K → 21.9K / tile'],fontsize=9)
    ax.set_ylim(0,21);ax.set_ylabel('B15 recall (%)');ax.set_title('Hierarchy · lower tile loading, small precision cost',fontsize=12,fontweight='bold',pad=25)
    ax.legend(frameon=False,loc='upper right',fontsize=9);ax.grid(axis='y',alpha=.13);ax.grid(axis='x',visible=False)
    ax.text(.5,-.23,'Tile counts are mean references in the query tile.\nRecall is scored globally; panels have different source truth.',
        transform=ax.transAxes,ha='center',va='top',fontsize=9,color='#555555')
    ax=axes[1,1];t=[r for r in records if r['group']=='transfer'];x=np.arange(3)
    for track,label,color in [('fitted','Fitted-node diagnostic · 2M refs','#8159a5'),('unseen','Unseen queries · 1M refs','#287d8e')]:
        rows=[r for r in t if r['track']==track];values=np.array([r['recall'][0]for r in rows])*100
        ax.plot(x,values,'o-',lw=2,color=color,label=label)
        for xx,yy in zip(x,values):ax.text(xx,yy+1,f'{yy:.2f}',ha='center',fontsize=10,color=color)
    ax.set_xticks(x,['Original teacher','Fixed-slot swaps','Bounded loss pilot'],fontsize=9)
    ax.set_ylim(10,39);ax.set_xlim(-.3,2.3);ax.set_ylabel('B15 recall (%)')
    ax.set_title('Fitted gains do not automatically transfer',fontsize=12,fontweight='bold',pad=25)
    ax.legend(frameon=False,loc='upper left',fontsize=9);ax.grid(axis='y',alpha=.13);ax.grid(axis='x',visible=False)
    ax.text(.5,-.23,'Compare variants within each track.\nThe tracks use different query and reference populations.',
        transform=ax.transAxes,ha='center',va='top',fontsize=9,color='#555555')
    fig.supxlabel('Exposed development results, snapshot '+reg['snapshot_utc'][:16].replace('T',' ')+' UTC. Point estimates; paired intervals are in the linked reports.\n'
        'Recall uses unchanged source-top15 mass denominators. The10M panel contains2M fitted and8M unseen references. Purple voxel row is a separate3D result.',fontsize=10)
    for ext in ['png','svg','pdf']:fig.savefig(ROOT/'delivery'/f'frontier-v3.{ext}',dpi=180)
    plt.close(fig)
    with(ROOT/'delivery/frontier-v3.csv').open('w',newline='')as f:
        w=csv.writer(f);w.writerow(['group','label','panel','variant','track','B15_percent','B250_percent','B2000_percent','source_path','sha256'])
        for r in records:w.writerow([r['group'],r.get('label',''),r.get('panel',''),r.get('variant',''),r.get('track',''),*[100*v for v in r['recall']],r['binding']['path'],r['binding']['sha256']])
    write(ROOT/'reports/frontier-figure-v3.json',dict(status='complete',records=records,registration=bind(rp),source=bind(Path(__file__)),completed_utc=now()))
    print('FRONTIER V3 READY',flush=True)


if __name__=='__main__':run()
