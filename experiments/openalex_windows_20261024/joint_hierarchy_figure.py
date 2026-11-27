"""Show loading and recall costs of the final additional hierarchy level."""
from .common import *
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import csv


def run():
    rp=ROOT/'registrations/joint-hierarchy-figure-v1.json';reg=read(rp);rows=[]
    for item in reg['items']:
        for key in ['report','fit']:assert bind(item[key]['path'])==item[key]
        readout=read(item['report']['path']);record=next(v for v in readout['records'] if v['name']==item['arm'])
        fit=read(item['fit']['path']);part=read(fit['partition']['path']);c=record['comparisons']['parent_coldloss']
        rows.append(dict(label=item['label'],leaves=part['realized_leaves'],loading=100*(1-fit['query_loaded_references']['ratio']),
            recall=record['global_recall'][:3],difference=np.array(c['difference'])*100,ci=np.array(c['ci95'])*100,report=item['report'],fit=item['fit']))
    fig,axes=plt.subplots(1,3,figsize=(16,5),sharey=True,gridspec_kw={'width_ratios':[1,1.2,1.2]},layout='constrained')
    y=np.arange(len(rows));colors=['#a4acb4','#748fa6','#338f91','#16605e']
    axes[0].barh(y,[v['loading'] for v in rows],color=colors,height=.55)
    axes[0].set_yticks(y,[f"{v['label']}\n{v['leaves']} leaves" for v in rows],fontsize=10);axes[0].invert_yaxis();axes[0].set_xlim(0,17)
    for i,v in enumerate(rows):axes[0].text(v['loading']+.3,i,f"{v['loading']:.2f}%",va='center',fontsize=10)
    axes[0].set_title('Mean tile loading saved');axes[0].set_xlabel('Reduction from 17,523 references (%)')
    for ax,index,title in [(axes[1],0,'Recall@15 change'),(axes[2],2,'Recall@2000 change')]:
        ax.axvline(0,color='#888',lw=1)
        for i,(v,color) in enumerate(zip(rows,colors)):
            point=v['difference'][index];lo,hi=v['ci'][index]
            ax.errorbar(point,i,xerr=[[max(0,point-lo)],[max(0,hi-point)]],fmt='o',color=color,capsize=4,ms=7)
        ax.set_title(title);ax.set_xlabel('Percentage points; paired 95% interval');ax.set_xlim(-.27,.045)
    for ax in axes:
        ax.spines[['top','right']].set_visible(False);ax.grid(axis='x',alpha=.15);ax.set_axisbelow(True)
    fig.suptitle('An extra level of tiles on the 28.79% joint 8M map',fontsize=18,fontweight='bold')
    fig.supxlabel('Zero additional optimizer updates. Source-loss limits choose splits; global recall is evaluated afterward.\nAll original 512 owners and 256 ancestors remain intact. Development intervals are pointwise, not selection-adjusted.',fontsize=10)
    out=ROOT/'delivery'
    for ext in ['png','svg','pdf']:fig.savefig(out/f'joint-hierarchy-frontier-v1.{ext}',dpi=180)
    plt.close(fig)
    with (out/'joint-hierarchy-frontier-v1.csv').open('w',newline='') as f:
        w=csv.writer(f);w.writerow(['policy','leaves','loading_reduction_percent','B15_percent','B250_percent','B2000_percent','B15_delta_pp','B15_lower_pp','B15_upper_pp','B2000_delta_pp','B2000_lower_pp','B2000_upper_pp'])
        for v in rows:w.writerow([v['label'],v['leaves'],v['loading'],*[100*x for x in v['recall']],v['difference'][0],*v['ci'][0],v['difference'][2],*v['ci'][2]])
    for v in rows:v['difference']=v['difference'].tolist();v['ci']=v['ci'].tolist()
    write(ROOT/'reports/joint-hierarchy-figure-v1.json',dict(status='complete',rows=rows,registration=bind(rp),source=bind(Path(__file__)),completed_utc=now()))
    print('JOINT HIERARCHY FIGURE COMPLETE',flush=True)

if __name__=='__main__':run()
