"""Show loading savings and paired precision uncertainty on unchanged panels."""
from .common import *
import numpy as np
import csv
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def run():
    rp=ROOT/'registrations/hierarchy-frontier-figure-v2.json';reg=read(rp)
    fig,axes=plt.subplots(1,3,figsize=(16,6.3),sharey=True)
    fig.subplots_adjust(left=.065,right=.99,bottom=.28,top=.82,wspace=.07)
    fig.suptitle('Adaptive hierarchy reduces loading with small precision tradeoffs',fontsize=18,fontweight='bold')
    records=[]
    for ax,group in zip(axes,reg['groups']):
        readout=read(group['readout']);parent=read(group['parent_loading'])['loaded_references']['mean']
        ax.axhline(0,color='#999999',lw=1)
        ax.scatter([0],[0],s=48,color='#777777',label='Parent 256')
        for item in group['items']:
            rows=[row for row in readout['records'] if row['identity']['model']==item['model'] and row['identity']['placement']=='micro_source10']
            assert len(rows)==1;row=rows[0];comparison=row['comparisons']['parent_source10']
            loading=read(item['loading'])
            mean=loading['reference_loading'][group['panel']]['mean'] if item['loading_kind']=='fit' else loading['loaded_references']['mean']
            saving=100*(1-mean/parent);value=100*comparison['difference'][0];lo,hi=np.array(comparison['ci95'][0])*100
            ax.errorbar(saving,value,yerr=[[value-lo],[hi-value]],fmt='o',markersize=7,capsize=4,color=item['color'],label=item['label'])
            records.append(dict(panel=group['panel'],label=item['label'],model=item['model'],mean_loaded_references=mean,
                parent_loaded_references=parent,loading_reduction_percent=saving,B15_difference_pp=value,B15_ci95_pp=[lo,hi],
                recall=row['global_recall'][:3],readout=bind(group['readout']),loading=bind(item['loading'])))
        ax.set_title(group['title'],fontsize=12,fontweight='bold')
        ax.set_xlim(-3,52);ax.set_ylim(-.43,.43);ax.set_xticks([0,10,20,30,40,50])
        ax.set_xlabel('Mean references loaded per query tile: reduction (%)',fontsize=9)
        ax.spines[['top','right']].set_visible(False);ax.grid(alpha=.15)
        ax.text(.5,-.19,f'Parent loads {parent:,.0f} references per query tile',transform=ax.transAxes,ha='center',fontsize=9,color='#555555')
    axes[0].set_ylabel('Recall@15 change versus parent (percentage points)')
    handles,labels=axes[-1].get_legend_handles_labels();fig.legend(handles,labels,loc='lower center',bbox_to_anchor=(.5,.085),ncol=4,frameon=False)
    fig.supxlabel('Source-based offsets in every method; fixed 2M support. Error bars: 95% paired family bootstrap, exploratory and not selection-adjusted.\n'
        'The 10M panel mixes 2M fitted and 8M unseen references. Global recall can recover neighbors across tile boundaries.',fontsize=9,y=.012)
    for ext in ('png','svg','pdf'): fig.savefig(ROOT/'delivery'/f'hierarchy-frontier-v2.{ext}',dpi=180)
    plt.close(fig)
    with (ROOT/'delivery/hierarchy-frontier-v2.csv').open('w',newline='') as handle:
        writer=csv.writer(handle);writer.writerow(['panel','label','loaded_references','parent_loaded','loading_reduction_percent','B15_percent','B250_percent','B2000_percent','B15_delta_pp','paired_lower_pp','paired_upper_pp','readout_path'])
        for row in records: writer.writerow([row['panel'],row['label'],row['mean_loaded_references'],row['parent_loaded_references'],row['loading_reduction_percent'],*[100*v for v in row['recall']],row['B15_difference_pp'],*row['B15_ci95_pp'],row['readout']['path']])
    write(ROOT/'reports/hierarchy-frontier-figure-v2.json',dict(status='complete',records=records,registration=bind(rp),source=bind(Path(__file__)),completed_utc=now()))
    print('HIERARCHY FRONTIER FIGURE COMPLETE',flush=True)


if __name__ == '__main__':
    run()
