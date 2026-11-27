"""Export dose curves, full recovery and separate training-coordinate diagnostics."""
import csv
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from coordinate_common import *

def run():
    qualify(False);guard(window()['deadline_timestamp'])
    summary=read(STUDY/'summary.json');audit=read(STUDY/'result-audit.json')
    assert audit['status']=='passed';checked(STUDY/'summary.json',audit['summary_sha256'])
    out=STUDY/'figures-v1';out.mkdir(exist_ok=False)
    fig,axes=plt.subplots(2,2,figsize=(12,8))
    colors=['#dfb453','#d77929','#a83837']
    for row,d in enumerate([2,3]):
        for col,panel in enumerate(['original250k','density2m']):
            ax=axes[row,col];budgets=[15,30,50,100,250,500,1000,2000] if col==0 else [15,250,2000,16000]
            for name,color,folder in [('Direct native300K','#555555',C/f'native-local-cap-v1/control-{d}d'),
                ('Registered t-SNE affine incumbent','#347aa5',paths(d)['incumbent_scores'])]:
                ax.plot(budgets,np.array(read(folder/panel/'score.json')['recall'])*100,marker='o',label=name,color=color)
            for n,color in zip(MILESTONES,colors):
                folder=STUDY/f'scores/{d}d/u{n:07d}/affine'
                ax.plot(budgets,np.array(read(folder/panel/'score.json')['recall'])*100,marker='o',label=f'Free coordinates + affine: {n//1000}K',color=color)
            ax.set_xscale('log');ax.set_ylim(0,100);ax.set_xticks(budgets,[f'{b:,}' for b in budgets],rotation=35)
            ax.set_title(f'{d}D · '+('250K' if col==0 else '2M')+' unseen references')
            ax.set_xlabel('Map candidates inspected');ax.set_ylabel('Source-neighbor recall (%)');ax.grid(alpha=.2);ax.legend(fontsize=8)
    fig.suptitle('Native pair loss with free anchor coordinates and bounded transfer')
    fig.text(.5,.012,'Fresh coordinate optimizer and unchanged pair sampler/loss · Reused development queries · No full-corpus projection',ha='center',fontsize=9)
    fig.tight_layout(rect=(0,.035,1,.96))
    for ext in ['png','svg']:fig.savefig(out/f'recovery.{ext}',dpi=180)
    plt.close(fig)
    fig,axes=plt.subplots(2,2,figsize=(12,7))
    for row,d in enumerate([2,3]):
        for col,idx in enumerate([0,4]):
            ax=axes[row,col]
            for control,color in zip(CONTROLS,['#555555','#347aa5','#17856c']):
                records=[next(c for c in summary['comparisons'] if c['dimension']==d and c['additional_updates']==n)['controls'][control] for n in MILESTONES]
                y=np.array([r['difference'][idx] for r in records])*100
                bounds=np.array([r['family95_intervals'][idx] for r in records])*100
                x=np.array(MILESTONES)/1000
                ax.vlines(x,bounds[:,0],bounds[:,1],color=color,lw=1.5)
                ax.plot(x,y,marker='o',label=f'vs {control}',color=color)
            ax.axhline(0,color='#888',lw=1);ax.set_xlabel('Additional native minibatches (thousands)');ax.set_ylabel('B15 difference (percentage points)')
            ax.set_title(f'{d}D · '+('250K' if col==0 else '2M')+' unseen references');ax.grid(alpha=.2);ax.legend(fontsize=9)
    fig.suptitle('Simultaneous 162-contrast intervals');fig.tight_layout(rect=(0,0,1,.95))
    for ext in ['png','svg']:fig.savefig(out/f'tight-dose.{ext}',dpi=180)
    plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(12,5))
    for ax,d in zip(axes,[2,3]):
        first=summary['training_diagnostics'][f'{d}d-u{MILESTONES[0]:07d}'];budgets=first['budgets']
        ax.plot(budgets,np.array(first['initial_native_recall'])*100,color='#555555',marker='o',label='Initial native anchors')
        for n,color in zip(MILESTONES,colors):
            r=summary['training_diagnostics'][f'{d}d-u{n:07d}']
            ax.plot(budgets,np.array(r['free_coordinate_recall'])*100,color=color,marker='o',label=f'Free coordinates: {n//1000}K')
        ax.set_xscale('log');ax.set_ylim(0,100);ax.set_title(f'{d}D actual anchor layout');ax.set_xlabel('Map candidates inspected')
        ax.set_ylabel('Source-neighbor recall (%)');ax.grid(alpha=.2);ax.legend(fontsize=9)
    fig.suptitle('Descriptive training-coordinate diagnostic')
    fig.text(.5,.012,'512 training queries excluded from 1,999,488 training references · No interpolation · Not a capacity ceiling or selection test',ha='center',fontsize=9)
    fig.tight_layout(rect=(0,.035,1,.96))
    for ext in ['png','svg']:fig.savefig(out/f'training-diagnostic.{ext}',dpi=180)
    plt.close(fig)
    with (out/'contrasts.csv').open('w',newline='') as f:
        writer=csv.writer(f);writer.writerow(['dimension','updates','control','metric','difference','family95_low','family95_high'])
        for comparison in summary['comparisons']:
            for control,r in comparison['controls'].items():
                for metric,delta,ci in zip(METRICS,r['difference'],r['family95_intervals']):
                    writer.writerow([comparison['dimension'],comparison['additional_updates'],control,metric,delta,*ci])
    write_json(out/'plot-data.json',summary)
    write_json(out/'complete.json',{'status':'complete','completed_utc':now(),'summary_sha256':sha256(STUDY/'summary.json'),
        'audit_sha256':sha256(STUDY/'result-audit.json'),'files':{p.name:sha256(p) for p in out.iterdir()},
        'manual_visual_review_pending':True,'final_test_queries_used':False})

if __name__=='__main__':run()
