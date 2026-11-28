"""Two dimensions' full recovery curves and prespecified tight contrasts."""
import csv
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scale_common import *

def run():
    qualify(False);guard(window()['deadline_timestamp'])
    summary=read(STUDY/'summary.json');audit=read(STUDY/'result-audit.json')
    assert audit['status']=='passed';checked(STUDY/'summary.json',audit['summary_sha256'])
    out=STUDY/'figures-v1';out.mkdir(exist_ok=False)
    labels=['Direct native300K','Retained p100 affine','New translation + cap5','New bounded affine']
    colors=['#555555','#347aa5','#17856c','#d98224']
    fig,axes=plt.subplots(4,2,figsize=(13,17))
    for row,(case,d) in enumerate(CASES):
        key=case_key(case,d)
        for col,panel in enumerate(['original250k','density2m']):
            ax=axes[row,col];budgets=[15,30,50,100,250,500,1000,2000] if col==0 else [15,250,2000,16000]
            folders=[C/f'native-local-cap-v1/control-{d}d',paths(d)['incumbent_scores'],STUDY/f'scores/{key}/translation',STUDY/f'scores/{key}/affine']
            for label,color,folder in zip(labels,colors,folders):
                ax.plot(budgets,np.array(read(folder/panel/'score.json')['recall'])*100,marker='o',label=label,color=color)
            ax.set_xscale('log');ax.set_ylim(0,100);ax.set_xticks(budgets,[f'{b:,}' for b in budgets],rotation=35)
            ax.set_title(f'{case} · {d}D · '+('250K' if col==0 else '2M')+' references')
            ax.set_xlabel('Map candidates inspected');ax.set_ylabel('Source-neighbor recall (%)');ax.grid(alpha=.2);ax.legend(fontsize=9)
    fig.suptitle('Affinity scale with fixed bounded affine transfer')
    fig.text(.5,.015,'Same 2M anchors and k300 support · Fixed 50/200 steps · Reused development queries',ha='center',fontsize=10)
    fig.tight_layout(rect=(0,.04,1,.96))
    for ext in ['png','svg']:fig.savefig(out/f'recovery.{ext}',dpi=180)
    plt.close(fig)
    fig,axes=plt.subplots(4,2,figsize=(13,14))
    for row,comparison in enumerate(summary['comparisons']):
        for col,index in enumerate([0,4]):
            ax=axes[row,col]
            for k,control in enumerate(CONTROLS):
                record=comparison['controls'][control];lo,hi=np.array(record['family95_intervals'][index])*100
                ax.plot([lo,hi],[k,k],color=colors[3],lw=2);ax.scatter([record['difference'][index]*100],[k],color=colors[3])
            ax.axvline(0,color='#777',lw=1);ax.set_yticks(range(3),['vs direct','vs incumbent','vs new translation']);ax.invert_yaxis();ax.grid(axis='x',alpha=.2)
            ax.set_title(f"{comparison['case']} · {comparison['dimension']}D · "+('250K' if col==0 else '2M')+' references')
            ax.set_xlabel('B15 change (percentage points)')
    fig.suptitle('Simultaneous 108-contrast intervals')
    fig.tight_layout(rect=(0,0,1,.95))
    for ext in ['png','svg']:fig.savefig(out/f'tight-contrasts.{ext}',dpi=180)
    plt.close(fig)
    with (out/'contrasts.csv').open('w',newline='') as f:
        writer=csv.writer(f);writer.writerow(['affinity_case','dimension','control','metric','difference','family95_low','family95_high'])
        for comparison in summary['comparisons']:
            for control,record in comparison['controls'].items():
                for metric,delta,ci in zip(METRICS,record['difference'],record['family95_intervals']):
                    writer.writerow([comparison['case'],comparison['dimension'],control,metric,delta,*ci])
    write_json(out/'plot-data.json',summary)
    write_json(out/'complete.json',{'status':'complete','completed_utc':now(),'summary_sha256':sha256(STUDY/'summary.json'),
        'audit_sha256':sha256(STUDY/'result-audit.json'),'files':{p.name:sha256(p) for p in out.iterdir()},
        'manual_visual_review_pending':True,'final_test_queries_used':False})

if __name__=='__main__':run()
