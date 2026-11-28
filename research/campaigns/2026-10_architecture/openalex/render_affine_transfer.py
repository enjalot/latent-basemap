"""Audited recovery curves and tight-change intervals for the affine transfer."""
import csv
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from affine_transfer_common import *


def run():
    qualify(False);guard(window()['deadline_timestamp'],2)
    summary=read(STUDY/'summary.json');audit=read(STUDY/'result-audit.json')
    assert audit['status']=='passed';checked(STUDY/'summary.json',audit['summary_sha256'])
    out=STUDY/'figures-v1';out.mkdir(exist_ok=False)
    fig,axes=plt.subplots(2,2,figsize=(12,9))
    for column,(panel,budgets,index) in enumerate([('original250k',[15,30,50,100,250,500,1000,2000],0),('density2m',[15,250,2000,16000],4)]):
        ax=axes[0,column]
        for label,folder,color in [('Direct native300K',C/'native-local-cap-v1/control-2d','#555555'),
                ('50-step translation',PRIOR/'scores/i00050-uncapped','#347aa5'),
                ('Local linear ridge0.1',STUDY/'scores/ridge010','#9b589e'),
                ('Local linear ridge1',STUDY/'scores/ridge100','#d98224')]:
            ax.plot(budgets,np.array(read(folder/panel/'score.json')['recall'])*100,marker='o',color=color,label=label)
        ax.set_xscale('log');ax.set_ylim(0,100);ax.set_xticks(budgets,[f'{b:,}' for b in budgets],rotation=35)
        ax.set_title(('250K' if column==0 else '2M')+' references')
        ax.set_xlabel('Map candidates inspected');ax.set_ylabel('Source-neighbor recall (%)');ax.grid(alpha=.2);ax.legend(fontsize=9)
        ax=axes[1,column];labels=[]
        for j,candidate in enumerate(summary['candidates']):
            for k,control in enumerate(['direct','translation']):
                row=candidate['controls'][control];y=2*j+k
                estimate=100*row['difference'][index];lo,hi=np.array(row['family95_intervals'][index])*100
                color=['#9b589e','#d98224'][j]
                ax.plot([lo,hi],[y,y],color=color,lw=2)
                ax.scatter([estimate],[y],color=color,marker='o' if k==0 else 'D')
                labels.append(candidate['name']+' vs '+control)
        ax.axvline(0,color='#777',lw=1);ax.set_yticks(range(4),labels);ax.invert_yaxis();ax.grid(axis='x',alpha=.2)
        ax.set_xlabel('B15 change (percentage points)');ax.set_title('Simultaneous36-contrast intervals')
    fig.suptitle('Fixed50-step refinement: local linear displacement versus translation',fontsize=14)
    fig.text(.5,.025,'2D development queries · Same anchors and source lookup · No new training\n'
        'Screen requires +1 pp vs direct and +0.5 pp vs translation on both panels, positive lower bounds and retention.',ha='center',fontsize=10)
    fig.tight_layout(rect=(0,.09,1,.95))
    for ext in ['png','svg']:fig.savefig(out/f'affine-transfer.{ext}',dpi=180)
    plt.close(fig)
    with (out/'contrasts.csv').open('w',newline='') as f:
        writer=csv.writer(f);writer.writerow(['candidate','control','metric','difference','family95_low','family95_high'])
        for candidate in summary['candidates']:
            for control,row in candidate['controls'].items():
                for metric,delta,ci in zip(METRICS,row['difference'],row['family95_intervals']):
                    writer.writerow([candidate['name'],control,metric,delta,*ci])
    write_json(out/'plot-data.json',summary)
    write_json(out/'complete.json',{'status':'complete','completed_utc':now(),
        'summary_sha256':sha256(STUDY/'summary.json'),'audit_sha256':sha256(STUDY/'result-audit.json'),
        'files':{p.name:sha256(p) for p in out.iterdir()},'manual_visual_review_pending':True,'final_test_queries_used':False})


if __name__=='__main__':
    run()
