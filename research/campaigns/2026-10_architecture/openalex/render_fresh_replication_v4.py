"""Show fixed-map recovery on fresh queries after independent review."""
from pathlib import Path
from datetime import datetime,timezone
import hashlib,json,shutil
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
C=Path('/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017')
S=C/'fresh-query-replication-v4';OUT=C/'fresh-query-replication-figures-v1'
def read(p):return json.loads(p.read_text())
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def run():
    assert not OUT.exists();summary=read(S/'summary.json');review=read(S/'post-completion-review-v1.json')
    assert review['status']=='passed' and review['summary_sha256']==sha(S/'summary.json')
    assert not summary['selection_changed'] and not summary['final_test_queries_used']
    records=[];fig,axes=plt.subplots(2,2,figsize=(12,8.8))
    colors={'native':'#777777','affine':'#008477','selected':'#165bb4','provider':'#202020'}
    legend={}
    for row,d in enumerate([2,3]):
        for col,(panel,budgets,columns) in enumerate([('250K references',[15,250,2000],[0,1,2]),('2M references',[15,250,2000,16000],[4,5,6,7])]):
            ax=axes[row,col]
            for kind in ['native','affine','selected']+(['provider'] if d==2 else []):
                name=f'{d}d-{kind}';mean=np.array(summary['means'][name]);ys=100*mean[columns]
                label={'native':'Native 300K','affine':'4M affine','selected':'Selected fixed placement','provider':'Supplied 2D atlas'}[kind]
                line,=ax.plot(budgets,ys,marker='s' if kind=='provider' else 'o',color=colors[kind],
                    linewidth=2 if kind=='selected' else 1.4,linestyle='--' if kind=='provider' else '-',label=label)
                legend.setdefault(label,line)
                records.append({'map':name,'reference_panel':panel,'budgets':budgets,'recall_percent':ys.tolist()})
            ax.set_xscale('log');ax.set_xticks(budgets,[f'{b:,}' for b in budgets]);ax.set_ylim(0,85)
            ax.set_xlabel('Map-neighbor budget');ax.set_ylabel('Source top-15 recovery (%)')
            ax.set_title(f'{d}D · {panel}');ax.grid(alpha=.18);ax.spines[['top','right']].set_visible(False)
            selected=summary['means'][f'{d}d-selected'][columns[0]]*100
            ax.text(.04,.95,f'Selected tight recovery: {selected:.2f}%',transform=ax.transAxes,va='top',fontsize=10)
    fig.suptitle('OpenAlex: fixed-map replication on 5,000 fresh queries',fontsize=16,y=.99)
    fig.legend(legend.values(),legend.keys(),loc='upper center',bbox_to_anchor=(.5,.947),ncol=4,frameon=False)
    verdict='; '.join(f'{d}D full replication screen: '+('PASS' if summary['replication_passes'][str(d)] else 'FAIL') for d in [2,3])
    fig.text(.5,.025,verdict+'\nSame reference populations; no tuning from these queries. Supplied-map fitting membership unknown. Reserved final5K remain sealed.',ha='center',fontsize=9)
    fig.tight_layout(rect=[0,.065,1,.90]);OUT.mkdir();shutil.copy2(__file__,OUT/'render.py')
    for suffix in ['png','svg']:fig.savefig(OUT/f'recovery-curves.{suffix}',dpi=170,facecolor='white')
    plt.close(fig)
    data={'utc':datetime.now(timezone.utc).isoformat(),'summary_sha256':sha(S/'summary.json'),
        'review_sha256':sha(S/'post-completion-review-v1.json'),'records':records,
        'replication_passes':summary['replication_passes'],'final_test_queries_used':False,'source_sha256':sha(Path(__file__))}
    (OUT/'plot-data.json').write_text(json.dumps(data,indent=2)+'\n')
    receipt={'files':{p.name:sha(p) for p in OUT.iterdir()},'visual_review_pending':True,'scores_changed':False}
    (OUT/'render-receipt.json').write_text(json.dumps(receipt,indent=2)+'\n')
    print(json.dumps({'output':str(OUT),'replication_passes':summary['replication_passes']}))
if __name__=='__main__':run()
