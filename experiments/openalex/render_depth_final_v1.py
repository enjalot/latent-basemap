"""Render every deeper-head validation milestone and matched anchor diagnostic."""
from pathlib import Path
import datetime as dt
import hashlib,json,shutil
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

C=Path('/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017')
S=C/'identity-depth-training-v2';D=C/'depth-anchor-diagnostic-v1';OUT=C/'depth-final-figures-v1'
def read(p):return json.loads(p.read_text())
def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def run():
    summary=read(S/'summary.json');audit=read(S/'result-audit.json');terminal=read(S/'terminal.json')
    assert summary['status']==terminal['status']=='complete' and audit['status']=='passed'
    assert audit['summary_sha256']==terminal['summary_sha256']==sha(S/'summary.json')
    diag=read(D/'summary.json');da=read(D/'result-audit.json')
    assert diag['status']=='complete' and da['status']=='passed' and da['summary_sha256']==sha(D/'summary.json')
    assert read(D/'terminal.json')['status']=='complete' and len(diag['records'])==4
    records=[]
    for d in [2,3]:
        for kernel in ['native','student']:
            name=f'{d}d-{kernel}-high-depth'
            for m in [50000,100000]:
                p=S/f'scores/{name}/u{m:06d}/complete.json';v=read(p)
                assert v['status']=='complete' and v['checkpoint_audit']['status']=='passed'
                assert v['projection_audit']['status']=='passed'
                values=p.parent/'bounded/metrics.f64.npy';assert sha(values)==v['results']['bounded']['metrics_sha256']
                means=np.load(values).mean(0)
                np.testing.assert_allclose(means,v['results']['bounded']['mean'],atol=2e-14,rtol=0)
                records.append({'case':name,'milestone':m,'mean':means.tolist(),'score_sha256':sha(p),
                    'checkpoint_sha256':v['checkpoint_audit']['checkpoint_sha256']})
    OUT.mkdir(exist_ok=False);shutil.copy2(__file__,OUT/'render.py')
    colors={'native':'#bd6b23','student':'#377dab'};metrics=[0,4,2,7]
    titles=['Tight recovery · 250K refs','Tight recovery · 2M refs','Within 2,000 · 250K refs','Within 16,000 · 2M refs']
    fig,axes=plt.subplots(2,4,figsize=(15,7))
    for row,d in enumerate([2,3]):
        for col,metric in enumerate(metrics):
            ax=axes[row,col]
            for kernel,color in colors.items():
                points=[v for v in records if v['case']==f'{d}d-{kernel}-high-depth']
                xs=[0]+[v['milestone']/1000 for v in points]
                ys=[summary['means'][f'{d}d-direct300K'][metric]]+[v['mean'][metric] for v in points]
                ax.plot(xs,100*np.array(ys),'o-',color=color,label=f'Deeper · {kernel}',markersize=4)
                ax.axhline(100*summary['means'][f'{d}d-{kernel}-high'][metric],color=color,
                    linestyle=':',label=f'Smaller 100K · {kernel}')
            ax.axhline(100*summary['means'][f'{d}d-support4M'][metric],color='#222222',linestyle='--',label='Retained 4M affine')
            ax.set_title(f'{d}D · {titles[col]}',fontsize=10);ax.set_xlim(-2,102);ax.set_xticks([0,50,100]);ax.grid(alpha=.2)
            if row==1:ax.set_xlabel('Additional updates from native 300K (thousands)',fontsize=8)
            if col==0:ax.set_ylabel('Source-neighbor recovery (%)')
    handles,labels=axes[0,0].get_legend_handles_labels()
    fig.legend(handles,labels,loc='lower center',ncols=5,bbox_to_anchor=(.5,.055),fontsize=9)
    fig.suptitle('Identity-initialized extra layer · all four fixed m500 endpoints',fontsize=13)
    fig.text(.5,.025,'50K is descriptive; selection uses the fixed 100K family. Added parameters change global clipping. Reused development data.',ha='center',fontsize=9)
    fig.tight_layout(rect=(0,.11,1,.94))
    for ext in ['png','svg']:fig.savefig(OUT/f'validation-curves.{ext}',dpi=160)
    plt.close(fig)
    budgets=np.array([15,30,50,100,250,500,1000,2000,16000]);fig,axes=plt.subplots(2,2,figsize=(11.6,7.4),sharex=True,sharey=True)
    anchor=[]
    for row,d in enumerate([2,3]):
        for col,group in enumerate(['training','unseen']):
            ax=axes[row,col]
            for kernel,color in colors.items():
                name=f'{d}d-{kernel}-high-depth';rec=diag['records'][name];path=D/f'scores/{name}-recall.f64.npy'
                assert sha(path)==rec['recall_sha256'];values=np.load(path);section=values[:512] if group=='training' else values[512:]
                ys=section.mean(0);np.testing.assert_allclose(ys,rec['mean'][group],atol=1e-14,rtol=0)
                ax.plot(budgets,100*ys,'o-',color=color,label=f'Deeper · {kernel}',markersize=3)
                ax.plot(budgets,100*np.array(rec['matched_smaller_mean'][group]),':',color=color,label=f'Smaller · {kernel}')
                anchor.append({'dimension':d,'group':group,'case':name,'means':ys.tolist(),'recall_sha256':sha(path)})
            for kind,style,label in [('native','-.','Native 300K'),('refined','--','Short t-SNE / affine unseen')]:
                ax.plot(budgets,100*np.array(diag['control_records'][f'{kind}-{d}d'][f'{group}_recall']),style,color='#333333',label=label)
            ax.set_xscale('log');ax.set_ylim(0,102);ax.grid(alpha=.2)
            ax.set_title(f'{d}D · '+('512 actual training anchors' if group=='training' else '512 distinct unseen papers'))
            if row==1:ax.set_xlabel('Map-neighbor budget (log scale)')
            if col==0:ax.set_ylabel('Source-neighbor recovery (%)')
    handles,labels=axes[0,0].get_legend_handles_labels()
    fig.legend(handles,labels,loc='lower center',ncols=3,bbox_to_anchor=(.5,.06),fontsize=9)
    fig.suptitle('Does adding depth improve fitted-anchor neighborhoods?',fontsize=13)
    fig.text(.5,.035,'Same 1,999,488 training references; training queries excluded. Raw heads; short t-SNE uses affine placement for unseen papers.',ha='center',fontsize=8)
    fig.text(.5,.014,'Different training and unseen query cohorts. Descriptive comparison; no causal generalization-gap claim.',ha='center',fontsize=9)
    fig.tight_layout(rect=(0,.15,1,.94))
    for ext in ['png','svg']:fig.savefig(OUT/f'anchor-neighborhoods.{ext}',dpi=160)
    plt.close(fig)
    data={'utc':dt.datetime.now(dt.timezone.utc).isoformat(),'validation':records,'anchors':anchor,
        'summary_sha256':sha(S/'summary.json'),'audit_sha256':sha(S/'result-audit.json'),
        'diagnostic_summary_sha256':sha(D/'summary.json'),'diagnostic_audit_sha256':sha(D/'result-audit.json'),
        'source_sha256':sha(OUT/'render.py'),'final_test_queries_used':False}
    (OUT/'plot-data.json').write_text(json.dumps(data,indent=2)+'\n')
    (OUT/'render-receipt.json').write_text(json.dumps({'files':{p.name:sha(p) for p in OUT.iterdir()},
        'visual_review_pending':True,'scores_changed':False},indent=2)+'\n')
    print(OUT)

if __name__=='__main__':run()
