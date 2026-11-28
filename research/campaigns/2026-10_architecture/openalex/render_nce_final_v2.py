from pathlib import Path
import datetime as dt
import hashlib,json,shutil
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

C=Path('/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017')
S=C/'nce-kernel-noise-training-v1'
OUT=C/'nce-final-figures-v2'
def read(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
audit=read(S/'result-audit.json')
assert audit['status']=='passed' and audit['summary_sha256']==sha(S/'summary.json')
assert read(S/'terminal.json')['status']=='complete'
prior=read(C/'support4m-refinement-v2/summary.json')
controls={str(d):{k:prior['means'][str(d)][k] for k in ['direct','affine']} for d in [2,3]}
records=[];missing=[]
for d in [2,3]:
    for kernel in ['native','student']:
        for ratio in ['low','high']:
            case=f'{d}d-{kernel}-{ratio}'
            for milestone in [50000,100000]:
                p=S/f'scores/{case}/u{milestone:06d}/complete.json'
                audit=C/f'nce-kernel-noise-checkpoint-audit-v1/{case}-u{milestone:06d}.json'
                if not p.exists() or not audit.exists():
                    missing.append([case,milestone]);continue
                v=read(p);a=read(audit)
                assert v['status']=='complete' and v['projection_audit']['status']=='passed' and a['status']=='passed'
                values=p.parent/'bounded/metrics.f64.npy'
                assert sha(values)==v['results']['bounded']['metrics_sha256']
                means=np.load(values).mean(0)
                np.testing.assert_allclose(means,v['results']['bounded']['mean'],atol=2e-14,rtol=0)
                records.append({'case':case,'milestone':milestone,'mean':means.tolist(),
                    'score_sha256':sha(p),'checkpoint_audit_sha256':sha(audit)})
assert not missing and len(records)==16
OUT.mkdir(exist_ok=False);shutil.copy2(__file__,OUT/'render.py')
metrics=[0,4,2,7]
titles=['Tight recovery · 250K refs','Tight recovery · 2M refs','Within2,000 · 250K refs','Within16,000 · 2M refs']
colors={'native-low':'#bd6b23','native-high':'#c24250','student-low':'#377dab','student-high':'#7953a4'}
fig,axes=plt.subplots(2,4,figsize=(15,7))
for row,d in enumerate([2,3]):
    for col,metric in enumerate(metrics):
        ax=axes[row,col]
        for key,color in colors.items():
            points=[v for v in records if v['case']==f'{d}d-{key}']
            xs=[0]+[v['milestone']/1000 for v in points]
            ys=[100*controls[str(d)]['direct'][metric]]+[100*v['mean'][metric] for v in points]
            label=key.replace('-low',' · m≈9').replace('-high',' · m500')
            ax.plot(xs,ys,'o-',color=color,label=label,markersize=4,linewidth=1.5)
        ax.axhline(100*controls[str(d)]['direct'][metric],color='#888888',linestyle=':',label='Native300K')
        ax.axhline(100*controls[str(d)]['affine'][metric],color='#222222',linestyle='--',label='Retained4M affine')
        ax.set_title(f'{d}D · {titles[col]}',fontsize=10)
        ax.set_xlim(-2,102);ax.set_xticks([0,50,100]);ax.grid(alpha=.2)
        if row==1:ax.set_xlabel('Additional NCE updates from 300K (thousands)',fontsize=8)
        if col==0:ax.set_ylabel('Source-neighbor recovery (%)')
handles,labels=axes[0,0].get_legend_handles_labels()
fig.legend(handles,labels,loc='lower center',ncols=6,bbox_to_anchor=(.5,.048),fontsize=9)
stamp=dt.datetime.now(dt.timezone.utc).isoformat()
fig.suptitle('NCE validation curves — all eight final endpoints audited at '+stamp[:16].replace('T',' ')+' UTC',fontsize=13)
fig.text(.5,.022,'All 16 checkpoints audited. 50K is descriptive; promotion uses the fixed 100K family. Reused development queries.',ha='center',fontsize=9)
fig.tight_layout(rect=(0,.105,1,.94))
for ext in ['png','svg']:fig.savefig(OUT/f'validation-curves.{ext}',dpi=160)
plt.close(fig)
data={'status':'complete_audited_validation_curves','utc':stamp,'source_sha256':sha(OUT/'render.py'),
      'control_summary_sha256':sha(C/'support4m-refinement-v2/summary.json'),'controls':controls,'records':records,
      'missing_checkpoints':missing,'summary_sha256':sha(S/'summary.json'),'result_audit_sha256':sha(S/'result-audit.json'),'curve_milestones_not_selected':True,'final_test_queries_used':False}
(OUT/'plot-data.json').write_text(json.dumps(data,indent=2)+'\n')
print(json.dumps({'output':str(OUT),'audited_milestones':len(records),'complete_100K_endpoints':sum(v['milestone']==100000 for v in records),'missing':missing}))

# Actual fitted-anchor neighborhoods versus a distinct unseen cohort.
D=C/'nce-anchor-diagnostic-v1'
diag=read(D/'summary.json');da=read(D/'result-audit.json')
assert diag['status']=='complete' and da['status']=='passed'
assert da['summary_sha256']==sha(D/'summary.json') and len(diag['records'])==8
fig,axes=plt.subplots(2,2,figsize=(11.6,7.4),sharex=True,sharey=True)
budgets=np.array([15,30,50,100,250,500,1000,2000,16000])
anchor_data=[]
for row,d in enumerate([2,3]):
    for col,group in enumerate(['training','unseen']):
        ax=axes[row,col]
        for key,color in colors.items():
            name=f'{d}d-{key}';rec=diag['records'][name]
            path=D/f'scores/{name}-recall.f64.npy'
            assert sha(path)==rec['recall_sha256']
            arr=np.load(path);part=arr[:512] if group=='training' else arr[512:]
            ys=part.mean(0)
            np.testing.assert_allclose(ys,rec['mean'][group],atol=1e-14,rtol=0)
            ax.plot(budgets,100*ys,'o-',color=color,label=key.replace('-low',' · m≈9').replace('-high',' · m500'),markersize=3)
            anchor_data.append({'dimension':d,'group':group,'case':name,'means':ys.tolist(),'recall_sha256':sha(path)})
        for kind,style,label in [('native',':','Native300K'),('refined','--','Short t-SNE / affine unseen')]:
            ys=diag['control_records'][f'{kind}-{d}d'][f'{group}_recall']
            ax.plot(budgets,100*np.array(ys),style,color='#333333',label=label)
        ax.set_xscale('log');ax.set_ylim(0,102);ax.grid(alpha=.2)
        ax.set_title(f'{d}D · '+('512 actual training anchors' if group=='training' else '512 distinct unseen papers'))
        if row==1:ax.set_xlabel('Map-neighbor budget (log scale)')
        if col==0:ax.set_ylabel('Source-neighbor recovery (%)')
handles,labels=axes[0,0].get_legend_handles_labels()
fig.legend(handles,labels,loc='lower center',ncols=6,bbox_to_anchor=(.5,.055),fontsize=9)
fig.suptitle('NCE head neighborhoods on fitted anchors and unseen papers',fontsize=13)
fig.text(.5,.028,'Same 1,999,488 training references; queried training anchors are excluded. Short t-SNE uses affine placement for unseen papers.',ha='center',fontsize=9)
fig.text(.5,.008,'Raw NCE heads · Distinct query cohorts · Descriptive diagnostic, not a causal generalization-gap estimate',ha='center',fontsize=9)
fig.tight_layout(rect=(0,.115,1,.94))
for ext in ['png','svg']:fig.savefig(OUT/f'anchor-neighborhoods.{ext}',dpi=160)
plt.close(fig)
(OUT/'anchor-plot-data.json').write_text(json.dumps({'summary_sha256':sha(D/'summary.json'),
    'audit_sha256':sha(D/'result-audit.json'),'budgets':budgets.tolist(),'records':anchor_data,
    'control_records':diag['control_records'],'final_test_queries_used':False},indent=2)+'\n')
(OUT/'render-receipt.json').write_text(json.dumps({'utc':dt.datetime.now(dt.timezone.utc).isoformat(),
    'source_sha256':sha(OUT/'render.py'),'files':{p.name:sha(p) for p in OUT.iterdir() if p.suffix in ['.png','.svg','.json']},
    'visual_review_pending':True,'scores_changed':False},indent=2)+'\n')
