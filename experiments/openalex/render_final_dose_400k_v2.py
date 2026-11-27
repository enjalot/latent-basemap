"""Close the tracked native dose curves at the actual audited400K endpoint."""
from pathlib import Path
from datetime import datetime,timezone
import hashlib,json,shutil
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
C=Path('/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017');ROOT=C.parent.parent
OUT=C/'dose-final-400k-figures-v2'
def read(p):return json.loads(p.read_text())
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def run():
    assert not OUT.exists();sources={}
    def get(p):sources[str(p)]=sha(p);return read(p)
    initial=get(ROOT/'research/local-fidelity-v1/dose/comparison.json')
    old=get(C/'dose-curves.json');final=get(C/'dose-extension-400k-v1/summary.json')
    audit=get(C/'dose-extension-400k-v1/result-audit.json');decision=get(C/'dose-extension-400k-v1/post400-review-v1.json')
    assert audit['status']=='passed' and audit['summary_sha256']==sha(C/'dose-extension-400k-v1/summary.json')
    assert decision['summary_sha256']==sha(C/'dose-extension-400k-v1/summary.json')
    provider=get(C/'density-2m-v1/maps/provider/score.json')['original_250k_prefix']['recall']
    indices=[old['budgets'].index(k) for k in [15,250,2000]];data={}
    fig,axes=plt.subplots(2,3,figsize=(13,7.2));legend={}
    for row,d in enumerate([2,3]):
        records=[]
        for r in old['dimensions'][str(d)]:
            step=r['total_updates'];values=np.array(r['recall'])
            if step<50000:
                name=f'uniform-2000000-{d}d' if step==15000 else f'dose30k-{d}d'
                np.testing.assert_array_equal(values,initial['results'][name]['recall'])
            else:
                p=Path(r['score']);score=get(p);assert score['status']=='complete' and not score['final_test_queries_used']
                assert sha(p.parent/'recall.f64.npy')==score['recall_sha256']
                np.testing.assert_array_equal(values,score['recall'])
                np.testing.assert_allclose(np.load(p.parent/'recall.f64.npy').mean(0),values,atol=2e-14,rtol=0)
            records.append({'updates':step,'recall':values[indices].tolist()})
        assert [r['updates'] for r in records]==[15000,30000,50000,75000,100000,150000,200000,300000]
        np.testing.assert_array_equal(records[-1]['recall'],final['means'][f'{d}d-300k'][:3])
        records.append({'updates':400000,'recall':final['means'][f'{d}d-400k'][:3]});data[str(d)]=records
        x=[r['updates']/1000 for r in records];y=100*np.array([r['recall'] for r in records])
        for col,k in enumerate([15,250,2000]):
            ax=axes[row,col];line,=ax.plot(x,y[:,col],'o-',color='#007c83',linewidth=1.8,markersize=4,label='Unchanged native training')
            legend.setdefault('Unchanged native training',line)
            ax.scatter([400],[y[-1,col]],s=75,facecolors='none',edgecolors='#a95600',zorder=4)
            if d==2:
                line=ax.axhline(100*provider[col],linestyle='--',color='#333333',linewidth=1.2,label='Supplied 2D atlas')
                legend.setdefault('Supplied 2D atlas (2D panels only)',line)
            ax.set_title(f'{d}D · within {k:,} map neighbors');ax.set_xlabel('Successful updates (thousands)')
            ax.set_ylabel('Source top-15 recovery (%)');ax.set_xlim(0,420);ax.set_xticks([0,100,200,300,400]);ax.grid(alpha=.18)
            ax.spines[['top','right']].set_visible(False)
            ax.set_ylim(*[(0,18),(25,52),(54,71)][col])
            ax.annotate(f'{y[-1,col]:.2f}%',(400,y[-1,col]),xytext=(-4,9),textcoords='offset points',ha='right',fontsize=9)
    fig.suptitle('OpenAlex 2M: native training through 400K updates',fontsize=15,y=.99)
    fig.legend(legend.values(),legend.keys(),loc='upper center',bbox_to_anchor=(.5,.95),ncol=2,frameon=False)
    fig.text(.5,.025,'5K reused development queries · 250K fixed references · 1M unchanged updates not run\nFinal 100K gains are unresolved; 3D broader/cohort retention fails. Final test queries remain sealed.',ha='center',fontsize=9)
    fig.tight_layout(rect=[0,.07,1,.90]);OUT.mkdir();shutil.copy2(__file__,OUT/'render.py')
    for suffix in ['png','svg']:fig.savefig(OUT/f'constant-dose-through400k.{suffix}',dpi=170,facecolor='white')
    plt.close(fig)
    payload={'utc':datetime.now(timezone.utc).isoformat(),'dimensions':data,'budgets':[15,250,2000],
        'provider2D_only':provider,'sources_sha256':sources,'actual_final_native_updates':400000,
        'continued_to1M':False,'decision':decision,'source_sha256':sha(Path(__file__)),'final_test_queries_used':False}
    (OUT/'plot-data.json').write_text(json.dumps(payload,indent=2)+'\n')
    (OUT/'render-receipt.json').write_text(json.dumps({'files':{p.name:sha(p) for p in OUT.iterdir()},'visual_review_pending':True,'new_quality_computed':False},indent=2)+'\n')
    print(json.dumps({'output':str(OUT),'points_per_dimension':9,'last_update':400000}))
if __name__=='__main__':run()
