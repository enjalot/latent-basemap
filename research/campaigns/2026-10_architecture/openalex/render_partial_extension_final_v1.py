"""Plot all four extension endpoints and their fixed prior-placement controls."""
from pathlib import Path
from datetime import datetime,timezone
import hashlib,json,shutil
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

C=Path('/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017')
S=C/'partial-dose-extension-v1';OUT=C/'partial-extension-final-figures-v1'


def read(p):return json.loads(p.read_text())
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def run():
    summary=read(S/'summary.json');audit=read(S/'result-audit.json');review=read(S/'post-completion-review-v1.json')
    assert read(S/'production-terminal.json')['status']==summary['status']=='complete'
    assert audit['status']==review['status']=='passed'
    assert audit['summary_sha256']==review['summary_sha256']==sha(S/'summary.json')
    assert not OUT.exists()
    records=[];fig,axes=plt.subplots(2,4,figsize=(15,7.4))
    metrics=[0,4,2,7];titles=['Tight recovery · 250K references','Tight recovery · 2M references',
        'Within 2,000 · 250K references','Within 16,000 · 2M references']
    for row,d in enumerate([2,3]):
        xs=[50,100,150] if d==2 else [10,20,30]
        prior=np.array(summary['parent_means'][f'{d}d-priorPartial'])
        retained=np.array(summary['parent_means'][f'{d}d-support4M'])
        ys=[prior]
        for steps in xs[1:]:
            name=f'{d}d-i{steps:05d}';p=S/f'scores/{name}/complete.json';record=read(p)
            assert record['status']=='complete'
            np.testing.assert_allclose(record['means'],summary['means'][name],atol=2e-14,rtol=0)
            ys.append(record['means']);records.append({'case':name,'mean':record['means'],'score_sha256':sha(p)})
        ys=np.array(ys)
        selected=review['selected_exploratory_development_maps'][str(d)]
        selected_steps=int(selected['key'].split('-i')[1])
        for col,m in enumerate(metrics):
            ax=axes[row,col]
            ax.plot(xs,100*ys[:,m],'o-',color='#336cba',label='Continued placement',markersize=4)
            ax.axhline(100*prior[m],color='#777777',linestyle=':',label='Prior selected placement')
            ax.axhline(100*retained[m],color='#222222',linestyle='--',label='4M affine')
            ax.scatter(selected_steps,100*selected['mean'][m],marker='*',s=100,c='#c17520',zorder=5,label='Selected after full checks')
            ax.set_xticks(xs);ax.set_title(f'{d}D · {titles[col]}',fontsize=9)
            ax.grid(alpha=.18);ax.spines[['top','right']].set_visible(False)
            if row==1:ax.set_xlabel('Cumulative conditional-placement updates')
            if col==0:ax.set_ylabel('Source-neighbor recovery (%)')
    handles,labels=axes[0,0].get_legend_handles_labels()
    fig.legend(handles,labels,loc='lower center',ncols=4,bbox_to_anchor=(.5,.065),fontsize=9)
    fig.suptitle('Placement dose: more 2D refinement and intermediate 3D refinement',fontsize=14)
    fig.text(.5,.038,'Both new endpoints per dimension were fixed before fitting. Coordinates, gains and momentum resume from the selected parent.',ha='center',fontsize=9)
    fig.text(.5,.016,'Exploratory selection on reused development queries. All three controls, nine metrics, cohorts and movement bounds must pass.',ha='center',fontsize=9)
    fig.tight_layout(rect=(0,.13,1,.95));OUT.mkdir();shutil.copy2(__file__,OUT/'render.py')
    for ext in ['png','svg']:fig.savefig(OUT/f'validation-curves.{ext}',dpi=170)
    plt.close(fig)
    data={'utc':datetime.now(timezone.utc).isoformat(),'records':records,'summary_sha256':sha(S/'summary.json'),
        'review_sha256':sha(S/'post-completion-review-v1.json'),'selected':review['selected_exploratory_development_maps'],
        'source_sha256':sha(OUT/'render.py'),'final_test_queries_used':False}
    (OUT/'plot-data.json').write_text(json.dumps(data,indent=2)+'\n')
    (OUT/'render-receipt.json').write_text(json.dumps({'files':{p.name:sha(p) for p in OUT.iterdir()},
        'visual_review_pending':True,'scores_changed':False},indent=2)+'\n')
    print(OUT)


if __name__=='__main__':run()
