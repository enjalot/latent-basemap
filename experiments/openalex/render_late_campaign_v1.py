"""Render immutable late-study results, with source hashes and explicit endpoint scope."""
import argparse
from datetime import datetime,timezone
import hashlib
import json
from pathlib import Path
import shutil
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

C=Path('/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017')
METRICS=[0,4,2,7]
TITLES=['Tight recovery · 250K references','Tight recovery · 2M references',
        'Within 2,000 · 250K references','Within 16,000 · 2M references']


def read(p):return json.loads(p.read_text())
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def run(kind):
    continuation=kind=='continuation'
    study=C/('nce-weight-continuation-v1' if continuation else 'affine-partial-tsne-v1')
    out=C/('nce-continuation-final-figures-v1' if continuation else 'affine-partial-final-figures-v1')
    assert not out.exists()
    summary,audit=read(study/'summary.json'),read(study/'result-audit.json')
    terminal=read(study/('terminal.json' if continuation else 'production-terminal.json'))
    review=read(study/'post-completion-review-v1.json')
    assert summary['status']==terminal['status']=='complete'
    assert audit['status']==review['status']=='passed'
    assert audit['summary_sha256']==review['summary_sha256']==sha(study/'summary.json')
    records=[]
    fig,axes=plt.subplots(2,4,figsize=(15,7.4))
    for row,d in enumerate([2,3]):
        if continuation:
            parent=f'{d}d-'+('native' if d==2 else 'student')+'-high'
            lines=[]
            for schedule,color,label in [('constant500','#c2751f','Constant weight 500'),
                                         ('loganneal500to9','#336cba','Weight 500 → 9')]:
                name=parent+'-'+schedule
                points=[summary['means'][parent]]
                for m in [150000,200000]:
                    p=study/f'scores/{name}/u{m:06d}/complete.json';score=read(p)
                    values=p.parent/'bounded/metrics.f64.npy'
                    assert score['checkpoint_audit']['status']==score['projection_audit']['status']=='passed'
                    assert sha(values)==score['results']['bounded']['metrics_sha256']
                    means=np.load(values).mean(0)
                    np.testing.assert_allclose(means,score['results']['bounded']['mean'],atol=2e-14,rtol=0)
                    if m==200000:np.testing.assert_allclose(means,summary['means'][name],atol=2e-14,rtol=0)
                    points.append(means)
                    records.append({'case':name,'milestone':m,'mean':means.tolist(),'score_sha256':sha(p),
                                    'checkpoint_sha256':score['checkpoint_audit']['checkpoint_sha256']})
                lines.append(([100,150,200],np.asarray(points),color,label))
            controls=summary['means'];native=controls[f'{d}d-direct300K'];retained=controls[f'{d}d-support4M']
        else:
            controls=summary['parent_means'];native=controls[f'{d}d-direct300K'];retained=controls[f'{d}d-support4M']
            points=[retained]
            for m in [10,50]:
                name=f'{d}d-i{m:05d}';p=study/f'scores/{name}/complete.json';score=read(p)
                assert score['status']=='complete'
                np.testing.assert_allclose(score['means'],summary['means'][name],atol=2e-14,rtol=0)
                points.append(score['means'])
                records.append({'case':name,'milestone':m,'mean':score['means'],'score_sha256':sha(p)})
            lines=[([0,10,50],np.array(points),'#336cba','Fixed-anchor t-SNE placement')]
        for col,metric in enumerate(METRICS):
            ax=axes[row,col]
            for xs,ys,color,label in lines:ax.plot(xs,100*ys[:,metric],'o-',color=color,label=label,markersize=4)
            ax.axhline(100*retained[metric],color='#222222',linestyle='--',label='Retained 4M affine')
            ax.axhline(100*native[metric],color='#999999',linestyle=':',label='Native 300K')
            ax.set_title(f'{d}D · {TITLES[col]}',fontsize=9)
            ax.set_xticks([100,150,200] if continuation else [0,10,50]);ax.grid(alpha=.18)
            ax.spines[['top','right']].set_visible(False)
            if row==1:ax.set_xlabel('Cumulative NCE updates (thousands)' if continuation else 'Conditional placement updates',fontsize=9)
            if col==0:ax.set_ylabel('Source-neighbor recovery (%)')
    handles,labels=axes[0,0].get_legend_handles_labels()
    fig.legend(handles,labels,loc='lower center',ncols=4,bbox_to_anchor=(.5,.065),fontsize=10)
    fig.suptitle('Extra NCE training: constant versus decreasing noise weight' if continuation else
                 'Refining unseen papers against fixed 4M t-SNE anchors',fontsize=14)
    if continuation:
        note='100K is the shared parent. 150K is descriptive; 200K is primary. Original model optimizer advances 400K → 500K.'
    else:
        note='0 is the retained affine map; 10 and 50 are both registered endpoints. Reference anchors stay fixed.'
    fig.text(.5,.039,note,ha='center',fontsize=9)
    fig.text(.5,.017,'Same 5K reused development queries. Training and query rows are disjoint. Final test queries remain sealed.',ha='center',fontsize=9)
    fig.tight_layout(rect=(0,.13,1,.95))
    out.mkdir();shutil.copy2(__file__,out/'render.py')
    for ext in ['png','svg']:fig.savefig(out/f'validation-curves.{ext}',dpi=170)
    plt.close(fig)
    data={'utc':datetime.now(timezone.utc).isoformat(),'kind':kind,'records':records,
        'summary_sha256':sha(study/'summary.json'),'audit_sha256':sha(study/'result-audit.json'),
        'post_completion_review_sha256':sha(study/'post-completion-review-v1.json'),
        'source_sha256':sha(out/'render.py'),'final_test_queries_used':False,'selection_changed':False}
    (out/'plot-data.json').write_text(json.dumps(data,indent=2)+'\n')
    (out/'render-receipt.json').write_text(json.dumps({'files':{p.name:sha(p) for p in out.iterdir()},
        'visual_review_pending':True,'scores_changed':False},indent=2)+'\n')
    print(json.dumps({'output':str(out),'endpoints':len(records)}))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('kind',choices=['partial','continuation'])
    run(parser.parse_args().kind)
