"""Consolidate audited primary endpoints; this figure does not select a model."""
from pathlib import Path
from datetime import datetime,timezone
import hashlib,json,shutil
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

C=Path('/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017')
OUT=C/'campaign-frontier-figures-v2'
METRICS=['original_B15','original_B250','original_B2000','original_continuity',
         'dense_B15','dense_B250','dense_B2000','dense_B16000','dense_continuity']

def read(p):return json.loads(p.read_text())
def sha(p):
    with Path(p).open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()

def run():
    assert not OUT.exists()
    sources={};records=[]
    selected=read(C/'partial-midpoint-v1/post-completion-review-v1.json')['selected_exploratory_development_maps']
    def source(name):
        if name not in sources:
            path=C/name/'summary.json';audit=C/name/'result-audit.json'
            s,a=read(path),read(audit)
            assert s['status']=='complete' and a['status']=='passed'
            assert a['summary_sha256']==sha(path) and not s['final_test_queries_used']
            if 'metrics' in s:assert s['metrics']==METRICS
            sources[name]={'summary':s,'summary_path':str(path),'summary_sha256':sha(path),
                           'audit_path':str(audit),'audit_sha256':sha(audit)}
        return sources[name]['summary']
    def add(study,keys,d,family,label,marker='o',special=None):
        value=source(study)['means']
        for key in keys:value=value[key]
        vector=np.asarray(value,dtype=np.float64)
        assert vector.shape==(9,) and np.isfinite(vector).all() and np.all((vector>=0)&(vector<=1))
        records.append({'dimension':d,'family':family,'label':label,'marker':marker,'special':special,
                        'means':vector.tolist(),'study':study,'means_key_path':keys})
    for d in [2,3]:
        base='support4m-refinement-v2'
        add(base,[str(d),'direct'],d,'Native baseline','Native 300K',special='native')
        add(base,[str(d),'incumbent'],d,'Short t-SNE + affine','2M support','s')
        add(base,[str(d),'affine'],d,'Short t-SNE + affine','4M support','D','reference4M')
        add('dose-extension-400k-v1',[f'{d}d-400k'],d,'Neural dose / sample size','2M / 400K','x')
        add('matched-size-dose-recovery-v2',[f'12m-{d}d-u0300000'],d,'Neural dose / sample size','12M / 300K','x')
        add('window-refinement-v1',[str(d),'affine'],d,'Window refinement','128 windows','P')
        add('refined-mode-v1',[str(d),'cap5'],d,'Mode placement','Mode + cap5','^')
        for alpha in [5,10,20]:
            add('refined-mode-affine-blend-v1',[f'{d}d-a{alpha:03d}'],d,'Affine / mode blends',f'{alpha}% mode','v')
        for kernel in ['native','student']:
            for ratio in ['low','high']:
                add('nce-kernel-noise-training-v1',[f'{d}d-{kernel}-{ratio}'],d,'NCE kernel / weight',f'{kernel} / {ratio}')
            add('identity-depth-training-v2',[f'{d}d-{kernel}-high-depth'],d,'Deeper NCE',kernel,'h')
        for steps in [10,50]:
            add('affine-partial-tsne-v1',[f'{d}d-i{steps:05d}'],d,'Fixed-anchor t-SNE',f'{steps} updates','*')
        for steps in ([100,150] if d==2 else [20,30]):
            add('partial-dose-extension-v1',[f'{d}d-i{steps:05d}'],d,'Placement continuation',f'{steps} updates','p')
        midpoint=125 if d==2 else 15
        add('partial-midpoint-v1',[f'{d}d-i{midpoint:05d}'],d,'Placement midpoint',f'{midpoint} updates','p')
        kernel='native' if d==2 else 'student'
        for schedule in ['constant500','loganneal500to9']:
            add('nce-weight-continuation-v1',[f'{d}d-{kernel}-high-{schedule}'],d,'NCE continuation',schedule,'p')
        for steps in [10000,50000,100000]:
            add('native-free-coordinate-v2',[f'{d}d-u{steps:07d}','affine'],d,'Free coordinates',f'{steps//1000}K updates','X')
        for affinity in ['p30','mean30_100']:
            add('affinity-scale-refinement-v1',[f'{affinity}-{d}d','affine'],d,'Affinity scale',affinity,'s')
    # Require all late studies to have exited successfully, not just written a summary.
    assert read(C/'identity-depth-training-v2/terminal.json')['status']=='complete'
    assert read(C/'affine-partial-tsne-v1/production-terminal.json')['status']=='complete'
    assert read(C/'nce-weight-continuation-v1/terminal.json')['status']=='complete'
    assert read(C/'partial-dose-extension-v1/production-terminal.json')['status']=='complete'
    assert read(C/'partial-midpoint-v1/production-terminal.json')['status']=='complete'
    provider_path=C/'density-2m-v1/maps/provider/score.json';provider=read(provider_path)
    provider_audit=read(provider_path.parent/'import-score-audit.json')
    assert provider['status']=='complete' and provider['dimension']==2 and not provider['final_test_queries_used']
    assert provider['references']==2000000 and provider['queries']==5000
    assert provider['budgets']==[15,250,2000,16000]
    assert provider['truth_sha256']==sha(C/'density-2m-v1/source-truth/complete.json')
    assert provider_audit['status']=='passed' and provider_audit['imported_score_sha256']==sha(provider_path)
    assert provider_audit['all_per_query_recall_values_exactly_reproduced']
    values=provider_path.parent/'recall.f64.npy';assert sha(values)==provider['recall_sha256']
    np.testing.assert_allclose(np.load(values).mean(0),provider['recall'],atol=2e-14,rtol=0)
    original=provider['original_250k_prefix'];assert original['all_per_query_scores_reproduced_exactly']
    assert original['budgets']==[15,250,2000]
    # The supplied atlas is2D only; both reference populations were already audited.
    supplied={'dimension':2,'original250k':original,'density2m':{'budgets':provider['budgets'],'recall':provider['recall']},
        'source':str(provider_path),'source_sha256':sha(provider_path),
        'import_audit_sha256':sha(provider_path.parent/'import-score-audit.json'),
        'provider_training_membership_unknown':True,'drawn_only_in_2D_panels':True}
    colors={'Native baseline':'#333333','Neural dose / sample size':'#858585',
        'Short t-SNE + affine':'#007b72','Window refinement':'#9b7552','Mode placement':'#c44849',
        'Affine / mode blends':'#d59088','NCE kernel / weight':'#d88c25','Deeper NCE':'#7250a0',
        'Fixed-anchor t-SNE':'#003e81','Free coordinates':'#7da3ca','Affinity scale':'#8db96b',
        'NCE continuation':'#b14a82','Placement continuation':'#164cb1','Placement midpoint':'#0a4f63'}
    OUT.mkdir();shutil.copy2(__file__,OUT/'render.py')
    fig,axes=plt.subplots(2,2,figsize=(12.8,10))
    legend={}
    for row,d in enumerate([2,3]):
        native=next(r for r in records if r['dimension']==d and r['special']=='native')
        for col,(x,y,refs,budget) in enumerate([(0,2,'250K',2000),(4,7,'2M',16000)]):
            ax=axes[row,col]
            for record in [v for v in records if v['dimension']==d]:
                special=record['special'];family=record['family'];means=record['means']
                size=150 if special=='reference4M' else (65 if special=='native' else 48)
                edge='#111111' if special=='reference4M' else None
                point=ax.scatter(100*means[x],100*means[y],s=size,marker=record['marker'],
                    c=colors[family],edgecolors=edge,linewidths=.8,alpha=1 if special else .8,
                    zorder=6 if special else 3)
                legend.setdefault(family,point)
                if special:
                    offset=(7,8) if special=='reference4M' else (7,-15)
                    ax.annotate('4M affine' if special=='reference4M' else 'Native 300K',
                        (100*means[x],100*means[y]),xytext=offset,textcoords='offset points',fontsize=9)
            ax.axhline(100*(native['means'][y]-.005),color='#555555',linestyle=':',linewidth=1,zorder=1)
            chosen=selected[str(d)]
            ax.scatter(100*chosen['mean'][x],100*chosen['mean'][y],s=210,facecolors='none',edgecolors='#164cb1',linewidths=1.6,zorder=8)
            ax.annotate('Selected placement',(100*chosen['mean'][x],100*chosen['mean'][y]),
                        xytext=(7,9),textcoords='offset points',fontsize=9)
            if d==2:
                recall=supplied['original250k' if col==0 else 'density2m']['recall']
                point=ax.scatter(100*recall[0],100*recall[-1],s=200,marker='*',c='#111111',zorder=7)
                legend.setdefault('Supplied 2D atlas',point)
                ax.annotate('Supplied 2D atlas',(100*recall[0],100*recall[-1]),
                            xytext=(-5,12),textcoords='offset points',ha='right',fontsize=9)
            ax.set_title(f'{d}D · {refs} reference papers',fontsize=12)
            ax.set_xlabel('Source top-15 recovered within 15 map neighbors (%)')
            ax.set_ylabel(f'Source top-15 recovered within {budget:,} map neighbors (%)')
            ax.grid(alpha=.18);ax.spines[['top','right']].set_visible(False)
            ax.margins(x=.12,y=.15)
    fig.legend(list(legend.values()),list(legend),loc='lower center',ncols=4,bbox_to_anchor=(.5,.062),fontsize=9)
    fig.suptitle('OpenAlex campaign: tight versus broad neighbor recovery',fontsize=15)
    fig.text(.5,.043,'Each point is a fixed endpoint. Dotted line: native broad recall minus 0.5 percentage points. Higher is better on both axes.',ha='center',fontsize=9)
    fig.text(.5,.025,'Descriptive comparison across studies; promotion also requires intermediate recall, continuity, cohort and movement checks.',ha='center',fontsize=9)
    fig.text(.5,.008,'Same 5K reused development queries. Provider fitting membership is unknown. Final tests sealed; full125M projection pending.',ha='center',fontsize=9)
    fig.tight_layout(rect=(0,.16,1,.955))
    for extension in ['png','svg']:fig.savefig(OUT/f'tight-broad-frontier.{extension}',dpi=170)
    plt.close(fig)
    data={'utc':datetime.now(timezone.utc).isoformat(),'metrics':METRICS,'records':records,'provider':supplied,
        'source_receipts':{k:{field:value for field,value in v.items() if field!='summary'} for k,v in sources.items()},
        'coverage':'Native300K,2M400K,12M300K,2M/4M-affine controls; all primary endpoints of the selected NCE/depth/partial/affinity/window/mode/blend/free-coordinate families. Earlier initialization, cap, teacher-error and small-anchor probes remain in the complete campaign record.',
        'selection_changed':False,'cross_study_significance_claimed':False,'final_test_queries_used':False,
        'source_sha256':sha(OUT/'render.py')}
    (OUT/'plot-data.json').write_text(json.dumps(data,indent=2)+'\n')
    (OUT/'render-receipt.json').write_text(json.dumps({'files':{p.name:sha(p) for p in OUT.iterdir()},
        'visual_review_pending':True,'scores_changed':False},indent=2)+'\n')
    print(json.dumps({'output':str(OUT),'candidate_endpoints':len(records),'source_studies':len(sources)}))

if __name__=='__main__':run()
