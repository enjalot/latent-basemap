"""Recompute score arithmetic, paired family intervals, and round summaries."""
from .common import *
from .score import truth_panel
import csv
import sys
import time
import numpy as np
from experiments.benchmark_20261019.review_development_reports import bootstrap


def load_score(name):
    p=ROOT/'scores'/name/'v2/summary.json';s=read(p);assert s['status']=='complete'
    def arr(key):
        b=s['arrays'][key+'.npy'];assert bind(b['path'])==b
        return np.load(b['path'])
    a=arr('recall');strict=arr('rank_strictly_closer');ties=arr('rank_tie_count')
    truth,qi,ri,ix=truth_panel();off=truth['offsets'];mass=truth['weights']
    qidx=np.repeat(np.arange(5000),np.diff(off).astype(int));expected=np.empty_like(a)
    assert (ties>0).all()
    for j,budget in enumerate((15,250,2000)):
        credit=mass*np.clip((budget-strict)/ties,0,1)
        expected[:,j]=np.bincount(qidx,weights=credit,minlength=5000)/15
    np.testing.assert_allclose(a,expected,rtol=0,atol=2e-15)
    np.testing.assert_allclose(a.mean(axis=0),s['global_recall'],rtol=0,atol=1e-14)
    return s,a,bind(p)


def compare(a,b,groups):
    delta=a-b;ci=np.array([bootstrap(delta[:,j],groups) for j in range(3)])
    return dict(difference=delta.mean(axis=0).tolist(),ci95=ci.tolist(),
        B15_positive_lower=bool(ci[0,0]>0),B250_retained=bool(ci[1,0]>=-.02),B2000_retained=bool(ci[2,0]>=-.03),
        zero_B15_difference=float((a[:,0]==0).mean()-(b[:,0]==0).mean()))


def run(round_name='round1'):
    start=time.monotonic();groups=np.load(ROOT/'data/legacy255k/query_families.i64.npy')
    if round_name=='round1':
        names=[f'oa-2000000-N2-common-v3-{method}{k}-{arm}-s42-u8192'
               for method,k in [('kd',128),('graph',128),('kmeans',128),('adaptive',256)]
               for arm in ['control','window_size','hard_rank']]
    else:
        names=read(ROOT/'registrations'/f'{round_name}-readout-inputs-v1.json')['names']
    base_name='oa-2000000-N2-common-v3';base,ba,bb=load_score(base_name)
    records=[]
    for name in names:
        s,a,binding=load_score(name);fit=read(s['fit']['path']);p=read(fit['partition']['path'])
        controls=dict(parent=compare(a,ba,groups))
        if 'arm' in fit and fit['arm']!='control':
            cname=name.replace('-'+fit['arm']+'-','-control-');_,ca,_=load_score(cname)
            controls['matched_geometry_control']=compare(a,ca,groups)
        ci=np.array([bootstrap(a[:,j],groups) for j in range(3)])
        records.append(dict(name=name,score=binding,global_recall=s['global_recall'],absolute_ci95=ci.tolist(),
            target_27_percent_point=bool(a[:,0].mean()>.27),target_27_percent_lower_interval=bool(ci[0,0]>.27),
            owner_recall=s['owner_recall'],method=p['method'],leaves=p['realized_leaves'],
            coverage=p['query_reference_source15_coverage'],loading=p['query_loaded_reference_count'],
            engine=fit.get('engine',fit.get('arm')),comparisons=controls))
    out=ROOT/'reports'/f'{round_name}-readout-v1.json';assert not out.exists()
    write(out,dict(status='complete',round=round_name,parent=bb,records=records,
        all_score_arithmetic_recomputed=True,bootstrap='2000 draws, query identity families, seed20261019; exploratory pointwise intervals',
        query_count=5000,reference_count=250000,mode='transductive exposed development',
        elapsed_seconds=time.monotonic()-start,source=bind(Path(__file__)),completed_utc=now()))
    with (ROOT/'delivery'/f'{round_name}.csv').open('w') as f:
        w=csv.writer(f);w.writerow(['case','B15_percent','B250_percent','B2000_percent','coverage_percent','mean_loaded_references','leaves'])
        for r in records:w.writerow([r['name'],*[100*x for x in r['global_recall']],100*r['coverage']['mean'],r['loading']['mean'],r['leaves']])
    import matplotlib;matplotlib.use('Agg');import matplotlib.pyplot as plt
    fig,ax=plt.subplots(figsize=(9,6));colors=dict(kmeans='#087e8b',graph='#f18f01',kd='#6c5b7b',adaptive='#c73e1d')
    for r in records:
        x=100*r['global_recall'][2];y=100*r['global_recall'][0]
        ax.scatter(x,y,c=colors.get(r['method'],'black'),s=75)
        ax.annotate(r['method']+' / '+r['engine'],(x,y),xytext=(4,4),textcoords='offset points',fontsize=8)
    ax.scatter(100*ba[:,2].mean(),100*ba[:,0].mean(),marker='s',c='black',s=90,label='Corrected 2M parent')
    ax.axhline(27,color='gray',ls='--',lw=1,label='Full-panel target: 27% B15')
    ax.set(xlabel='B2000 recall (%)',ylabel='B15 recall (%)',title=f'{round_name}: OpenAlex transductive 250K-reference panel')
    ax.grid(alpha=.2);ax.legend(loc='best');fig.tight_layout()
    for ext in ['png','svg']:fig.savefig(ROOT/'delivery'/f'{round_name}-quality.{ext}',dpi=160)
    plt.close(fig);print(round_name,'readout complete',len(records),time.monotonic()-start,flush=True)


if __name__=='__main__':run(*sys.argv[1:])
