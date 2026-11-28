"""Calibration-only abstention predictors; dev risk/coverage stays held out."""
from .common import *
from .jobs import spec,enqueue
from . import profiles,contrasts,source_cohorts
import numpy as np
import sys,time

REG=ROOT/'registrations/U7-reliability-v1.json'
COVERAGES=np.array([.1,.25,.5,.75,.9,1.])


def register():
    inputs=[__file__,profiles.__file__,contrasts.__file__,source_cohorts.__file__]
    immutable(REG,dict(status='registered',experiment_id='UC-U7-reliability-v1',created_utc=now(),campaign=bind(ROOT/'campaign.json'),sources=[bind(p) for p in inputs],
        question='Can inexpensive observable geometry and coarse source-region features identify low-recovery queries before source nearest-neighbor truth is available?',
        roster='All eight initial full-horizon2D cells, clean1M reference, fixed4096dev queries. Every model reported; no winner selection. No calibration overlap with gradients or dev.',
        calibration='Use first512 of the frozen1024 calibration-query pack to standardize features and fit ridge(alpha1) prediction of 1-B15 recovery; last512 are a calibration check. Fixed recipe, no feature or regularization sweep. Dev is scored once after fit.',
        features={'map_only':['log(map15 radius/reference RMS)','log(query radius about reference centroid/reference RMS)'],
                  'source_only':['log(distance to nearest calibration-defined source centroid)','log(training count in assigned source region / training n)'],
                  'combined':'All four. Source centers are from separate frozen calibration geometry, not dev outcomes.'},
        reporting='Retain10/25/50/75/90/100 percent with lowest predicted risk; exact fixed count, predicted-risk ties resolved by stable IDs. Report conditional recovery/tails/zero rates and family intervals, AUC for zero recovery, Spearman risk association, and random-retention reference. This is abstention ranking, not a demonstrated fallback system.',
        cost='Source features require the768D vector plus64 centroid distances; measure calibration-only arithmetic timing. Map features require actual reference-map neighbor retrieval, whose cost is inherited from exact evaluation and is not claimed free. Encoder/source reads/search/index costs remain separate.',
        limits='One fit/seed per cell. No deployment thresholds, confirmation, promotion, or claim that calibration association transfers to other corpora. A weak predictor is scoped evidence, not rejection of all reliability methods.',
        forecast=dict(each_seconds=900,threads=2,memory_gib=4,disk_gib=.01)))
    for ds in ['openalex','monet']:
        for n,w in contrasts.CELLS:
            name=f'{ds}-n{n}-w{w}';p=contrasts.score_path(ds,n,w,650874,'clean',1000000)
            enqueue(spec('19-reliability-'+name,MODULE+'.reliability',['run',ds,n,w],threads=2,memory=4,seconds=900,disk=.01,
                outputs=[ROOT/'reliability'/(name+'.json')],card='U7',experiment='UC-U7-reliability-v1',registration=REG,sources=inputs),
                [dict(path=str(p),status='complete'),dict(path=str(ROOT/'data'/ds/'source-regions-v1/complete.json'),status='complete')])


def run(ds,n,w):
    from sklearn.linear_model import Ridge
    from sklearn.metrics import roc_auc_score
    from scipy.stats import spearmanr
    from threadpoolctl import threadpool_limits
    n,w=int(n),int(w);t=time.monotonic();r=read(REG)
    for b in r['sources']:checked(b)
    p=contrasts.score_path(ds,n,w,650874,'clean',1000000);profile=read(p);a=dict(np.load(checked(profile['per_query'])))
    er=read(ROOT/'data'/ds/'evaluation-v1/complete.json');q=np.load(checked(er['queries']));pos=a['query_pack_positions']
    assert np.array_equal(pos,np.arange(len(q['ids'])))
    cp=ROOT/'data'/ds/'source-regions-v1/complete.json';cohort=read(cp);c=np.load(checked(cohort['artifacts']))
    pr=read(ROOT/'data'/ds/f'projections-n{n}-v1/complete.json');m=pr['models'][f'w{w}-u650874'];qm=np.load(checked(m['coordinates']['queries']))
    rm=np.load(checked(m['coordinates']['reference_clean']),mmap_mode='r')[:1000000];center=rm.mean(0,dtype=np.float64);radius=profile['density']['rms_radius']
    counts=np.bincount(c['training_labels'][:n],minlength=64);labels=c['query_labels'];freq=counts[labels]/n
    x=np.stack([np.log(np.maximum(np.sqrt(a['map_top15_distance_squared'][:,-1])/radius,1e-12)),
                np.log(np.maximum(np.linalg.norm(qm-center,axis=1)/radius,1e-12)),
                np.log(np.maximum(np.sqrt(c['query_squared_distance']),1e-12)),np.log(np.maximum(freq,1/n))],axis=1)
    start,end=er['query_ranges']['calibration'];fit=np.arange(start,start+512);check=np.arange(start+512,end);dev=np.arange(*er['query_ranges']['dev'])
    y=1-a['recall'][:,0];specs={'map_only':[0,1],'source_only':[2,3],'combined':[0,1,2,3]};results={};predictions={};models={}
    with threadpool_limits(limits=2):
        for key,cols in specs.items():
            mu=x[fit][:,cols].mean(0);scale=x[fit][:,cols].std(0);scale[scale==0]=1
            standardized=(x[:,cols]-mu)/scale;model=Ridge(alpha=1).fit(standardized[fit],y[fit]);risk=model.predict(standardized);predictions[key]=risk
            models[key]=dict(columns=cols,mean=mu.tolist(),scale=scale.tolist(),coefficient=model.coef_.tolist(),intercept=float(model.intercept_),alpha=1.)
            groups={}
            for label,ix in [('calibration_check',check),('dev',dev)]:
                zero=a['recall'][ix,0]==0;auc=float(roc_auc_score(zero,risk[ix])) if len(np.unique(zero))==2 else None
                rho=spearmanr(risk[ix],y[ix]).statistic;ordered=ix[np.lexsort((q['ids'][ix],risk[ix]))];curve=[]
                for cov in COVERAGES:
                    chosen=ordered[:max(1,round(len(ix)*float(cov)))];rec=a['recall'][chosen]
                    curve.append(dict(requested_coverage=float(cov),retained_queries=len(chosen),actual_coverage=len(chosen)/len(ix),
                        mean_recall=rec.mean(0).tolist(),p05_recall=np.quantile(rec,.05,axis=0).tolist(),zero_recovery_fraction=(rec==0).mean(0).tolist(),
                        conditional_family_intervals=profiles.mean_intervals(rec,q['families'][chosen]),
                        reference_scope='Selected subset of the same eligible query frame; not population recovery after fallback.'))
                groups[label]=dict(queries=len(ix),zero_recovery_auc=auc,risk_spearman=float(rho) if np.isfinite(rho) else None,risk_coverage=curve,
                    random_retention_expected_mean_recall=a['recall'][ix].mean(0).tolist(),random_retention_expected_zero_fraction=(a['recall'][ix]==0).mean(0).tolist())
            results[key]=groups
        # Measure only a fixed calibration block, including all centroid distances.
        xx=q['vectors'][fit].astype(np.float64);centers=c['centers'].astype(np.float64);timings=[]
        for _ in range(5):
            s=time.perf_counter();d=np.sum(xx*xx,axis=1)[:,None]+np.sum(centers*centers,axis=1)[None,:]-2*(xx@centers.T);nearest=np.argmin(d,axis=1);timings.append(time.perf_counter()-s)
    out=ROOT/'reliability';out.mkdir(exist_ok=True);name=f'{ds}-n{n}-w{w}';arr=out/(name+'.npz');np.savez_compressed(arr,query_ids=q['ids'],features=x,truth_risk=y,**predictions)
    immutable(out/(name+'.json'),dict(status='complete',experiment_id=r['experiment_id'],registration=bind(REG),dataset=ds,training_n=n,width=w,profile=bind(p),source_regions=bind(cp),
        predictors=models,results=results,per_query=bind(arr),centroid_feature_timing=dict(calibration_rows=512,repetition_seconds=timings,median_seconds=float(np.median(timings)),threads=2,excluded_costs='Embedding, source reads, PCA if raw input, reference-map nearest-neighbor search, storage and request transport.'),
        validity='Features/recipe/roles frozen before dev outcomes; all models retained.',mechanism='Assess association of map crowding and coarse source coverage with retrieval failures.',
        utility='Risk/coverage for abstention only; no successful fallback measured.',promotion='Not assessed.',elapsed_seconds=time.monotonic()-t,completed_utc=now()))


if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
