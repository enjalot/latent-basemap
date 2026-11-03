"""Exact recall curves and interpretable budget-band summaries from saved ranks."""
from .common import *
import numpy as np
import sys


def recall_at(arrays,requested):
    offsets=arrays['truth_offsets'];weights=arrays['truth_weights'];strict=arrays['rank_strictly_closer'];ties=arrays['rank_tie_count']
    n=len(offsets)-1;requested=np.asarray(requested,np.int64)
    if requested.ndim==1:requested=np.broadcast_to(requested,(n,len(requested)))
    assert requested.shape[0]==n and (requested>=0).all()
    actual=np.minimum(requested,arrays['eligible_reference_count'][:,None]);rows=np.repeat(np.arange(n),np.diff(offsets))
    valid=strict>=0;assert np.array_equal(valid,ties>0)
    result=np.empty((n,requested.shape[1]),np.float64)
    for j in range(requested.shape[1]):
        mass=weights[valid]*np.clip((actual[rows[valid],j]-strict[valid])/ties[valid],0,1)
        result[:,j]=np.bincount(rows[valid],weights=mass,minlength=n)/15
    return result


def profile(path):
    p=Path(path);s=read(p);assert s['status']=='complete';relative=p.relative_to(ROOT)
    out=ROOT/'reports/metric-profiles'/relative.parent/'profile.json'
    if out.exists():assert read(out)['summary']==bind(p);return False
    keys=['truth_offsets','truth_weights','rank_strictly_closer','rank_tie_count','eligible_reference_count',
        'full_reference_count_after_self_exclusion','requested_budget','recall','coverage']
    a={}
    for key in keys:
        b=s['arrays'][key];assert bind(b['path'])==b;a[key]=np.load(b['path'])
    replay=recall_at(a,a['requested_budget']);np.testing.assert_allclose(replay,a['recall'],rtol=0,atol=2e-15)
    absolute=np.unique(np.r_[np.rint(np.geomspace(15,2000,65)).astype(np.int64),15,250,2000])
    fractions=np.geomspace(.0001,.01,65)
    fractions=np.unique(np.r_[fractions,.0001,.001,.01])
    req=np.floor(a['full_reference_count_after_self_exclusion'][:,None]*fractions[None,:]+.5).astype(np.int64)
    acurve=recall_at(a,absolute);fcurve=recall_at(a,req)
    assert (np.diff(acurve,axis=1)>=-1e-14).all() and (np.diff(fcurve,axis=1)>=-1e-14).all()
    auc=np.column_stack([np.trapezoid(acurve,np.log(absolute),axis=1)/np.log(2000/15),
        np.trapezoid(fcurve,np.log(fractions),axis=1)/np.log(.01/.0001)])
    assert ((auc>=0)&(auc<=1+1e-12)).all();out.parent.mkdir(parents=True)
    ap=out.with_suffix('.per_query_auc.npy');np.save(ap,auc)
    def describe(curve):return dict(mean=curve.mean(axis=0).tolist(),quantiles=np.quantile(curve,[.05,.5,.95],axis=0).tolist(),zero_fraction=(curve==0).mean(axis=0).tolist())
    write(out,dict(status='complete',summary=bind(p),identity=s['identity'],query_count=len(auc),
        primary_six_budget_replay=True,absolute_budget_curve=dict(budgets=absolute.tolist(),**describe(acurve)),
        full_population_fraction_curve=dict(fractions=fractions.tolist(),**describe(fcurve)),
        log_budget_mean_recall=dict(labels=['absolute_B15_to_B2000','full_population_fraction_0.01pct_to_1pct'],
            means=auc.mean(axis=0).tolist(),per_query=bind(ap),quantiles=np.quantile(auc,[.05,.5,.95],axis=0).tolist()),
        source_neighbor_coverage=dict(mean=float(a['coverage'].mean()),zero_fraction=float((a['coverage']==0).mean())),
        interpretation='Secondary recall-band summaries, not a composite of density,recall andcost. Absolute band holds request count fixed;fraction band holds full-population fraction fixed. Restricted policies clip each request to eligible rows while preserving global source15 denominator.',
        source=bind(Path(__file__)),completed_utc=now()))
    return True


def qualify():
    from experiments.benchmark_20261019 import metrics
    from experiments.benchmark_20261019.truth import array_sha256
    rng=np.random.default_rng(51);r=rng.normal(size=(96,2));r[:5]=0;q=rng.normal(size=(7,2))
    ri=np.arange(96,dtype=np.int64);qi=np.arange(100,107,dtype=np.int64)
    truth=dict(offsets=np.arange(0,106,15),ids=np.concatenate([rng.choice(ri,15,replace=False) for _ in qi]),
        weights=np.ones(105),query_ids_sha256=array_sha256(qi),reference_ids_set_sha256=array_sha256(ri))
    budgets=[0,1,7,15,20,30,60,96,2000]
    for mask in [None,np.arange(96)%2==0]:
        s=metrics.score_exact(q,r,qi,ri,truth,budgets=budgets,scaled_fractions=[],eligible_ref_mask=mask)
        np.testing.assert_allclose(recall_at(s,budgets),s['recall'],rtol=0,atol=2e-15)
    write(ROOT/'reports/metric-profile-qualification-v1.json',dict(status='passed',core=bind(Path(__file__)),
        dense_exact_scorer_comparison=True,duplicate_map_coordinates=True,restricted_truth_exclusion=True,
        zero_and_clipped_budgets=True,source=bind(REPO/'experiments/benchmark_20261019/metrics.py'),completed_utc=now()))


def sweep():
    qual=read(ROOT/'reports/metric-profile-qualification-v1.json');assert qual['status']=='passed' and qual['core']==bind(Path(__file__))
    count=0
    for folder in ['scores','scale-scores','benchmark-scores','inherited-benchmark-scores','tile-scores']:
        for p in sorted((ROOT/folder).glob('**/summary.json')):count+=profile(p)
    print('METRIC PROFILES WRITTEN',count,flush=True)


if __name__=='__main__':
    if sys.argv[1]=='qualify':qualify()
    elif sys.argv[1]=='sweep':sweep()
    else:profile(sys.argv[1])
