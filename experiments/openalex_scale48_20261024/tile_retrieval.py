"""Exact tile-restricted retrieval, retaining global truth and global FFR budgets."""
from .common import *
import numpy as np
import sys
import time
from experiments.benchmark_20261019 import metrics
from experiments.benchmark_20261019.truth import array_sha256


def ranks(q,r,qi,ri,truth,qo,ro):
    offsets,ids,weights=metrics._validate_truth(truth,qi,ri)
    order=np.argsort(ri,kind='stable');tp=order[np.searchsorted(ri[order],ids)]
    strict=np.full(len(ids),-1,np.int64);ties=np.zeros(len(ids),np.int64)
    top=np.full((len(q),15),-1,np.int64);dist=np.full((len(q),15),np.inf)
    groups={c:np.flatnonzero(ro==c) for c in np.unique(qo)}
    allowed=[];sizes=[]
    for row in range(len(q)):
        ix=groups[qo[row]];ix=ix[ri[ix]!=qi[row]];assert len(ix)>=15
        allowed.append(ri[ix]);sizes.append(len(ix));d=metrics._map_distance(q[row],r[ix])
        a,b=offsets[row:row+2];keep=(ro[tp[a:b]]==qo[row])&(ids[a:b]!=qi[row]);pos=tp[a:b][keep]
        if len(pos):
            td=metrics._map_distance(q[row],r[pos]);strict[a:b][keep]=np.count_nonzero(d[:,None]<td[None,:],axis=0)
            ties[a:b][keep]=np.count_nonzero(d[:,None]==td[None,:],axis=0)
        cutoff=np.partition(d,14)[14];eligible=np.flatnonzero(d<=cutoff)
        selected=eligible[np.lexsort((ri[ix[eligible]],d[eligible]))][:15]
        top[row]=ix[selected];dist[row]=d[selected]
    result=dict(rank_strictly_closer=strict,rank_tie_count=ties,map_top15_reference_positions=top,
        map_top15_distance_squared=dist,query_ids_sha256=array_sha256(qi),reference_ids_set_sha256=array_sha256(np.sort(ri)),
        backend='exact-fp64-within-owner',distance_arithmetic='Ordered FP64 component subtraction-square-sum',tie_policy='Exact equality, fractional cutoff; stable-ID diagnostic top15')
    return result,np.r_[0,np.cumsum(sizes)].astype(np.int64),np.concatenate(allowed)


def qualify():
    rng=np.random.default_rng(42);r=rng.normal(size=(64,2));r[3:6]=r[2]
    q=rng.normal(size=(5,2));qi=np.arange(100,105,dtype=np.int64);ri=np.arange(64,dtype=np.int64)
    ro=np.repeat(np.arange(4),16);qo=np.arange(5)%4
    truth=dict(offsets=np.arange(0,76,15,dtype=np.int64),
        ids=np.concatenate([np.r_[np.flatnonzero(ro==c)[:5],np.flatnonzero(ro!=c)[:10]] for c in qo]),
        weights=np.ones(75),query_ids_sha256=array_sha256(qi),reference_ids_set_sha256=array_sha256(ri))
    rank,eo,ei=ranks(q,r,qi,ri,truth,qo,ro)
    kwargs=dict(budgets=(15,250,2000),scaled_fractions=metrics.SCALED_FRACTIONS,eligible_offsets=eo,eligible_ids=ei)
    fast=metrics.score_exact(q,r,qi,ri,truth,rank_result=rank,**kwargs)
    slow=metrics.score_exact(q,r,qi,ri,truth,**kwargs)
    checked=[]
    for key,value in fast.items():
        if isinstance(value,np.ndarray):np.testing.assert_array_equal(value,slow[key]);checked.append(key)
    write(ROOT/'reports/tile-retrieval-qualification-v1.json',dict(status='passed',dense_masked_oracle=True,
        duplicate_coordinates_and_boundary_ties=True,global_fractional_budget_verified=True,arrays=checked,
        core=bind(Path(__file__)),metrics=bind(REPO/'experiments/benchmark_20261019/metrics.py'),completed_utc=now()))


def run(summary_path):
    from experiments.benchmark_20261019.density_curve_score_v4 import _load_truth_panel
    from experiments.tile_zoom_round2_20261022.score import load_ids
    from experiments.openalex_windows_20261024.scale_geometry import Rectangles
    start=time.monotonic();sp=Path(summary_path);s=read(sp);assert s['status']=='complete'
    qualp=ROOT/'reports/tile-retrieval-qualification-v1.json';qual=read(qualp)
    assert qual['status']=='passed' and qual['core']==bind(Path(__file__))
    fit=read(s['identity']['fit']['path']);p=read(fit['partition']['path'])
    assert fit['fitted_rows']==fit['reference_count'] and not fit['query_interactions']
    n=fit['reference_count'];qb=s['query_coordinates'][0];rb=s['reference_coordinates'][0]
    assert bind(qb['path'])==qb and bind(rb['path'])==rb
    q=np.load(qb['path']);r=np.load(rb['path'],mmap_mode='r');assert len(r)==n
    qi=np.asarray(load_ids('openalex-denseon','dev_queries'),np.int64)
    ri=np.asarray(load_ids('openalex-denseon',fit['reference_role'])[:n],np.int64)
    owner=np.load(p['owner']['path']);ro=owner[:n];qo=owner[n:]
    geo=Rectangles(p);np.testing.assert_array_equal(geo.route(q)[0][:,1],qo)
    np.testing.assert_array_equal(geo.route(r)[0][:,1],ro)
    tp=Path(s['identity']['truth']['path']);assert bind(tp)==s['identity']['truth'];m,a=_load_truth_panel(tp.parent);truth={**m,**a}
    rank,eo,ei=ranks(q,r,qi,ri,truth,qo,ro)
    result=metrics.score_exact(q,r,qi,ri,truth,rank_result=rank,eligible_offsets=eo,eligible_ids=ei,
        budgets=metrics.PRIMARY_BUDGETS,scaled_fractions=metrics.SCALED_FRACTIONS)
    coverage=result['coverage'];assert (result['recall']<=coverage[:,None]+1e-12).all()
    global_recall=np.load(s['arrays']['recall']['path']);assert global_recall.shape==result['recall'].shape
    out=ROOT/'tile-scores'/s['identity']['model']/s['identity']['placement']/fit['panel'];out.mkdir(parents=True)
    arrays={}
    for key,value in result.items():
        if isinstance(value,np.ndarray):path=out/(key+'.npy');np.save(path,value);arrays[key]=bind(path)
    write(out/'summary.json',dict(status='complete',global_score=bind(sp),arrays=arrays,identity=s['identity'],
        means=result['recall'].mean(axis=0).tolist(),differences_from_global=(result['recall']-global_recall).mean(axis=0).tolist(),
        source_neighbor_coverage=dict(mean=float(coverage.mean()),quantiles=np.quantile(coverage,[0,.05,.5,.95,1]).tolist()),
        loaded_references=dict(mean=float(np.diff(eo).mean()),quantiles=np.quantile(np.diff(eo),[0,.05,.5,.95,1]).tolist()),
        zero_fraction=(result['recall']==0).mean(axis=0).tolist(),
        interpretation='Only the assigned tile is searched. Global source15 denominator remains15. Fractional budgets still use full referenceN and are clipped to loaded tile size. Source coverage is a ceiling for this restricted policy only.',
        qualification=bind(qualp),source=bind(Path(__file__)),protected_roles_opened=False,elapsed_seconds=time.monotonic()-start,completed_utc=now()))


if __name__=='__main__':
    if sys.argv[1]=='qualify':qualify()
    else:run(sys.argv[1])
