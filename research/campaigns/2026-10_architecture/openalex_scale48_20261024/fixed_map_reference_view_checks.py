"""Literal retrieval, neighbor geometry and extrapolation checks for R58."""
import numpy as np
from . import fixed_map_reference_view_core as core
from .query_window_fusion_checks import literal_recall,rejected
from experiments.benchmark_20261019.truth import array_sha256


def run():
    rng=np.random.default_rng(58026);score_cases=radius_cases=0
    for mode in ['random','ties','duplicates','collapsed','self']:
        points=rng.normal(size=(96,2)) if mode=='random' else rng.integers(-5,6,(96,2)).astype(float)
        if mode=='duplicates':points[:40]=points[0]
        if mode=='collapsed':points[:]=0
        anchors=np.arange(10);out=core.neighbors(points,anchors,workers=1)
        expected=[]
        for row in anchors:
            ds=sorted(((float(p[0])-float(points[row,0]))**2+(float(p[1])-float(points[row,1]))**2)**.5 for j,p in enumerate(points) if j!=row)
            expected.append(ds[:32])
        np.testing.assert_allclose(out['neighbor_radii'],expected,rtol=2e-15,atol=0)
        for j,k in enumerate(core.KS):
            for row,d in enumerate(expected):
                denominator=sum(np.log(d[k-1]/x) for x in d[:k-1]) if min(d[:k])>0 else 0.
                defined=denominator>0
                assert out['local_dimension_defined'][row,j]==defined
                if defined:np.testing.assert_allclose(out['local_dimension'][row,j],(k-2)/denominator,rtol=2e-15)
                else:assert np.isnan(out['local_dimension'][row,j])
        reverse=core.neighbors(points,anchors[::-1],workers=2)
        for k,v in out.items():np.testing.assert_array_equal(v,reverse[k][::-1])
        radius_cases+=1
        query=rng.integers(-3,4,2).astype(float);ids=rng.permutation(96).astype(np.int64)+1000
        qi=int(ids[95]) if mode=='self' else 999999;truthpos=np.r_[np.arange(14),70,71];weights=np.r_[np.ones(14),.5,.5]
        actual=core.score(query,points,np.arange(96),ids,truthpos,weights,qi);pos=np.flatnonzero(ids!=qi)
        keys=np.array([sum((float(x)-float(y))**2 for x,y in zip(p,query)) for p in points[pos]])
        recall,strict,ties=literal_recall(keys,pos,truthpos,weights,actual['actual_budget'])
        np.testing.assert_allclose(actual['recall'],recall,rtol=0,atol=2e-16);np.testing.assert_array_equal(actual['rank_strictly_closer'],strict);np.testing.assert_array_equal(actual['rank_tie_count'],ties)
        selected=sorted(range(len(keys)),key=lambda i:(keys[i],int(ids[pos[i]])))[:15]
        np.testing.assert_array_equal(actual['map_top15_reference_positions'],pos[selected]);np.testing.assert_array_equal(actual['map_top15_distance_squared'],keys[selected])
        truth=dict(offsets=np.array([0,16]),ids=ids[truthpos],weights=weights,query_ids_sha256=array_sha256(np.array([qi],np.int64)),reference_ids_set_sha256=array_sha256(np.sort(ids)))
        canonical=core.old.metrics.score_exact(query[None,:],points,np.array([qi],np.int64),ids,truth,budgets=core.old.metrics.PRIMARY_BUDGETS,scaled_fractions=core.old.metrics.SCALED_FRACTIONS)
        for k,v in actual.items():np.testing.assert_array_equal(v,canonical[k] if k in ['rank_strictly_closer','rank_tie_count'] else canonical[k][0])
        score_cases+=1
    # Known low-dimensional populations expose factor-of-two/log-square mistakes.
    points=rng.uniform(-1,1,(12000,2));anchors=np.flatnonzero((abs(points)<.5).all(1))[:512]
    planar=core.neighbors(points,anchors,workers=1);median=np.nanmedian(planar['local_dimension'][:,2]);assert 1.7<median<2.3,median
    line=np.c_[np.linspace(-1,1,12000),np.zeros(12000)];linear=core.neighbors(line,np.arange(5000,5512),workers=1);median1=np.nanmedian(linear['local_dimension'][:,2]);assert .8<median1<1.2,median1
    low=np.array([.2,.4,0.,.8]);high=np.array([.4,.6,.1,.1]);pred=core.forecast_values(low,high)
    np.testing.assert_allclose(pred['linear_unbounded'],[0.,.2,-.1,1.5]);np.testing.assert_allclose(pred['linear_bounded'],[0.,.2,0.,1.])
    np.testing.assert_allclose(pred['power_unbounded'][[0,1,3]],[.1,4/15,6.4]);assert np.isnan(pred['power_unbounded'][2]) and not pred['power_defined'][2]
    rad=core.radius_predictions(np.array([2.,0.]),np.array([1.,0.]));np.testing.assert_allclose(rad['power'][0],4.);assert np.isnan(rad['power'][1]);np.testing.assert_allclose(rad['poisson2d'][0],2*np.sqrt(2))
    for bad in [np.zeros((32,2)),np.full((64,2),np.nan)]:rejected(lambda b=bad:core.neighbors(b,np.arange(4),workers=1))
    rejected(lambda:core.forecast_values([-1.],[1.]));rejected(lambda:core.radius_predictions([1.],[np.nan]))
    return dict(literal_full_view_scores=score_cases,canonical_full_view_replays=score_cases,independent_exact32_neighbor_cases=radius_cases,
        reverse_query_and_worker_radius_replays=radius_cases,uniform_plane_median_dimension=float(median),uniform_line_median_dimension=float(median1),
        analytic_forecast_bounded_unbounded_and_undefined_oracles=True,invalid_inputs_rejected=4)
