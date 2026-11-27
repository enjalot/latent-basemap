"""Literal full-view retrieval and diagnostic neighbor-volume scaling for R58."""
import numpy as np
from scipy.spatial import cKDTree
from . import query_window_fusion_core as old

METHODS=['four_start','halving8to4']
COUNTS=[1000000,2000000,4000000]
KS=[8,16,32]
TOP_FIELDS=old.TOP_FIELDS
POLICY=dict(kind='distance',placements=['fixed'],window='global')


def score(query,coordinates,positions,reference_ids,truth_positions,weights,query_id):
    result=old.score_view(POLICY,np.asarray(query)[None,:],coordinates,positions,reference_ids,truth_positions,weights,query_id)
    return {TOP_FIELDS.get(k,k):v for k,v in result.items()}


def neighbors(points,anchors,workers=4):
    points=np.asarray(points,np.float64);anchors=np.asarray(anchors,np.int64)
    assert points.ndim==2 and points.shape[1]==2 and len(points)>32 and np.isfinite(points).all()
    assert anchors.ndim==1 and len(np.unique(anchors))==len(anchors) and (anchors>=0).all() and (anchors<len(points)).all()
    _,indices=cKDTree(points).query(points[anchors],k=33,eps=0,workers=workers)
    delta=points[indices]-points[anchors,None,:];d2=delta[:,:,0]*delta[:,:,0]+delta[:,:,1]*delta[:,:,1]
    d2[indices==anchors[:,None]]=np.inf
    # If duplicates cause self to be omitted, all33 returned distances are zero;
    # selecting the smallest32 still gives the exact32 other-neighbor distances.
    radii=np.sqrt(np.sort(d2,axis=1)[:,:32]);assert np.isfinite(radii).all()
    dimensions=np.full((len(anchors),len(KS)),np.nan);valid=np.zeros(dimensions.shape,bool)
    for j,k in enumerate(KS):
        mask=(radii[:,:k]>0).all(1);den=np.zeros(len(anchors))
        den[mask]=np.log(radii[mask,k-1,None]/radii[mask,:k-1]).sum(1)
        good=mask&(den>0)&np.isfinite(den);dimensions[good,j]=(k-2)/den[good];valid[:,j]=good
    return dict(neighbor_radii=radii,mean15=radii[:,:15].mean(1),radius15=radii[:,14],local_dimension=dimensions,local_dimension_defined=valid)


def forecast_values(low,high):
    low,high=np.asarray(low,np.float64),np.asarray(high,np.float64)
    assert low.shape==high.shape and np.isfinite(low).all() and np.isfinite(high).all()
    assert (low>=0).all() and (high>=0).all()
    linear=2*low-high;valid=(low>0)&(high>0);power=np.full(low.shape,np.nan);power[valid]=low[valid]**2/high[valid]
    return dict(no_change=low,linear_unbounded=linear,linear_bounded=np.clip(linear,0,1),power_unbounded=power,power_bounded=np.clip(power,0,1),power_defined=valid)


def radius_predictions(low,high):
    low,high=np.asarray(low,np.float64),np.asarray(high,np.float64)
    assert low.shape==high.shape and np.isfinite(low).all() and np.isfinite(high).all() and (low>=0).all() and (high>=0).all()
    valid=(low>0)&(high>0);power=np.full(low.shape,np.nan);power[valid]=low[valid]**2/high[valid]
    return dict(poisson2d=np.sqrt(2)*low,power=power,power_defined=valid)
