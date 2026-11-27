"""Frozen-window query composition with reference-local radius normalization."""
import numpy as np
from . import query_window_fusion_core as old
from .queue_phase_v11 import injected

POLICIES=[dict(arm='fourstart_mass095_replay',kind='distance',placements=['four_start'],window='mass095',eligible=False),
    dict(arm='fourstart_mass098_replay',kind='distance',placements=['four_start'],window='mass098',eligible=False),
    dict(arm='halving_fine075_replay',kind='distance',placements=['halving8to4'],window='fine075',eligible=False),
    dict(arm='halving_owner_replay',kind='distance',placements=['halving8to4'],window='owner',eligible=False),
    dict(arm='halving_mass095',kind='distance',placements=['halving8to4'],window='mass095',eligible=True),
    dict(arm='halving_mass098',kind='distance',placements=['halving8to4'],window='mass098',eligible=True),
    dict(arm='halving_mass095_local025',kind='local_scale',placements=['halving8to4'],window='mass095',exponent=.25,eligible=True),
    dict(arm='halving_mass095_local050',kind='local_scale',placements=['halving8to4'],window='mass095',exponent=.5,eligible=True)]
ARMS=[p['arm'] for p in POLICIES]
SOURCE_ARMS=[p['arm'] for p in POLICIES if p['eligible']]
TARGETS={p['arm']:(None if p['window']=='owner' else 12) for p in POLICIES}
TOP_FIELDS=old.TOP_FIELDS


def radii(coordinates,workers=1,chunk=65536):
    """Exact cKDTree16-neighbor search; recompute distances in FP64 ordered sums."""
    from scipy.spatial import cKDTree
    points=np.asarray(coordinates,np.float64)
    assert points.ndim==2 and points.shape[1]==2 and len(points)>=16 and np.isfinite(points).all()
    assert isinstance(workers,int) and 1<=workers<=4 and isinstance(chunk,int) and chunk>0
    tree=cKDTree(points);raw=np.empty(len(points),np.float64)
    for first in range(0,len(points),chunk):
        last=min(first+chunk,len(points));query=points[first:last]
        _,indices=tree.query(query,k=16,eps=0,workers=workers)
        delta=points[indices]-query[:,None,:]
        squared=delta[:,:,0]*delta[:,:,0]+delta[:,:,1]*delta[:,:,1]
        # The16th item including self is the15th other reference. If duplicate
        # ties omit self from the returned16, their common radius is still zero.
        raw[first:last]=squared.max(axis=1)
    positive=raw[raw>0];degenerate=len(positive)==0
    median=float(np.median(positive)) if len(positive) else None
    floor=max(float(np.finfo(np.float64).tiny),1e-6*median) if median is not None else 1.
    effective=np.maximum(raw,floor)
    assert np.isfinite(raw).all() and (raw>=0).all() and np.isfinite(effective).all() and (effective>0).all()
    return raw,effective,dict(neighbor_rank=15,tree_query_k=16,point_count=len(points),coordinate_dimensions=2,
        positive_raw_median=median,floor=floor,zero_raw_count=int((raw==0).sum()),floored_count=int((raw<floor).sum()),
        degenerate_all_radii_zero=degenerate,raw_quantiles=np.quantile(raw,[0,.05,.5,.95,1]).tolist(),
        effective_quantiles=np.quantile(effective,[0,.05,.5,.95,1]).tolist())


def ordering(policy,queries,coordinates,radius_squared=None):
    if policy['kind']=='distance':return old.ordering(policy,queries,coordinates)
    assert policy['kind']=='local_scale' and policy['exponent'] in [.25,.5]
    q=np.asarray(queries,np.float64);r=np.asarray(coordinates,np.float64);radius=np.asarray(radius_squared,np.float64)
    assert q.shape==(1,2) and r.ndim==2 and r.shape[1]==2 and radius.shape==(len(r),)
    assert np.isfinite(q).all() and np.isfinite(r).all() and np.isfinite(radius).all() and (radius>0).all()
    return old.metrics._map_distance(q[0],r)/np.power(radius,policy['exponent'])


def score_view(policy,queries,coordinates,positions,reference_ids,truth_positions,weights,query_id,*,radius_squared=None):
    if policy['kind']=='distance':return old.score_view(policy,queries,coordinates,positions,reference_ids,truth_positions,weights,query_id)
    positions=np.asarray(positions);radius=np.asarray(radius_squared,np.float64)
    assert radius.shape==positions.shape and np.isfinite(radius).all() and (radius>0).all()
    valid=np.asarray(reference_ids)[positions]!=query_id;filtered=radius[valid]
    def order(p,q,r):return ordering(p,q,r,filtered)
    scorer=injected(old.score_view,ordering=order)
    return scorer(policy,queries,coordinates,positions,reference_ids,truth_positions,weights,query_id)
