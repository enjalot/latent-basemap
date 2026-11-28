"""Choose among existing query-search endpoints by owner-local order15 margin."""
import numpy as np
import time
from . import query_racing_core as parent
from experiments.openalex_windows_20261024.query_geometry_core import distance,full_scores

POLICIES=[dict(arm='halving8to4_replay',kind='control',eligible=False),
    dict(arm='maxmargin_tie',kind='maximum_margin',source_proxy_slack=0.,eligible=True),
    dict(arm='maxmargin_slack1',kind='maximum_margin',source_proxy_slack=1/15,eligible=True),
    dict(arm='minmargin_tie',kind='minimum_margin',source_proxy_slack=0.,eligible=False)]
ARMS=[p['arm'] for p in POLICIES]
SOURCE_ARMS=[p['arm'] for p in POLICIES if p['eligible']]


def margin(points,query,lower,upper,k=15):
    points=np.asarray(points,np.float64);q=np.asarray(query,np.float64);lo=np.asarray(lower,np.float64);hi=np.asarray(upper,np.float64)
    assert points.ndim==2 and points.shape[1]==2 and q.shape==lo.shape==hi.shape==(2,)
    assert all(np.isfinite(v).all() for v in [points,q,lo,hi]) and (hi>lo).all()
    assert ((points>=lo)&(points<=hi)).all() and ((q>=lo)&(q<=hi)).all() and 1<=k<=len(points)
    ds=distance(points,q[None])[0];order=np.argsort(ds,kind='stable');inside=order[:k];outside=order[k:]
    faces=np.r_[q-lo,hi-q];face=int(np.argmin(faces));box=float(faces[face]);geometric=None;pair=None;direction=None
    if len(outside):
        delta=points[outside][None,:,:]-points[inside][:,None,:]
        norm=np.sqrt(delta[:,:,0]*delta[:,:,0]+delta[:,:,1]*delta[:,:,1]);numerator=ds[outside][None,:]-ds[inside][:,None]
        assert (numerator>=0).all();radii=np.full(norm.shape,np.inf)
        np.divide(numerator,2*norm,out=radii,where=norm>0)
        if np.isfinite(radii).any():
            ai,bi=np.unravel_index(int(np.argmin(radii)),radii.shape);geometric=float(radii[ai,bi]);pair=[int(inside[ai]),int(outside[bi])]
            direction=delta[ai,bi]/norm[ai,bi]
    if geometric is None or box<=geometric:
        radius=box;kind='owner_face';normal=np.zeros(2);normal[face%2]=-1. if face<2 else 1.
    else:radius=geometric;kind='bisector';normal=direction
    assert np.isfinite(radius) and radius>=0
    return dict(radius=radius,owner_radius=box,geometric_radius=geometric,limiting_kind=kind,owner_face=face,
        limiting_pair=pair,limiting_direction=normal,top_indices=inside)


def select(policy,proxies,margins):
    scores=np.asarray(proxies,np.float64);radii=np.asarray(margins,np.float64)
    assert scores.shape==radii.shape and scores.ndim==1 and len(scores)>0
    assert np.isfinite(scores).all() and np.isfinite(radii).all() and (radii>=0).all()
    assert scores[0]==scores.max()
    if policy['kind']=='control':return 0
    threshold=np.float64(scores.max()-policy['source_proxy_slack']);eligible=np.flatnonzero(scores>=threshold)
    assert len(eligible) and eligible[0]==0
    sign=-1. if policy['kind']=='maximum_margin' else 1.;assert policy['kind'] in ['maximum_margin','minimum_margin']
    ranked=np.lexsort((eligible,-scores[eligible],sign*radii[eligible]))
    return int(eligible[ranked[0]])


def optimize(points,positive,initial,radius,lower,upper,owner_lower=None,owner_upper=None):
    owner_lower=lower if owner_lower is None else np.asarray(owner_lower,np.float64)
    owner_upper=upper if owner_upper is None else np.asarray(owner_upper,np.float64)
    assert (np.asarray(lower)>=owner_lower).all() and (np.asarray(upper)<=owner_upper).all()
    wall=time.perf_counter();cpu=time.process_time()
    replay=parent.optimize(points,positive,initial,radius,lower,upper,'halving8to4')
    base_cpu=time.process_time()-cpu;base_wall=time.perf_counter()-wall
    wall=time.perf_counter();cpu=time.process_time()
    bank=np.vstack([replay['coordinates'],initial,replay['first_coordinates'],replay['second_coordinates']])
    assert 4<=len(bank)<=18 and ((bank>=lower)&(bank<=upper)).all()
    proxies=full_scores(points,bank,positive);assert proxies[0]==proxies.max()==replay['proxy']
    details=[margin(points,q,owner_lower,owner_upper) for q in bank];radii=np.array([d['radius'] for d in details])
    margin_cpu=time.process_time()-cpu;margin_wall=time.perf_counter()-wall
    results={}
    for p in POLICIES:
        wall=time.perf_counter();cpu=time.process_time();chosen=select(p,proxies,radii)
        selection_cpu=time.process_time()-cpu;selection_wall=time.perf_counter()-wall
        results[p['arm']]=dict(coordinates=bank[chosen].copy(),proxy=float(proxies[chosen]),margin=float(radii[chosen]),candidate=chosen,
            selection_cpu_seconds=selection_cpu,selection_wall_seconds=selection_wall,
            inclusive_search_cpu_seconds=base_cpu+(0. if p['kind']=='control' else margin_cpu+selection_cpu),
            inclusive_search_wall_seconds=base_wall+(0. if p['kind']=='control' else margin_wall+selection_wall))
    np.testing.assert_array_equal(results['halving8to4_replay']['coordinates'],replay['coordinates'])
    assert results['maxmargin_tie']['proxy']==results['minmargin_tie']['proxy']==replay['proxy']
    return dict(parent=replay,bank=bank,proxies=proxies,margins=radii,margin_details=details,arms=results,
        parent_search_cpu_seconds=base_cpu,parent_search_wall_seconds=base_wall,margin_bank_cpu_seconds=margin_cpu,margin_bank_wall_seconds=margin_wall)
