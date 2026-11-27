"""Use a fixed window's source neighbors while keeping query corrections local."""
import numpy as np
from .query_lines_core import improve
from experiments.openalex_windows_20261024.query_geometry_core import full_scores

ARMS=['halving_frozen','owner15_extra2','window15_ownerneg','window15_windowneg','window15_guarded']
SEARCH_ARMS=ARMS[1:4]


def source_cosine(query,references):
    q=np.asarray(query,np.float64);r=np.asarray(references,np.float64)
    assert q.ndim==1 and r.ndim==2 and r.shape[1]==len(q) and len(q)>0
    assert np.isfinite(q).all() and np.isfinite(r).all()
    qn=float(np.sqrt(np.einsum('i,i->',q,q,optimize=False)))
    rn=np.sqrt(np.einsum('ij,ij->i',r,r,optimize=False))
    assert qn>0 and np.isfinite(qn) and (rn>0).all() and np.isfinite(rn).all()
    cosine=np.einsum('ij,j->i',r,q,optimize=False)/(rn*qn)
    return 1.-np.clip(cosine,-1.,1.)


def select_source(distances,reference_ids,query_id):
    d=np.asarray(distances,np.float64);ids=np.asarray(reference_ids)
    assert d.ndim==ids.ndim==1 and d.shape==ids.shape and np.isfinite(d).all()
    assert np.issubdtype(ids.dtype,np.integer) and len(np.unique(ids))==len(ids)
    valid=np.flatnonzero(ids!=query_id);assert len(valid)>=15
    return valid[np.lexsort((ids[valid],d[valid]))[:15]]


def validate(points,owner,owner_positive,window_positive,initial,radius,lower,upper):
    points=np.asarray(points,np.float64);owner=np.asarray(owner)
    a,b=np.asarray(owner_positive),np.asarray(window_positive)
    initial=np.asarray(initial,np.float64);lower=np.asarray(lower,np.float64);upper=np.asarray(upper,np.float64)
    assert points.ndim==2 and points.shape[1]==2 and np.isfinite(points).all()
    assert owner.shape==(len(points),) and owner.dtype==np.bool_ and owner.sum()>=15
    for ids in [a,b]:
        assert ids.shape==(15,) and np.issubdtype(ids.dtype,np.integer) and len(np.unique(ids))==15
        assert ((ids>=0)&(ids<len(points))).all()
    assert owner[a].all() and initial.shape==lower.shape==upper.shape==(2,)
    assert np.isfinite(initial).all() and np.isfinite(lower).all() and np.isfinite(upper).all()
    assert (upper>lower).all() and ((initial>=lower)&(initial<=upper)).all()
    assert np.isfinite(radius) and radius>=0
    return points,owner,a,b,initial,lower,upper


def assess(points,owner,owner_positive,window_positive,coordinates):
    coordinates=np.atleast_2d(coordinates)
    return np.c_[full_scores(points[owner],coordinates,points[owner_positive]),
        full_scores(points,coordinates,points[window_positive])]


def search(points,owner,owner_positive,window_positive,initial,radius,lower,upper,arm):
    points,owner,a,b,initial,lower,upper=validate(points,owner,owner_positive,window_positive,initial,radius,lower,upper)
    assert arm in SEARCH_ARMS
    if arm=='owner15_extra2':negatives,positive=points[owner],points[a]
    elif arm=='window15_ownerneg':negatives,positive=points[owner],points[b[owner[b]]]
    else:negatives,positive=points,points[b]
    if len(positive):
        stages,scores,count=improve(negatives,positive,initial,initial,radius,lower,upper,sweeps=2,directions=8)
    else:stages=np.tile(initial,(2,1));scores=np.zeros(2);count=0
    coordinates=stages[-1];verified=full_scores(negatives,np.vstack([initial,stages]),positive)
    np.testing.assert_array_equal(verified[1:],scores)
    assert (np.diff(verified)>=0).all() and ((coordinates>=lower)&(coordinates<=upper)).all()
    assert np.linalg.norm(coordinates-initial)<=radius+1e-9
    return dict(coordinates=coordinates,stages=stages,objective_scores=verified,proposals=count)


def guarded(points,owner,owner_positive,initial,candidate):
    scores=full_scores(points[owner],np.vstack([initial,candidate]),points[owner_positive])
    accepted=bool(scores[1]>=scores[0])
    return np.array(candidate if accepted else initial,copy=True),accepted
