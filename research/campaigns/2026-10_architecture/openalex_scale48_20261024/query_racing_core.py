"""Allocate identical rank-region sweeps uniformly or by a two-stage race."""
import numpy as np
from scipy.spatial import cKDTree
from .query_multistart_core import farthest_first
from .query_lines_core import line_candidates,limits
from experiments.openalex_windows_20261024.query_geometry_core import scores,full_scores

ARMS=['uniform6','halving8to4','uniform8']


def sweep(points,positive,initial,center,radius,lower,upper,phase,tree=None):
    assert phase in [0,1]
    tree=cKDTree(points) if tree is None else tree
    current=np.asarray(initial,np.float64).copy()
    value=float(scores(tree,points,current[None],positive)[0]);before=value;total=0
    for i in range(8):
        angle=np.pi*(i+.5*phase)/8;direction=np.array([np.cos(angle),np.sin(angle)])
        lo,hi=limits(current,direction,center,radius,lower,upper)
        if hi-lo<=1e-12*max(radius,1e-12):continue
        proposed,_=line_candidates(points,positive,current,direction,lo,hi)
        proposed=np.clip(proposed,lower,upper)
        exact=scores(tree,points,proposed,positive);total+=len(proposed)
        pick=int(np.argmax(exact))
        if exact[pick]>value:current=proposed[pick].copy();value=float(exact[pick])
    verified=full_scores(points,np.vstack([initial,current]),positive)
    np.testing.assert_array_equal(verified,[before,value]);assert value>=before
    assert ((current>=lower)&(current<=upper)).all()
    assert np.linalg.norm(current-center)<=radius+1e-9
    return current,value,total


def survivors(values,limit=4):
    values=np.asarray(values,np.float64);assert values.ndim==1 and np.isfinite(values).all()
    return np.lexsort((np.arange(len(values)),-values))[:limit]


def choose(points,positive,baseline,coordinates,indices):
    current=np.asarray(baseline,np.float64).copy()
    value=float(full_scores(points,current[None],positive)[0]);winner=-1
    for j in indices:
        proposed=coordinates[j];score=float(full_scores(points,proposed[None],positive)[0])
        if score>value:current=proposed.copy();value=score;winner=int(j)
    return current,value,winner


def optimize(points,positive,baseline,radius,lower,upper,arm):
    points=np.asarray(points,np.float64);positive=np.asarray(positive,np.float64)
    baseline=np.asarray(baseline,np.float64);lower=np.asarray(lower,np.float64);upper=np.asarray(upper,np.float64)
    assert arm in ARMS and positive.shape==(15,2) and points.ndim==2 and points.shape[1]==2
    assert np.isfinite(points).all() and np.isfinite(positive).all() and np.isfinite(baseline).all()
    assert radius>=0 and ((points>=lower)&(points<=upper)).all()
    assert ((positive>=lower)&(positive<=upper)).all() and ((baseline>=lower)&(baseline<=upper)).all()
    seed_indices=farthest_first(positive,6 if arm=='uniform6' else 8)
    centers=positive[seed_indices];tree=cKDTree(points);first=[];first_scores=[];second=[]
    counts=np.zeros((len(centers),2),np.int64);performed=np.zeros((len(centers),2),bool)
    for j,center in enumerate(centers):
        position,value,count=sweep(points,positive,center,center,radius,lower,upper,0,tree)
        first.append(position);first_scores.append(value);counts[j,0]=count;performed[j,0]=True
    first=np.asarray(first);first_scores=np.asarray(first_scores)
    selected=survivors(first_scores) if arm=='halving8to4' else np.arange(len(centers))
    # Keep original farthest-first order when resolving final coordinate ties.
    selected=np.sort(selected);second=first.copy()
    for j in selected:
        position,value,count=sweep(points,positive,first[j],centers[j],radius,lower,upper,1,tree)
        second[j]=position;counts[j,1]=count;performed[j,1]=True
        assert value>=first_scores[j]
    position,value,winner=choose(points,positive,baseline,second,range(len(centers)))
    assert value>=float(full_scores(points,baseline[None],positive)[0])
    assert ((position>=lower)&(position<=upper)).all()
    return dict(coordinates=position,proxy=value,seed_indices=seed_indices,first_coordinates=first,
        first_scores=first_scores,second_coordinates=second,survivors=selected,winner=winner,
        proposals=counts,performed=performed,sweeps=int(performed.sum()))
