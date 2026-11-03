"""R49: expand frozen source-anchor starts and diversify second-pass allocation."""
import itertools
import numpy as np
from scipy.spatial import cKDTree
from . import query_racing_core as racing
from .query_multistart_core import farthest_first
from experiments.openalex_windows_20261024.query_geometry_core import full_scores

ARMS=['halving8to4_replay','uniform8_replay','halving15to4','diverse15to4','uniform15']
ELIGIBLE=['halving15to4','diverse15to4']
QUALITY=4.
JITTER=1e-12


def diverse_survivors(coordinates,values,centers,limit=4):
    coordinates=np.asarray(coordinates,np.float64);values=np.asarray(values,np.float64);centers=np.asarray(centers,np.float64)
    n=len(values)
    assert coordinates.shape==centers.shape==(n,2) and 1<=n<=15 and 1<=limit<=4
    assert np.isfinite(coordinates).all() and np.isfinite(centers).all() and np.isfinite(values).all()
    assert ((values>=0)&(values<=1)).all()
    if n<=limit:return np.arange(n),dict(sigma=0.,subsets=1,objective=None)
    distances=np.sqrt(np.square(centers[:,None]-centers[None,:]).sum(2))
    positive=distances[np.triu_indices(n,1)];positive=positive[positive>0]
    if not len(positive):return np.sort(racing.survivors(values,limit)),dict(sigma=0.,subsets=0,objective=None)
    sigma=float(np.median(positive))
    d2=np.square(coordinates[:,None]-coordinates[None,:]).sum(2)
    kernel=np.exp(-d2/(2*sigma*sigma))+JITTER*np.eye(n)
    subsets=np.asarray(list(itertools.combinations(range(n),limit)),np.int32)
    sub=kernel[subsets[:,:,None],subsets[:,None,:]]
    sign,logdet=np.linalg.slogdet(sub);assert (sign>0).all() and np.isfinite(logdet).all()
    objective=2*QUALITY*values[subsets].sum(1)+logdet
    selected=int(np.argmax(objective))
    return subsets[selected],dict(sigma=sigma,subsets=len(subsets),objective=float(objective[selected]))


def expanded(points,positive,baseline,radius,lower,upper,arm,limit=15):
    points=np.asarray(points,np.float64);positive=np.asarray(positive,np.float64)
    baseline=np.asarray(baseline,np.float64);lower=np.asarray(lower,np.float64);upper=np.asarray(upper,np.float64)
    assert arm in ['halving15to4','diverse15to4','uniform15'] and positive.shape==(15,2)
    assert points.ndim==2 and points.shape[1]==2 and np.isfinite(points).all() and np.isfinite(positive).all()
    assert np.isfinite(baseline).all() and radius>=0 and np.isfinite(radius)
    assert ((points>=lower)&(points<=upper)).all() and ((positive>=lower)&(positive<=upper)).all()
    assert ((baseline>=lower)&(baseline<=upper)).all()
    seed_indices=farthest_first(positive,limit);centers=positive[seed_indices];tree=cKDTree(points)
    first=[];first_scores=[];counts=np.zeros((len(centers),2),np.int64);performed=np.zeros_like(counts,bool)
    for j,center in enumerate(centers):
        position,value,count=racing.sweep(points,positive,center,center,radius,lower,upper,0,tree)
        first.append(position);first_scores.append(value);counts[j,0]=count;performed[j,0]=True
    first=np.asarray(first);first_scores=np.asarray(first_scores);diversity=dict(sigma=0.,subsets=0,objective=None)
    if arm=='diverse15to4':selected,diversity=diverse_survivors(first,first_scores,centers)
    elif arm=='halving15to4':selected=racing.survivors(first_scores)
    else:selected=np.arange(len(centers))
    selected=np.sort(selected);second=first.copy()
    for j in selected:
        position,value,count=racing.sweep(points,positive,first[j],centers[j],radius,lower,upper,1,tree)
        second[j]=position;counts[j,1]=count;performed[j,1]=True
        assert value>=first_scores[j]
    position,value,winner=racing.choose(points,positive,baseline,second,range(len(centers)))
    assert value>=float(full_scores(points,baseline[None],positive)[0])
    assert ((position>=lower)&(position<=upper)).all()
    return dict(coordinates=position,proxy=value,seed_indices=seed_indices,first_coordinates=first,
        first_scores=first_scores,second_coordinates=second,survivors=selected,winner=winner,
        proposals=counts,performed=performed,sweeps=int(performed.sum()),diversity=diversity)


def optimize(points,positive,original,halving,radius,lower,upper,arm):
    assert arm in ARMS
    if arm.endswith('_replay'):
        result=racing.optimize(points,positive,original,radius,lower,upper,arm.removesuffix('_replay'))
        result['diversity']=dict(sigma=0.,subsets=0,objective=None)
        return result
    # The unpruned series retains the original baseline for its held-out forecast.
    baseline=original if arm=='uniform15' else halving
    return expanded(points,positive,baseline,radius,lower,upper,arm)
