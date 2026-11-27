"""Bounded independent query proposals scored against a frozen local point set."""
import numpy as np
from itertools import combinations

PAIRS=np.array(list(combinations(range(15),2)),np.int32)
TRIPLES=np.array(list(combinations(range(15),3)),np.int32)


def proposals(positive,initial,optimized,lower,upper,radius):
    points=np.concatenate([optimized[None],initial[None],positive,positive[PAIRS].mean(axis=1),positive[TRIPLES].mean(axis=1)])
    offset=points-initial;length=np.sqrt((offset*offset).sum(axis=1))
    points=initial+offset*np.minimum(1.,radius/np.maximum(length,1e-300))[:,None]
    points=np.clip(points,lower,upper)
    # Preserve the qualified optimized candidate exactly; its trust cap is already checked.
    assert np.linalg.norm(optimized-initial)<=radius+1e-10
    points[0]=optimized
    assert np.isfinite(points).all()
    return points


def distance(points,queries):
    delta=queries[:,None,0]-points[None,:,0];result=delta*delta
    delta=queries[:,None,1]-points[None,:,1];return result+delta*delta


def scores(tree,points,positions,positive,k=15):
    width=min(max(32,2*k),len(points));_,ix=tree.query(positions,k=width,workers=1)
    x=points[ix];delta=positions[:,None,0]-x[:,:,0];d=delta*delta
    delta=positions[:,None,1]-x[:,:,1];d+=delta*delta
    cutoff=np.partition(d,k-1,axis=1)[:,k-1]
    strict=(d<cutoff[:,None]).sum(axis=1);ties=(d==cutoff[:,None]).sum(axis=1)
    extended=np.flatnonzero((d<=cutoff[:,None]).all(axis=1))
    for row in extended:
        rad=np.nextafter(np.sqrt(cutoff[row]),np.inf)*(1+1e-12)+1e-14
        neighbors=tree.query_ball_point(positions[row],rad)
        exact=distance(points[np.asarray(neighbors,dtype=np.int64)],positions[row:row+1])[0]
        strict[row]=(exact<cutoff[row]).sum();ties[row]=(exact==cutoff[row]).sum()
    assert (strict<k).all() and (strict+ties>=k).all()
    pd=distance(positive,positions);credit=(pd<cutoff[:,None]).sum(axis=1)+(pd==cutoff[:,None]).sum(axis=1)*(k-strict)/ties
    return credit/k


def full_scores(points,positions,positive,k=15):
    d=distance(points,positions);cutoff=np.partition(d,k-1,axis=1)[:,k-1]
    strict=(d<cutoff[:,None]).sum(axis=1);ties=(d==cutoff[:,None]).sum(axis=1);pd=distance(positive,positions)
    return ((pd<cutoff[:,None]).sum(axis=1)+(pd==cutoff[:,None]).sum(axis=1)*(k-strict)/ties)/k
