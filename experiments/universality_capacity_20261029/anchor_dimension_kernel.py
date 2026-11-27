"""Dimension-general bounded point placement; frozen H7 arithmetic extended to 3D."""
import os
os.environ.setdefault('NUMBA_CACHE_DIR','/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/numba-cache')
import numpy as np
from numba import njit, prange, set_num_threads


@njit(cache=True)
def loss_gradient(y, positives, weights, negatives, a, b, strength):
    loss=0.; gradient=np.zeros(len(y),np.float64)
    for j in range(len(positives)):
        delta=y-positives[j];t=0.
        for k in range(len(y)):t+=delta[k]*delta[k]
        t+=1e-4;u=a*t**b
        loss+=weights[j]*np.log1p(u)
        scale=weights[j]*2*b*u/(t*(1+u))
        for k in range(len(y)):gradient[k]+=scale*delta[k]
    if strength:
        for j in range(len(negatives)):
            delta=y-negatives[j];t=0.
            for k in range(len(y)):t+=delta[k]*delta[k]
            t+=1e-4;u=a*t**b
            loss+=strength/len(negatives)*np.log1p(1/u)
            scale=-strength/len(negatives)*2*b/(t*(1+u))
            for k in range(len(y)):gradient[k]+=scale*delta[k]
    return loss,gradient


@njit(cache=True)
def negative_rows(candidates, positive):
    rows=np.empty(128,np.int64);count=0
    for row in candidates:
        found=False
        for p in positive:
            if p==row:found=True;break
        if not found:
            rows[count]=row;count+=1
            if count==128:break
    assert count==128
    return rows


@njit(cache=True,parallel=True)
def solve(initial, layout, neighbors, weights, owner, candidates, a, b, strength):
    n=len(initial);out=np.empty((n,initial.shape[1]),np.float32);stats=np.zeros((n,9),np.float64)
    for i in prange(n):
        y=initial[i].astype(np.float64);positive=layout[neighbors[i]]
        negative=layout[negative_rows(candidates[owner[i]],neighbors[i])]
        initial_loss,gradient=loss_gradient(y,positive,weights[i],negative,a,b,strength)
        loss=initial_loss;accepted=0;backtracks=0;code=0
        for step in range(32):
            norm=np.sqrt((gradient*gradient).sum())
            if norm<=1e-10:code=1;break
            direction=np.minimum(np.maximum(gradient,-4.),4.)
            slope=(gradient*direction).sum();rate=.25;ok=False
            for trial in range(8):
                proposal=y-rate*direction
                value,newgradient=loss_gradient(proposal,positive,weights[i],negative,a,b,strength)
                if value<=loss-1e-4*rate*slope:
                    y=proposal;loss=value;gradient=newgradient;accepted+=1;ok=True;break
                rate*=.5;backtracks+=1
            if not ok:code=2;break
        out[i]=y.astype(np.float32)
        stored_loss,stored_gradient=loss_gradient(out[i].astype(np.float64),positive,weights[i],negative,a,b,strength)
        stats[i,0]=initial_loss;stats[i,1]=loss;stats[i,2]=stored_loss
        stats[i,3]=accepted;stats[i,4]=backtracks;stats[i,5]=np.sqrt((stored_gradient*stored_gradient).sum())
        stats[i,6]=np.sqrt(((out[i].astype(np.float64)-initial[i])**2).sum());stats[i,7]=code
        stats[i,8]=stored_loss-initial_loss
    return out,stats


def place(layout,neighbors,distances,owner,candidates,a,b,strength):
    from .hierarchy_math import interpolation
    set_num_threads(2)
    distances=np.asarray(distances,np.float64)
    width=np.maximum(distances[:,-1]-distances[:,0],1e-6)
    weights=np.exp(-(distances-distances[:,:1])/width[:,None]);weights/=weights.sum(1,keepdims=True)
    initial=interpolation(layout,neighbors,distances)
    out,stats=solve(initial,np.asarray(layout,np.float64),np.asarray(neighbors,np.int64),weights,
        np.asarray(owner,np.int64),np.asarray(candidates,np.int64),a,b,float(strength))
    assert np.isfinite(out).all() and np.isfinite(stats).all()
    assert np.all(stats[:,1]<=stats[:,0]+1e-10)
    assert np.all(stats[:,2]<=stats[:,0]+1e-6), 'Stored FP32 objective increase exceeds allowance'
    return out,stats
