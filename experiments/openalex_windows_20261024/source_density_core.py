"""Poisson neighbor-rank probabilities from independent training-anchor radii."""
import numpy as np
from scipy.special import gammaincc


def parameters(anchor_squared):
    radius=np.sqrt(np.maximum(np.sort(np.asarray(anchor_squared,np.float64),axis=1),0))
    outer=radius[:,-1]
    safe=np.maximum(radius,1e-6)
    denominator=np.log(safe[:,-1,None]/safe[:,:-1]).sum(axis=1)
    dimension=np.clip(14/np.maximum(denominator,1e-12),2,128)
    return outer,dimension


def probabilities(squared_distance,outer,dimension,reference_count):
    radius=np.sqrt(np.maximum(np.asarray(squared_distance,np.float64),0))
    logratio=np.log(np.maximum(radius,1e-12)/np.maximum(outer[:,None],1e-6))
    lograte=np.log(15*reference_count/2000000)+dimension[:,None]*logratio
    rate=np.exp(np.clip(lograte,-700,20))
    value=gammaincc(15,rate)
    degenerate=outer<1e-6
    value[degenerate]=(radius[degenerate]<1e-6).astype(float)
    assert np.isfinite(value).all() and ((value>=0)&(value<=1)).all()
    return value.astype(np.float32)
