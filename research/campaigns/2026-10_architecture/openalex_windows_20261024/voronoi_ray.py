"""Ray clipping to an anchor's exact within-tile Voronoi cell."""
import numpy as np


def place(tree, points, center, direction, lower, upper):
    center=np.asarray(center,np.float64);direction=np.asarray(direction,np.float64)
    lower=np.broadcast_to(lower,center.shape);upper=np.broadcast_to(upper,center.shape)
    amplitude=np.sqrt(np.sum(direction*direction,axis=1))
    assert np.isfinite(center).all()and np.isfinite(direction).all()and (amplitude<=1+1e-12).all()
    assert np.all((center>=lower)&(center<=upper))
    amplitude=np.minimum(amplitude,1)
    unit=np.divide(direction,amplitude[:,None],out=np.zeros_like(direction),where=amplitude[:,None]>0)
    room=np.full_like(center,np.inf)
    np.divide(upper-center,unit,out=room,where=unit>0)
    np.divide(lower-center,unit,out=room,where=unit<0)
    limit=np.min(room,axis=1);limit[amplitude==0]=0
    assert np.isfinite(limit).all()and (limit>=0).all()
    iterations=np.zeros(len(center),np.int32);unresolved=np.zeros(len(center),bool)
    # Each violating generator supplies one exact half-plane constraint.
    # Start at the tile boundary, so successive bounds remain >= the true exit.
    for _ in range(64):
        trial=center+limit[:,None]*unit
        _,ix=tree.query(trial,k=1,workers=1)
        difference=points[ix]-center
        numerator=np.sum(difference*difference,axis=1)
        denominator=2*np.sum(unit*difference,axis=1)
        bound=np.divide(numerator,denominator,out=np.full(len(center),np.inf),where=denominator>0)
        update=(amplitude>0)&(numerator>0)&(bound<limit*(1-16*np.finfo(np.float64).eps))
        unresolved=update
        if not update.any():break
        limit[update]=np.maximum(0,bound[update]);iterations[update]+=1
    result=center+(.9*amplitude*limit)[:,None]*unit
    nearest,ix=tree.query(result,k=1,workers=1)
    own_distance=np.sqrt(np.sum((result-center)**2,axis=1))
    tolerance=32*np.finfo(np.float64).eps*np.maximum(1,np.max(np.abs(center),axis=1))
    fallback=unresolved|(nearest+tolerance<own_distance)|np.any((result<lower)|(result>upper),axis=1)
    if fallback.any():
        if len(points)>1:gap=tree.query(center[fallback],k=2,workers=1)[0][:,1]
        else:gap=np.full(int(fallback.sum()),np.inf)
        margin=np.minimum(center[fallback]-lower[fallback],upper[fallback]-center[fallback]).min(axis=1)
        safe=np.minimum(.45*gap,.9*margin)
        result[fallback]=center[fallback]+safe[:,None]*direction[fallback]
    assert np.isfinite(result).all()and np.all((result>=lower)&(result<=upper))
    nearest,_=tree.query(result,k=1,workers=1)
    own_distance=np.sqrt(np.sum((result-center)**2,axis=1))
    assert np.all(nearest+tolerance>=own_distance)
    return result,dict(extent=limit,iterations=iterations,fallback=fallback)
