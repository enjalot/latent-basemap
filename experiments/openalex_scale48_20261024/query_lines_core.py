"""Rank-region proposals along bounded lines; exact scoring accepts every move.

Squared-distance differences are affine along a line. Each source-positive
rank changes only at its bisectors with the frozen reference points. Sweeping
those events proposes high-overlap intervals without building a planar diagram.
This is a finite direction search, not a global optimality certificate.
"""
import numpy as np
from scipy.spatial import cKDTree
from experiments.openalex_windows_20261024.query_geometry_core import scores,full_scores


def line_candidates(points,positive,origin,direction,lo,hi,k=15,limit=32):
    assert lo<hi and len(points)>=k
    dx=points-origin;px=positive-origin
    norm=(dx*dx).sum(axis=1);pnorm=(px*px).sum(axis=1)
    projection=dx@direction;pprojection=px@direction
    times=[];changes=[];initial=0.
    for j in range(len(positive)):
        intercept=pnorm[j]-norm;slope=2*(projection-pprojection[j])
        variable=slope!=0
        event=np.full(len(points),np.inf);event[variable]=-intercept[variable]/slope[variable]
        mask=variable & (event>lo) & (event<hi)
        t=event[mask];increment=np.sign(slope[mask]).astype(np.int64)
        order=np.argsort(t,kind='stable');t=t[order];increment=increment[order]
        if len(t):
            unique,starts=np.unique(t,return_index=True);increment=np.add.reduceat(increment,starts);t=unique
            probe=lo+(t[0]-lo)*.5
        else:probe=lo+(hi-lo)*.5
        rank=int(np.count_nonzero(intercept+slope*probe>0))
        ties=int(np.count_nonzero((intercept==0)&(slope==0)));assert ties>=1
        first=float(np.clip((k-rank)/ties,0,1));initial+=first
        if len(t):
            credit=np.clip((k-rank-np.cumsum(increment))/ties,0,1)
            delta=np.diff(np.r_[first,credit]);keep=delta!=0
            times.extend(t[keep]);changes.extend(delta[keep])
    if times:
        times=np.asarray(times);changes=np.asarray(changes);order=np.argsort(times,kind='stable')
        times=times[order];changes=changes[order];t,starts=np.unique(times,return_index=True)
        changes=np.add.reduceat(changes,starts);value=np.r_[initial,initial+np.cumsum(changes)]/k
    else:t=np.empty(0);value=np.array([initial/k])
    boundaries=np.r_[lo,t,hi];mid=boundaries[:-1]+.5*np.diff(boundaries)
    assert len(mid)==len(value) and np.isfinite(value).all()
    order=np.lexsort((mid,abs(mid),-value))[:limit]
    return origin+mid[order,None]*direction,value[order]


def limits(origin,direction,center,radius,lower,upper):
    off=origin-center;b=float(off@direction);disc=b*b+radius*radius-float(off@off)
    assert disc>=-1e-9*max(radius*radius,1.)
    root=np.sqrt(max(disc,0));lo,hi=-b-root,-b+root
    for axis in range(2):
        if direction[axis]!=0:
            a=(lower[axis]-origin[axis])/direction[axis];b=(upper[axis]-origin[axis])/direction[axis]
            lo=max(lo,min(a,b));hi=min(hi,max(a,b))
        else:assert lower[axis]<=origin[axis]<=upper[axis]
    return lo,hi


def improve(points,positive,initial,center,radius,lower,upper,sweeps=2,directions=8):
    tree=cKDTree(points);current=np.asarray(initial,np.float64).copy()
    value=float(scores(tree,points,current[None],positive)[0]);initial_value=value
    stages=[];counts=[];total=0
    for sweep in range(sweeps):
        for i in range(directions):
            angle=np.pi*(i+.5*sweep)/directions;direction=np.array([np.cos(angle),np.sin(angle)])
            lo,hi=limits(current,direction,center,radius,lower,upper)
            if hi-lo<=1e-12*max(radius,1e-12):continue
            proposed,predicted=line_candidates(points,positive,current,direction,lo,hi)
            proposed=np.clip(proposed,lower,upper)
            exact=scores(tree,points,proposed,positive);total+=len(proposed)
            pick=int(np.argmax(exact))
            if exact[pick]>value:
                current=proposed[pick].copy();value=float(exact[pick])
        stages.append(current.copy());counts.append(value)
    verified=full_scores(points,np.vstack([initial,*stages]),positive)
    np.testing.assert_array_equal(verified,np.r_[initial_value,counts])
    assert (np.diff(verified)>=0).all()
    assert np.all((np.asarray(stages)>=lower)&(np.asarray(stages)<=upper))
    assert (np.linalg.norm(np.asarray(stages)-center,axis=1)<=radius+1e-9).all()
    return np.asarray(stages),np.asarray(counts),total
