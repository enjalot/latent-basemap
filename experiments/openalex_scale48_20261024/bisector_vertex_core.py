"""Bounded local bisector-arrangement proposals for inverse query placement."""
from itertools import product
import numpy as np
from scipy.spatial import cKDTree
from .spatial_branch_search_core import checked
from .source_directed_ray_core import unique_rows,line_interval
from .query_lines_core import line_candidates
from experiments.openalex_windows_20261024.query_geometry_core import scores,full_scores

ARMS=['vertex32','vertex64','normal32']
EPS=np.finfo(np.float64).eps


def bisectors(points,positive,baseline,width):
    distance=((points-baseline)**2).sum(1)
    indices=np.lexsort((np.arange(len(points)),distance))[:min(128,len(points))]
    negative=points[indices]
    keep=~np.any(np.all(negative[:,None,:]==positive[None,:,:],axis=2),axis=1)
    negative=negative[keep];indices=indices[keep]
    if not len(negative):return dict(lines=np.empty((0,3)),pairs=np.empty((0,2),np.int64),pool_rows=indices)
    coefficient=2*(negative[None]-positive[:,None])*width
    rhs=((negative-baseline)**2).sum(1)[None]-((positive-baseline)**2).sum(1)[:,None]
    lengths=np.sqrt((coefficient**2).sum(2));assert (lengths>0).all()
    normal=coefficient/lengths[:,:,None];rhs=rhs/lengths
    sign=np.where(normal[:,:,0]!=0,np.sign(normal[:,:,0]),np.sign(normal[:,:,1]))
    normal*=sign[:,:,None];rhs*=sign
    lines=np.c_[normal.reshape(-1,2),rhs.ravel()]
    pairs=np.c_[np.repeat(np.arange(15),len(negative)),np.tile(indices,15)]
    _,first=np.unique(lines,axis=0,return_index=True);first=np.sort(first)
    order=first[np.argsort(abs(lines[first,2]),kind='stable')]
    assert np.isfinite(lines).all()
    return dict(lines=lines[order],pairs=pairs[order],pool_rows=indices)


def arrangement(lines,lower,upper):
    lines=np.asarray(lines,np.float64);assert lines.ndim==2 and lines.shape[1]==3
    walls=np.array([[1,0,lower[0]],[1,0,upper[0]],[0,1,lower[1]],[0,1,upper[1]]],np.float64)
    all_lines=np.vstack([lines,walls]);normal=all_lines[:,:2];rhs=all_lines[:,2]
    left,right=np.triu_indices(len(all_lines),1);a,b=normal[left],normal[right]
    determinant=a[:,0]*b[:,1]-a[:,1]*b[:,0];nonparallel=abs(determinant)>64*EPS
    lp,rp=left[nonparallel],right[nonparallel];a,b=normal[lp],normal[rp];det=determinant[nonparallel]
    vertices=np.c_[(rhs[lp]*b[:,1]-a[:,1]*rhs[rp])/det,(a[:,0]*rhs[rp]-rhs[lp]*b[:,0])/det]
    inside=np.isfinite(vertices).all(1)&((vertices>=lower)&(vertices<=upper)).all(1)
    vertices=vertices[inside];lp,rp=lp[inside],rp[inside];a,b=normal[lp],normal[rp]
    corners=np.array(list(product(*zip(lower,upper))),np.float64)
    counters=dict(candidate_pairs=len(left),nonparallel_pairs=int(nonparallel.sum()),parallel_pairs=int((~nonparallel).sum()),
        valid_vertices=len(vertices),raw_probes=4*len(vertices),skipped_small_crossings=0,contained_probes=0)
    if not len(vertices):return np.vstack([np.zeros((1,2)),corners]),counters
    direction=np.stack([a+b,a-b,-a+b,-a-b],axis=1).reshape(-1,2)
    lengths=np.sqrt((direction**2).sum(1));assert (lengths>0).all();direction/=lengths[:,None]
    origin=np.repeat(vertices,4,axis=0)
    numerator=rhs[None]-origin@normal.T;denominator=direction@normal.T
    times=np.full_like(numerator,np.inf)
    np.divide(numerator,denominator,out=times,where=denominator!=0)
    row=np.arange(len(origin));times[row,np.repeat(lp,4)]=np.inf;times[row,np.repeat(rp,4)]=np.inf
    tolerance=128*EPS*(1+np.linalg.norm(origin,axis=1))
    counters['skipped_small_crossings']=int(((times>0)&(times<=tolerance[:,None])).sum())
    times[~((times>tolerance[:,None])&np.isfinite(times))]=np.inf
    step=times.min(1);finite=np.isfinite(step)
    proposed=origin[finite]+.5*step[finite,None]*direction[finite]
    proposed=proposed[np.isfinite(proposed).all(1)&((proposed>=lower)&(proposed<=upper)).all(1)]
    counters['contained_probes']=len(proposed)
    return np.vstack([np.zeros((1,2)),corners,vertices,proposed]),counters


def optimize(points,positive,baseline,lower,upper,arm):
    points,positive,lower,upper=checked(points,positive,lower,upper);assert arm in ARMS
    baseline=np.asarray(baseline,np.float64)
    assert baseline.shape==(2,) and np.isfinite(baseline).all() and ((baseline>=lower)&(baseline<=upper)).all()
    tree=cKDTree(points);before=value=float(full_scores(points,baseline[None],positive)[0]);current=baseline.copy()
    width=upper-lower;proposals=0;counters={};selected=0;pool_count=0;line_calls=0
    if value<1:
        pool=bisectors(points,positive,baseline,width);pool_count=len(pool['pool_rows']);available=pool['lines']
        selected=min(64 if arm=='vertex64' else 32,len(available))
        if arm=='normal32':
            for normal in available[:32,:2]:
                direction=normal*width;lo,hi=line_interval(current,direction,lower,upper)
                if hi<=lo:continue
                proposed,_=line_candidates(points,positive,current,direction,lo,hi,k=15,limit=32);line_calls+=1
                proposed=np.clip(proposed,lower,upper);exact=scores(tree,points,proposed,positive);proposals+=len(proposed)
                pick=int(np.argmax(exact))
                if exact[pick]>value:current=proposed[pick].copy();value=float(exact[pick])
                if value==1.:break
        else:
            pieces=[]
            for count in ([32,64] if arm=='vertex64' else [32]):
                piece,stats=arrangement(available[:count],(lower-baseline)/width,(upper-baseline)/width);pieces.append(piece)
                for k,v in stats.items():counters[k]=counters.get(k,0)+v
            proposed=np.clip(baseline+np.concatenate(pieces)*width,lower,upper)
            # Preserve the exact original request in first position, including
            # when subtraction/addition in the chart would round differently.
            proposed[0]=baseline;proposed=proposed[unique_rows(proposed)];proposals=len(proposed)
            for start in range(0,len(proposed),512):
                block=proposed[start:start+512];exact=scores(tree,points,block,positive);pick=int(np.argmax(exact))
                if exact[pick]>value:current=block[pick].copy();value=float(exact[pick])
            assert proposals<=(14545 if arm=='vertex64' else 3155)
    verified=full_scores(points,np.vstack([baseline,current]),positive)
    np.testing.assert_array_equal(verified,[before,value]);assert value>=before and ((current>=lower)&(current<=upper)).all()
    if value==before:np.testing.assert_array_equal(current,baseline)
    return dict(coordinates=current,proxy=value,initial_proxy=before,proxy_gain=value-before,proposals=proposals,
        selected_bisectors=selected,competitor_pool_rows=pool_count,normal_line_calls=line_calls,**counters,
        movement=float(np.linalg.norm(current-baseline)),normalized_owner_movement=float(np.linalg.norm((current-baseline)/width)),
        early_exact_proxy_one=value==1.,reference_rows=len(points))
