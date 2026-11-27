"""Budgeted rectangle search using optimistic source-positive rank bounds."""
from collections import deque
import heapq
import numpy as np
from scipy.spatial import cKDTree
from experiments.openalex_windows_20261024.query_geometry_core import scores,full_scores

ARMS=['branch128','branch512','breadth512']
BUDGETS=dict(branch128=128,branch512=512,breadth512=512)


def checked(points,positive,lower,upper):
    points=np.asarray(points,np.float64);positive=np.asarray(positive,np.float64)
    lower=np.asarray(lower,np.float64);upper=np.asarray(upper,np.float64)
    assert points.ndim==2 and points.shape[1]==2 and len(points)>=15 and positive.shape==(15,2)
    assert lower.shape==upper.shape==(2,) and (upper>lower).all()
    assert all(np.isfinite(v).all() for v in [points,positive,lower,upper])
    assert ((points>=lower)&(points<=upper)).all() and ((positive>=lower)&(positive<=upper)).all()
    return points,positive,lower,upper


def prepare_bound(points,positive,lower,upper,tree=None):
    points,positive,lower,upper=checked(points,positive,lower,upper)
    tree=cKDTree(points) if tree is None else tree
    _,indices=tree.query(positive,k=min(64,len(points)),workers=1)
    assert all(len(np.unique(row))==len(row) for row in indices)
    competitors=points[indices];p=positive[:,None,:]
    coefficient=2*(p-competitors);constant=np.sum(competitors*competitors-p*p,axis=2)
    scale=np.maximum(abs(lower),abs(upper))
    magnitude=1+np.sum(competitors*competitors+p*p,axis=2)+2*np.sum((abs(p)+abs(competitors))*scale,axis=2)
    guard=64*np.finfo(np.float64).eps*magnitude
    assert np.isfinite(coefficient).all() and np.isfinite(constant).all() and np.isfinite(guard).all()
    return dict(coefficient=coefficient,constant=constant,guard=guard,competitor_indices=indices,
        lower=lower.copy(),upper=upper.copy())


def rectangle_bound(state,lower,upper):
    lower=np.asarray(lower,np.float64);upper=np.asarray(upper,np.float64)
    assert (lower>=state['lower']).all() and (upper<=state['upper']).all() and (upper>=lower).all()
    coefficient=state['coefficient']
    maximum=state['constant']+np.sum(coefficient*np.where(coefficient>=0,upper,lower),axis=2)
    guaranteed_closer=(maximum < -state['guard']).sum(axis=1)
    return float(np.count_nonzero(guaranteed_closer<15)/15)


def optimize(points,positive,baseline,lower,upper,arm):
    points,positive,lower,upper=checked(points,positive,lower,upper);assert arm in ARMS
    baseline=np.asarray(baseline,np.float64);assert baseline.shape==(2,) and np.isfinite(baseline).all()
    assert ((baseline>=lower)&(baseline<=upper)).all()
    current=baseline.copy();before=value=float(full_scores(points,current[None],positive)[0])
    tree=cKDTree(points);branch=arm.startswith('branch');root_width=upper-lower
    bounded=pruned=evaluated=serial=unsplittable=0;max_depth=0;terminal_upper=0.;maximum_frontier=0
    state=prepare_bound(points,positive,lower,upper,tree) if branch and value<1 else None
    heap=[];breadth=deque()
    def append(lo,hi,depth):
        nonlocal serial,bounded,pruned,maximum_frontier
        serial+=1
        if branch:
            optimistic=rectangle_bound(state,lo,hi);bounded+=1
            if optimistic<=value:pruned+=1;return
            area=float(np.prod((hi-lo)/root_width))
            heapq.heappush(heap,(-optimistic,-area,serial,depth,lo.copy(),hi.copy()))
            maximum_frontier=max(maximum_frontier,len(heap))
        else:
            breadth.append((serial,depth,lo.copy(),hi.copy()));maximum_frontier=max(maximum_frontier,len(breadth))
    if value<1:append(lower,upper,0)
    while (heap if branch else breadth) and evaluated<BUDGETS[arm] and value<1:
        if branch:
            negative,_,_,depth,lo,hi=heapq.heappop(heap);optimistic=-negative
            if optimistic<=value:
                pruned+=1+len(heap);heap.clear();break
        else:
            _,depth,lo,hi=breadth.popleft();optimistic=1.
        center=lo+(hi-lo)*.5
        candidate=float(scores(tree,points,center[None],positive)[0]);evaluated+=1;max_depth=max(max_depth,depth)
        if candidate>value:current=center.copy();value=candidate
        if value>=1:break
        axis=int(np.argmax((hi-lo)/root_width));mid=center[axis]
        if mid<=lo[axis] or mid>=hi[axis]:
            unsplittable+=1;terminal_upper=max(terminal_upper,optimistic);continue
        left_hi=hi.copy();left_hi[axis]=mid;right_lo=lo.copy();right_lo[axis]=mid
        append(lo,left_hi,depth+1);append(right_lo,hi,depth+1)
    if value>=1:remaining=1.
    elif branch:remaining=max(value,terminal_upper,(-heap[0][0] if heap else 0.))
    else:remaining=1. if breadth or terminal_upper else value
    verified=full_scores(points,np.vstack([baseline,current]),positive)
    np.testing.assert_array_equal(verified,[before,value]);assert value>=before and value<=remaining<=1
    assert ((current>=lower)&(current<=upper)).all()
    return dict(coordinates=current,proxy=value,initial_proxy=before,proxy_gain=value-before,
        evaluated_boxes=evaluated,bounded_boxes=bounded,pruned_boxes=pruned,unsplittable_boxes=unsplittable,
        maximum_depth=max_depth,maximum_frontier=maximum_frontier,remaining_frontier=len(heap) if branch else len(breadth),
        frontier_proxy_upper=remaining,frontier_proxy_gap=remaining-value,
        competitor_pairs=0 if state is None else int(np.prod(state['competitor_indices'].shape)),
        budget=BUDGETS[arm],early_exact_proxy_one=value==1.,budget_exhausted=evaluated==BUDGETS[arm],
        reference_rows=len(points),bound_scope='Training-anchor proxy with guarded FP64 affine bounds; not a formal floating-point or true-neighbor retrieval certificate.')
