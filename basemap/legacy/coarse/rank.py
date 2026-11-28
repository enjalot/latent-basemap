"""Exact FP64 ball counts with outward-rounded kd-tree box bounds.

Only complete boxes are counted without point distances. A box intersecting
the floating-point threshold shell is descended to exact component arithmetic.
This is an execution experiment; it changes no score definition.
"""
from __future__ import annotations
import numpy as np
from numba import njit, prange, set_num_threads
from scipy.spatial import cKDTree
from .protocol import _map_distance, _validate_truth
from .protocol import array_sha256


@njit(cache=True)
def _distance_bounds(query, lower, upper):
    low=0.0;high=0.0
    for axis in range(len(query)):
        a=abs(lower[axis]-query[axis]);b=abs(upper[axis]-query[axis])
        nearest=0.0 if lower[axis]<=query[axis]<=upper[axis] else min(a,b)
        nearest=np.nextafter(nearest,0.0)
        farthest=np.nextafter(max(a,b),np.inf)
        low=np.nextafter(low+np.nextafter(nearest*nearest,0.0),0.0)
        high=np.nextafter(high+np.nextafter(farthest*farthest,np.inf),np.inf)
    return low,high


@njit(cache=True,parallel=True)
def _count(queries, references, reference_ids, query_ids, offsets, target_distances,
           permutation, self_locations, left, right, begins, ends, lower, upper):
    strict=np.zeros(len(target_distances),np.int64)
    ties=np.zeros(len(target_distances),np.int64)
    visits=np.zeros(len(queries),np.int64)
    for q in prange(len(queries)):
        for ti in range(offsets[q],offsets[q+1]):
            target=target_distances[ti];stack=np.empty(64,np.int64);size=1;stack[0]=0
            ns=0;nt=0;nv=0
            while size:
                size-=1;node=stack[size];nv+=1
                lo,hi=_distance_bounds(queries[q],lower[node],upper[node])
                if lo>target:continue
                if hi<target:
                    ns+=ends[node]-begins[node]
                    if begins[node]<=self_locations[q]<ends[node]:ns-=1
                    continue
                if left[node]>=0:
                    stack[size]=left[node];stack[size+1]=right[node];size+=2
                    continue
                for pos in range(begins[node],ends[node]):
                    row=permutation[pos]
                    if reference_ids[row]==query_ids[q]:continue
                    distance=0.0
                    for axis in range(queries.shape[1]):
                        delta=references[row,axis]-queries[q,axis]
                        distance+=delta*delta
                    if distance<target:ns+=1
                    elif distance==target:nt+=1
            strict[ti]=ns;ties[ti]=nt;visits[q]+=nv
    return strict,ties,visits


def _flatten(tree, points):
    records=[]
    def visit(node,lower,upper,depth=0):
        assert depth<62, "Tree exceeds the qualified traversal stack depth."
        index=len(records);records.append(None)
        if node.split_dim<0:left=right=-1
        else:
            cut=int(node.split_dim);lo_upper=upper.copy();lo_upper[cut]=node.split
            hi_lower=lower.copy();hi_lower[cut]=node.split
            left=visit(node.lesser,lower,lo_upper,depth+1);right=visit(node.greater,hi_lower,upper,depth+1)
        records[index]=(left,right,node.start_idx,node.end_idx,lower,upper)
        return index
    visit(tree.tree,points.min(axis=0),points.max(axis=0))
    return tuple(np.asarray([r[i] for r in records],dtype=np.int64 if i<4 else np.float64) for i in range(6))


def exact_map_rank_tree(query_map,reference_map,query_ids,reference_ids,truth,*,k=15,dense_candidate_fraction=None,allow_float64=False):
    qm=np.asarray(query_map);rm=np.asarray(reference_map)
    if k!=15 or len(rm)<16:raise ValueError('Canonical top15 panels require at least sixteen references.')
    # Arithmetic below is float64 either way; allow_float64 admits float64 artifacts (e.g. tile maps) unrounded.
    allowed=(np.float32,np.float64) if allow_float64 else (np.float32,)
    if qm.dtype not in allowed or rm.dtype not in allowed or qm.dtype!=rm.dtype:
        raise TypeError('This qualified backend accepts the canonical FP32 coordinate artifacts only.')
    if qm.ndim!=2 or rm.ndim!=2 or qm.shape[1]!=rm.shape[1] or not len(rm):raise ValueError('Map dimensions differ.')
    if not np.isfinite(qm).all() or not np.isfinite(rm).all():raise ValueError('Nonfinite map.')
    qi=np.asarray(query_ids);ri=np.asarray(reference_ids)
    if qi.dtype.kind not in 'iu' or ri.dtype.kind not in 'iu':raise TypeError('Integer stable IDs required.')
    qi=qi.astype(np.int64,copy=False);ri=ri.astype(np.int64,copy=False)
    if qi.shape!=(len(qm),) or ri.shape!=(len(rm),) or len(np.unique(ri))!=len(ri):raise ValueError('Malformed stable IDs.')
    offsets,truth_ids,_=_validate_truth(truth,qi,ri,k)
    order=np.argsort(ri,kind='stable');sorted_ids=ri[order];where=np.searchsorted(sorted_ids,truth_ids)
    if np.any(where>=len(ri)) or np.any(sorted_ids[np.minimum(where,len(ri)-1)]!=truth_ids):raise ValueError('Missing truth ID.')
    tpos=order[where];query_rows=np.repeat(np.arange(len(qm)),np.diff(offsets))
    if np.any(ri[tpos]==qi[query_rows]):raise ValueError('Truth contains self.')
    q=np.asarray(qm,np.float64);r=np.asarray(rm,np.float64)
    targets=np.zeros(len(tpos),np.float64)
    for axis in range(q.shape[1]):
        dx=r[tpos,axis]-q[query_rows,axis];targets+=dx*dx
    tree=cKDTree(r,leafsize=64,compact_nodes=True,balanced_tree=True)
    nodes=_flatten(tree,r);permutation=np.asarray(tree.indices,np.int64)
    inverse=np.empty(len(ri),np.int64);inverse[permutation]=np.arange(len(ri))
    self_locations=np.full(len(qi),-1,np.int64);qwhere=np.searchsorted(sorted_ids,qi)
    present=(qwhere<len(ri))&(sorted_ids[np.minimum(qwhere,len(ri)-1)]==qi)
    self_locations[present]=inverse[order[qwhere[present]]]
    set_num_threads(1)
    strict,ties,visits=_count(q,r,ri,qi,offsets,targets,permutation,self_locations,*nodes)
    if np.any(ties<1):raise AssertionError('Exact truth point absent from boundary count.')
    diag_k=min(15,len(ri));top_pos=np.full((len(qi),diag_k),-1,np.int64);top_dist=np.full((len(qi),diag_k),np.inf,np.float64)
    radii=np.atleast_2d(tree.query(q,k=min(len(r),diag_k+1),workers=1)[0])[:,-1]
    for _ in range(16+8*q.shape[1]):radii=np.nextafter(radii,np.inf)
    top_candidates=0
    for row in range(len(q)):
        positions=np.asarray(tree.query_ball_point(q[row],radii[row],eps=0,workers=1),np.int64)
        positions=positions[ri[positions]!=qi[row]];distance=_map_distance(qm[row],rm[positions]);top_candidates+=len(positions)
        selected=np.lexsort((ri[positions],distance))[:diag_k];count=len(selected)
        top_pos[row,:count]=positions[selected];top_dist[row,:count]=distance[selected]
    return dict(rank_strictly_closer=strict,rank_tie_count=ties,map_top15_reference_positions=top_pos,map_top15_distance_squared=top_dist,
        query_ids_sha256=array_sha256(qi),reference_ids_set_sha256=array_sha256(np.sort(ri)),
        backend='CPU-outward-rounded-box-counts+exact-FP64-boundary-leaves',
        dispatch=dict(tree_nodes=len(nodes[0]),leafsize=64,visited_nodes=int(visits.sum()),top15_candidates=top_candidates,threads=1),
        distance_arithmetic='FP64 coordinate subtraction; sequential FP64 squared-component sum in dimension order',
        candidate_radius_policy='Conservative nextafter interval bounds on every box component and sum; intersecting boxes descend to exact leaf distances; expanded cKDTree radius for top15.',
        tie_policy='exact-float64-distance-equality; rank strict/tie interval; top15 sorted by exact distance then stable ID')
