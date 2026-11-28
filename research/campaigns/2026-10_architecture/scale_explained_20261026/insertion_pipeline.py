"""Explicit independent-query insertion using the unchanged qualified cores."""
import numpy as np
import time
from scipy.spatial import cKDTree
from experiments.openalex_windows_20261024.source_micro_core import source_chart
from experiments.openalex_windows_20261024.query_fermi_core_v2 import hash_draws
from experiments.openalex_windows_20261024.query_fermi_nd_v3 import optimize as fermi_optimize
from experiments.openalex_windows_20261024 import query_geometry_core as geometry
from experiments.openalex_windows_20261024.scale_geometry import Rectangles
from experiments.openalex_scale48_20261024 import query_lines_core as lines
from experiments.openalex_scale48_20261024 import query_multistart_core as multi
from experiments.openalex_scale48_20261024 import query_racing_core as racing


def prepare_arrays(world,reference_owner,query_owner,query_ids,anchors,partition,source_gram):
    owner=np.asarray(reference_owner);qo=np.asarray(query_owner);ids=np.asarray(query_ids)
    anchors=np.asarray(anchors);nq=len(qo);center=np.asarray(world[anchors[:,0]])
    assert anchors.shape==(nq,15) and source_gram.shape==(nq,120)
    assert (owner[anchors]==qo[:,None]).all()
    route,lower,upper=Rectangles(partition).route(center)
    np.testing.assert_array_equal(route[:,1],qo)
    counts=np.bincount(owner);order=np.argsort(owner,kind='stable');begin=np.r_[0,np.cumsum(counts)[:-1]]
    near=np.empty((nq,128),np.int32);scale=np.empty(nq);radius=np.empty(nq)
    for cell in np.unique(qo):
        rows=order[begin[cell]:begin[cell]+counts[cell]];select=np.flatnonzero(qo==cell)
        points=np.asarray(world[rows]);tree=cKDTree(points)
        near[select]=rows[tree.query(center[select],k=128,workers=4)[1]]
        d15=tree.query(points,k=16,workers=4)[0][:,15]
        scale[select]=max(float(np.median(d15)),1e-6)
        distinct=np.unique(points,axis=0)
        distance=cKDTree(distinct).query(center[select],k=2,workers=4)[0][:,1] if len(distinct)>1 else np.zeros(len(select))
        margin=np.minimum(center[select]-lower[select],upper[select]-center[select]).min(axis=1)
        radius[select]=np.minimum(.45*distance,.9*margin)
    append=~(anchors[:,:,None]==near[:,None,:]).any(axis=2)
    candidate=np.c_[near,np.where(append,anchors,anchors[:,:1])]
    valid=np.c_[np.ones_like(near,bool),append]
    labels=np.c_[(near[:,:,None]==anchors[:,None,:]).any(axis=2),append]
    far=order[begin[qo,None]+(hash_draws(ids)%counts[qo,None].astype(np.uint64)).astype(np.int64)]
    allowed=~((far[:,:,None]==candidate[:,None,:])&valid[:,None,:]).any(axis=2)
    assert (allowed.sum(1)>=32).all()
    far=np.take_along_axis(far,np.argsort(~allowed,axis=1,kind='stable')[:,:32],axis=1)
    weights=np.c_[valid.astype(np.float64),np.repeat(((counts[qo]-valid.sum(1))/32)[:,None],32,axis=1)]
    candidate=np.c_[candidate,far];labels=np.c_[labels,np.zeros_like(far,bool)]
    assert (owner[candidate]==qo[:,None]).all()
    np.testing.assert_array_equal(labels.sum(1),np.full(nq,15))
    np.testing.assert_allclose(weights.sum(1),counts[qo],atol=1e-11,rtol=0)
    return dict(center=center,lower=lower,upper=upper,scale=scale,radius=radius,candidate=candidate,
        weights=weights,labels=labels,gram=np.asarray(source_gram,np.float32))


def micro(arrays,world,anchors,rows):
    a=arrays;rows=np.asarray(rows)
    direction=source_chart(np.asarray(a['gram'][rows]),np.asarray(world[anchors[rows]]),np.ones((len(rows),15),bool),.1)
    return np.clip(np.asarray(a['center'][rows])+a['radius'][rows,None]*direction,a['lower'][rows],a['upper'][rows])


def fermi(torch,arrays,world,initial,rows):
    a=arrays;rows=np.asarray(rows)
    return fermi_optimize(torch,initial[rows],np.asarray(a['lower'][rows]),np.asarray(a['upper'][rows]),
        np.asarray(a['scale'][rows]),np.asarray(world[a['candidate'][rows]]),np.asarray(a['weights'][rows]),
        np.asarray(a['labels'][rows]),1.,64)


def search_one(points,positive,initial,optimized,scale,lower,upper,full_witness=False):
    times={};wall={}
    def start():return time.process_time(),time.monotonic()
    def end(name,t):times[name]=time.process_time()-t[0];wall[name]=time.monotonic()-t[1]
    t=start();tree=cKDTree(points)
    proposals=geometry.proposals(positive,initial,optimized,lower,upper,scale)
    values=geometry.scores(tree,points,proposals,positive)
    if full_witness:np.testing.assert_array_equal(values,geometry.full_scores(points,proposals,positive))
    pick=int(np.argmax(values));selected=proposals[pick]
    np.testing.assert_array_equal(geometry.full_scores(points,proposals[[0,pick]],positive),values[[0,pick]])
    end('geometry',t)
    t=start();line_coordinates,_,_=lines.improve(points,positive,selected,initial,scale,lower,upper)
    baseline=line_coordinates[1];end('lines',t)
    t=start();four=multi.optimize(points,positive,baseline,scale,lower,upper)[0][1];end('four_start',t)
    t=start();halving=racing.optimize(points,positive,baseline,scale,lower,upper,'halving8to4')['coordinates'];end('halving',t)
    return dict(coordinates=dict(geometry=selected,lines1=line_coordinates[0],lines2=baseline,
        four_start=four,halving=halving),cpu_seconds=times,wall_seconds=wall)
