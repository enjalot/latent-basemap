"""Independent query extension against a reference-only fitted map."""
from .common import *
from experiments.openalex_windows_20261024.source_micro_core import source_chart,TRI
from experiments.openalex_windows_20261024.query_fermi_core_v2 import hash_draws
from experiments.openalex_windows_20261024.query_fermi_nd_v3 import optimize
from experiments.openalex_windows_20261024.scale_geometry import Rectangles
import numpy as np
import time
import sys


def context(name):
    fp=ROOT/'fits'/name/'fit.json';fit=read(fp);rp=Path(fit['registration']['path']);reg=read(rp)
    assert not fit['all_evaluated_queries_fitted'] and not fit['query_interactions']
    assert fit['query_rows_in_affinities']==fit['query_rows_in_repulsion']==0
    for b in [fit['coordinates'],fit['query_source15'],fit['partition']]:assert bind(b['path'])==b
    p=read(fit['partition']['path']);world=np.load(fit['coordinates']['path'],mmap_mode='r');anchors=np.load(fit['query_source15']['path'])
    return rp,reg,fp,fit,p,world,anchors


def prepare(name):
    start=time.monotonic();rp,reg,fp,fit,p,world,anchors=context(name);n=fit['reference_count']
    from scipy.spatial import cKDTree
    from experiments.tile_zoom_round2_20261022.sources import Source
    owner=np.load(p['owner']['path']);qowner=owner[n:];owner=owner[:n];center=world[anchors[:,0]]
    geo=Rectangles(p);routing,lower,upper=geo.route(center);np.testing.assert_array_equal(routing[:,1],qowner)
    counts=np.bincount(owner);order=np.argsort(owner,kind='stable');begin=np.r_[0,np.cumsum(counts)[:-1]]
    near=np.empty((4096,128),np.int32);scales=np.empty(4096,np.float64);radii=np.empty(4096,np.float64)
    for cell in np.unique(qowner):
        rows=order[begin[cell]:begin[cell]+counts[cell]];select=np.flatnonzero(qowner==cell);points=np.asarray(world[rows]);tree=cKDTree(points)
        near[select]=rows[tree.query(center[select],k=128,workers=4)[1]]
        np.testing.assert_array_equal(rows[tree.query(center[select[:1]],k=128,workers=1)[1]][0],near[select[0]])
        d15=tree.query(points,k=16,workers=4)[0][:,15];scales[select]=max(float(np.median(d15)),1e-6)
        distinct=np.unique(points,axis=0);distance=cKDTree(distinct).query(center[select],k=2,workers=4)[0][:,1] if len(distinct)>1 else np.zeros(len(select))
        margin=np.minimum(center[select]-lower[select],upper[select]-center[select]).min(axis=1)
        radii[select]=np.minimum(.45*distance,.9*margin)
    append=~(anchors[:,:,None]==near[:,None,:]).any(axis=2)
    candidate=np.c_[near,np.where(append,anchors,anchors[:,:1])];valid=np.c_[np.ones_like(near,bool),append]
    labels=np.c_[(near[:,:,None]==anchors[:,None,:]).any(axis=2),append]
    ids=np.load(p['ids']['path'])[n:];far=order[begin[qowner,None]+(hash_draws(ids)%counts[qowner,None].astype(np.uint64)).astype(np.int64)]
    allowed=~((far[:,:,None]==candidate[:,None,:]) & valid[:,None,:]).any(axis=2);assert (allowed.sum(axis=1)>=32).all()
    far=np.take_along_axis(far,np.argsort(~allowed,axis=1,kind='stable')[:,:32],axis=1)
    weights=np.c_[valid.astype(np.float64),np.repeat(((counts[qowner]-valid.sum(axis=1))/32)[:,None],32,axis=1)]
    candidate=np.c_[candidate,far];labels=np.c_[labels,np.zeros_like(far,bool)]
    assert (owner[candidate]==qowner[:,None]).all();np.testing.assert_array_equal(labels.sum(axis=1),np.full(4096,15))
    np.testing.assert_allclose(weights.sum(axis=1),counts[qowner],atol=1e-11,rtol=0)
    source=Source('openalex-denseon');packed=np.empty((4096,120),np.float32)
    def gram(selection):
        a=source.vectors(fit['reference_role'],anchors[selection].ravel(),normalize=True).reshape(len(selection),15,768).astype(np.float64)
        q=source.vectors('dev_queries',selection,normalize=True).astype(np.float64);z=a-q[:,None,:]
        value=np.einsum('bid,bjd->bij',z,z,optimize=False)
        return value[:,TRI[0],TRI[1]].astype(np.float32)
    for first in range(0,4096,64):packed[first:first+64]=gram(np.arange(first,first+64))
    witness=np.array([0,2048,4095]);np.testing.assert_array_equal(gram(witness),packed[witness]);np.testing.assert_array_equal(gram(witness[::-1]),packed[witness[::-1]])
    for row in witness:np.testing.assert_array_equal(gram(np.array([row]))[0],packed[row])
    source.close();out=ROOT/'data/reference-only-queries'/name;out.mkdir(parents=True)
    arrays=dict(center=center,lower=lower,upper=upper,scale=scales,radius=radii,candidate=candidate,weights=weights,labels=labels,gram=packed)
    for key,value in arrays.items():np.save(out/f'{key}.npy',value)
    write(out/'complete.json',dict(status='complete',fit=bind(fp),arrays={k:bind(out/f'{k}.npy') for k in arrays},query_source15=fit['query_source15'],
        all_queries_excluded_from_reference_fit=True,query_interactions=False,source_gram_independent_requests_bitwise=True,
        semantics='Exactly15 in-owner reference anchors. Fixed128-near+source15+32 remainder stencil; within-owner source support is not global evaluation truth.',
        source=bind(Path(__file__)),registration=bind(rp),elapsed_seconds=time.monotonic()-start,completed_utc=now()))
    print('REFERENCE QUERY PREPARED',time.monotonic()-start,flush=True)


def place(name,method):
    start=time.monotonic();rp,reg,fp,fit,p,world,anchors=context(name);assert method in reg['query_methods']
    pp=ROOT/'data/reference-only-queries'/name/'complete.json';prep=read(pp);assert prep['fit']==bind(fp)
    a={}
    for k,b in prep['arrays'].items():assert bind(b['path'])==b;a[k]=np.load(b['path'],mmap_mode='r')
    q=read(WINDOW/'reports/round20-source-chart-qualification-v1.json');assert q['status']=='passed' and q['core']==bind(REPO/'experiments/openalex_windows_20261024/source_micro_core.py')
    if method=='queryfermi_source10':
        from experiments.openalex_windows_20261024.prepare import setup
        torch=setup();q=read(WINDOW/'reports/round39-query-nd-qualification-v3.json');assert q['status']=='passed' and q['core']==bind(REPO/'experiments/openalex_windows_20261024/query_fermi_nd_v3.py')
    def insert(rows):
        value=np.asarray(a['center'][rows]).copy()
        if method!='mean1':
            direction=source_chart(np.asarray(a['gram'][rows]),np.asarray(world[anchors[rows]]),np.ones((len(rows),15),bool),.1)
            value=np.clip(value+a['radius'][rows,None]*direction,a['lower'][rows],a['upper'][rows])
        if method=='queryfermi_source10':
            value=optimize(torch,value,np.asarray(a['lower'][rows]),np.asarray(a['upper'][rows]),np.asarray(a['scale'][rows]),np.asarray(world[a['candidate'][rows]]),np.asarray(a['weights'][rows]),np.asarray(a['labels'][rows]),1.,64)
        return value
    value=insert(np.arange(4096));witness=np.array([0,2048,4095]);np.testing.assert_array_equal(insert(witness),value[witness]);np.testing.assert_array_equal(insert(witness[::-1]),value[witness[::-1]])
    for row in witness:np.testing.assert_array_equal(insert(np.array([row]))[0],value[row])
    audit=Rectangles(p).audit(a['center'],value);assert audit['finite'] and audit['ownership_violations']==audit['outside_original_bounds']==0
    out=ROOT/'placements'/name/method;out.mkdir(parents=True);path=out/'dev_queries.00000000-4096.npy';np.save(path,value)
    write(path.with_suffix('.json'),dict(status='complete',fit=bind(fp),coordinates=bind(path),method=method,query_interactions=False,all_evaluated_queries_fitted=False,
        bitwise_independent_requests=True,independent_request_witnesses=witness.tolist(),containment=audit,preparation=bind(pp),source=bind(Path(__file__)),registration=bind(rp),elapsed_seconds=time.monotonic()-start,completed_utc=now()))
    print('REFERENCE QUERY PLACED',method,time.monotonic()-start,flush=True)

if __name__=='__main__':
    if sys.argv[1]=='prepare':prepare(sys.argv[2])
    else:place(sys.argv[2],sys.argv[1])
