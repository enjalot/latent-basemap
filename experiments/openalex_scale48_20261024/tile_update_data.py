"""Local arrival episodes with public reference/query identities and fixed owners."""
from .common import *
from .public_source import Source
from experiments.benchmark_20261019.truth import build_truth,save_truth,source_distances
from experiments.openalex_windows_20261024.source_micro_core import TRI,source_chart
from scipy.spatial import cKDTree
import numpy as np
import sys
import time


def neighbors(q,r,qi,ri):
    order=np.argsort(ri,kind='stable');sorted_ref=r[order];result=[]
    # Fixed128-row GEMM shape supports an explicit single/permuted-row replay.
    for begin in range(0,len(q),128):
        value=q[begin:begin+128];padded=value[np.minimum(np.arange(128),len(value)-1)]
        similarity=padded@sorted_ref.T
        similarity[:len(value)][qi[begin:begin+len(value),None]==ri[order][None,:]]=-np.inf
        result.append(order[np.argsort(-similarity[:len(value)],axis=1,kind='stable')[:,:15]])
    return np.vstack(result).astype(np.int32)


def grams(query,reference,near):
    out=np.empty((len(query),120),np.float32)
    for start in range(0,len(query),64):
        z=reference[near[start:start+64]].astype(np.float64)-query[start:start+64,None,:].astype(np.float64)
        value=np.einsum('bid,bjd->bij',z,z,optimize=False);out[start:start+64]=value[:,TRI[0],TRI[1]]
    return out


def micro(world,near,gram,lower,upper):
    center=world[near[:,0]];distinct=np.unique(world,axis=0)
    nearest=cKDTree(distinct).query(center,k=2,workers=1)[0][:,1] if len(distinct)>1 else np.zeros(len(center))
    margin=np.minimum(center-lower,upper-center).min(axis=1);radius=np.minimum(.45*nearest,.9*margin)
    direction=source_chart(gram,world[near],np.ones(near.shape,bool),.1)
    return np.clip(center+radius[:,None]*direction,lower,upper)


def prepare():
    start=time.monotonic();rp=ROOT/'registrations/round05-tile-updates-v1.json';reg=read(rp)
    parent_path=Path(reg['parent_fit']);fit=read(parent_path);assert fit['status']=='complete'
    assert fit['reference_count']==1000000 and not fit['query_interactions']
    p=read(fit['partition']['path']);p2=read(reg['two_million_partition'])
    held=read(reg['heldout_partition']);assert p['original_teacher']==p2['original_teacher']==held['original_teacher']
    for v in [fit['partition'],fit['coordinates'],p['owner'],p['ids'],p2['owner'],p2['ids'],held['owner']]:assert bind(v['path'])==v
    owners=np.load(p['owner']['path'])[:1000000];owners2=np.load(p2['owner']['path'])[:2000000]
    np.testing.assert_array_equal(owners,owners2[:1000000]);count=np.bincount(owners)
    lower=np.load(p['lower']['path']);upper=np.load(p['upper']['path']);centers=(lower+upper)/2
    eligible=np.flatnonzero((count>=256)&(count<=10000));ordered=eligible[np.lexsort((eligible,count[eligible]))]
    representatives=[int(ordered[int(np.floor(q*(len(ordered)-1)))]) for q in [.25,.5,.9]]
    center=representatives[1];dist=((centers-centers[center])**2).sum(axis=1)
    neighbors4=eligible[np.lexsort((eligible,dist[eligible]))[:4]].tolist();cells=sorted(set(representatives+neighbors4))
    world=np.load(fit['coordinates']['path'],mmap_mode='r');coarse=np.load(p2['initial']['path'],mmap_mode='r')
    source=Source('openalex-denseon');heldowner=np.load(held['owner']['path'])[:1000000]
    refids=np.asarray(source.arrays('proj_8m')[1],np.int64);heldids=np.asarray(source.arrays('ref_heldout')[1],np.int64)
    records=[];out=ROOT/'data/tile-updates';out.mkdir(parents=True,exist_ok=True)
    for cell in cells:
        t=time.monotonic();old=np.flatnonzero(owners==cell)
        incoming=np.flatnonzero(owners2[1000000:]==cell)[:int(np.ceil(.1*len(old)))]+1000000
        assert len(incoming)==int(np.ceil(.1*len(old)));rows=np.r_[old,incoming];ri=refids[rows]
        qr=np.flatnonzero(heldowner==cell)
        # Deterministic hash selection; owner membership and identities only.
        keys=heldids[qr].astype(np.uint64)*np.uint64(11400714819323198485)
        qr=qr[np.lexsort((heldids[qr],keys))[:128]];qi=heldids[qr];assert len(qi)==128
        x=source.vectors('proj_8m',rows,normalize=True);queries=source.vectors('ref_heldout',qr,normalize=True)
        nn=neighbors(x,x,ri,ri);incoming_nn=neighbors(x[len(old):],x[:len(old)],ri[len(old):],ri[:len(old)])
        qn=neighbors(queries,x,qi,ri)
        for idx in [0,len(x)//2,len(x)-1]:np.testing.assert_array_equal(neighbors(x[idx:idx+1],x,ri[idx:idx+1],ri)[0],nn[idx])
        np.testing.assert_array_equal(neighbors(queries[::-1],x,qi[::-1],ri),qn[::-1])
        for idx in [0,64,127]:np.testing.assert_array_equal(neighbors(queries[idx:idx+1],x,qi[idx:idx+1],ri)[0],qn[idx])
        gi=grams(x[len(old):],x[:len(old)],incoming_nn);gq=grams(queries,x,qn)
        initial=np.vstack([world[old],micro(np.asarray(world[old]),incoming_nn,gi,lower[cell],upper[cell])])
        np.testing.assert_array_equal(initial[:len(old)],world[old]);assert np.all((initial>=lower[cell])&(initial<upper[cell]))
        active=np.unique(np.r_[np.arange(len(old),len(rows)),incoming_nn[:,0]]).astype(np.int32)
        rng=np.random.default_rng(reg['seed']+cell)
        eval_old=np.sort(rng.choice(len(old),min(256,len(old)),replace=False))
        eval_new=np.sort(rng.choice(len(incoming),min(256,len(incoming)),replace=False))+len(old)
        evaluated=np.r_[eval_old,eval_new]
        folder=out/f'cell{cell:04d}';folder.mkdir();arrays={}
        for key,value in dict(rows=rows,ids=ri,old_rows=old,incoming_rows=incoming,query_rows=qr,query_ids=qi,
            source=x,query_source=queries,neighbors=nn,incoming_old_neighbors=incoming_nn,query_neighbors=qn,
            query_gram=gq,initial=initial,coarse=coarse[rows],active=active,evaluated_reference_positions=evaluated,
            lower=lower[cell],upper=upper[cell]).items():
            path=folder/(key+'.npy');np.save(path,value);arrays[key]=bind(path)
        truth_bindings={}
        for name,qv,ids in [('references',x[evaluated],ri[evaluated]),('queries',queries,qi)]:
            truth=build_truth(qv,x,ids,ri,metric='cosine');save_truth(truth,folder/('truth-'+name))
            truth_bindings[name]=bind(folder/('truth-'+name)/'truth.json')
        # Exact component-distance source radii on reference anchors, separate
        # from the cosine retrieval truth. No query affects reference fitting.
        radii=[]
        for ix in evaluated:
            d=np.sqrt(np.sum((x-x[ix])**2,axis=1,dtype=np.float32).astype(np.float64));d[ix]=np.inf
            radii.append(float(np.partition(d,14)[:15].mean()))
        path=folder/'source_radius.f64.npy';np.save(path,radii);arrays['source_radius']=bind(path)
        transform=next(t for t in fit['transforms'] if t['owner']==cell)
        receipt=folder/'complete.json'
        write(receipt,dict(status='complete',cell=cell,old_count=len(old),incoming_count=len(incoming),reference_count=len(rows),
            independent_queries=128,active_count=len(active),reference_eval_old=len(eval_old),reference_eval_new=len(eval_new),
            arrays=arrays,truth=truth_bindings,parent_fit=bind(parent_path),old_transform=transform,
            reference_universe='Only this owner:all1M-prefix references in owner plus first10% additional owner members from next1M. FFR denominator is this declared local episode population;not global-map FFR.',
            query_universe='128 public heldout reference-role rows assigned to same original owner,chosen by fixed stable-ID hash;disjoint from projection references.',
            query_absent_from_reference_graph=True,source_neighbor_fixed_batch_replay=True,old_coordinates_initially_bitwise=True,
            source_vectors_bytes=int(x.nbytes+queries.nbytes),point_payload_bytes=int(len(rows)*(8+2*8)),
            registration=bind(rp),source=bind(Path(__file__)),elapsed_seconds=time.monotonic()-t,completed_utc=now()))
        records.append(bind(receipt));print('TILE EPISODE',cell,len(old),len(incoming),len(active),time.monotonic()-t,flush=True)
    source.close()
    write(out/'complete.json',dict(status='complete',episodes=records,representative_cells=dict(q25=representatives[0],q50=representatives[1],q90=representatives[2]),
        neighboring_batch=neighbors4,selection='Source population quantiles andcentroid distance only;no quality outcomes used.',
        parent_fit=bind(parent_path),registration=bind(rp),source=bind(Path(__file__)),elapsed_seconds=time.monotonic()-start,completed_utc=now()))


if __name__=='__main__':prepare()
