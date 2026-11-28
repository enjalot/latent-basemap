"""Exact prefix-neighbor restriction when a retained longer list certifies top15."""
from .common import *
import numpy as np
import copy
import sys
import time


def run(count='4000000'):
    start=time.monotonic();n=int(count)
    assert n==4000000
    oldreg=read(WINDOW/'registrations/round61-v1.json')
    for b in [oldreg['partition'],oldreg['graph']]:assert bind(b['path'])==b
    old=read(oldreg['partition']['path']);og=read(oldreg['graph']['path']);oldn=old['reference_count']
    assert oldn==8000000 and og['partition']==oldreg['partition']
    name=f'reference-prefix{n}-fixed512-v1'
    out=ROOT/'partitions'/name;out.mkdir(parents=True)
    p=copy.deepcopy(old);take=np.r_[np.arange(n),np.arange(oldn,old['point_count'])]
    for field,filename in [('initial','initial.f64.npy'),('owner','owner.i32.npy'),('ids','stable_ids.i64.npy')]:
        assert bind(old[field]['path'])==old[field]
        np.save(out/filename,np.load(old[field]['path'],mmap_mode='r')[take]);p[field]=bind(out/filename)
    p.update(name=name,reference_count=n,query_offset=n,point_count=len(take),panel=f'projection-{n}',
        mode='Reference-only prefix fitting; query rows retained as insertion requests only.',
        reference_selection=dict(role='proj_8m',rule='ordered prefix',count=n),
        inherited_partition=oldreg['partition'],created_utc=now(),source=bind(Path(__file__)))
    pf=out/'partition.json';write(pf,p)
    dest=ROOT/'data/local-graphs'/name;dest.mkdir(parents=True)
    records=[];min_ref=min_query=1000;total=0
    for binding in og['files']:
        assert bind(binding['path'])==binding
        g=np.load(binding['path']);rows=g['rows'];indices=g['indices']
        retained=(rows<n)|(rows>=oldn);selected=np.flatnonzero(retained);newrows=rows[selected].copy()
        newrows[newrows>=oldn]-=oldn-n
        mapping=np.full(len(rows),-1,np.int32);mapping[selected]=np.arange(len(selected))
        near=indices[selected];allowed=rows[near]<n
        counts=allowed.sum(axis=1);is_ref=rows[selected]<n
        assert (counts[is_ref]>=16).all() and (counts[~is_ref]>=15).all(),(binding['path'],counts.min())
        min_ref=min(min_ref,int(counts[is_ref].min()))
        if (~is_ref).any():min_query=min(min_query,int(counts[~is_ref].min()))
        positions=np.argsort(~allowed,axis=1,kind='stable')[:,:16]
        filtered=mapping[np.take_along_axis(near,positions,axis=1)]
        if (~is_ref).any():
            filtered[~is_ref,1:]=filtered[~is_ref,:15].copy()
            filtered[~is_ref,0]=np.flatnonzero(~is_ref)
        np.testing.assert_array_equal(filtered[:,0],np.arange(len(selected)))
        assert (filtered>=0).all() and (newrows[filtered[:,1:]]<n).all()
        path=dest/Path(binding['path']).name
        np.savez(path,rows=newrows,indices=filtered)
        records.append(bind(path));total+=len(newrows)
    assert total==n+4096
    write(dest/'complete.json',dict(status='complete',partition=bind(pf),files=records,rows=total,
        inherited_graph=oldreg['graph'],min_available_reference_neighbors=min_ref,min_available_query_neighbors=min_query,
        metric='Stable restriction of the qualified exhaustive within-owner source90 lists. All retained reference rows have self+15references; all queries have15references. No ANN replacement.',
        reference_rows_have_zero_query_endpoints=True,query_graph_rows_not_used_for_fit=True,
        protected_roles_opened=False,source=bind(Path(__file__)),elapsed_seconds=time.monotonic()-start,completed_utc=now()))
    print('PREFIX GRAPH COMPLETE',n,min_ref,min_query,time.monotonic()-start,flush=True)


if __name__=='__main__':run(*sys.argv[1:])
