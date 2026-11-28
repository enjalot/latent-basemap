"""Nested projection prefixes with fresh exact local reference-only source graphs."""
from .common import *
from .public_source import Source
from .anchors4m import ExactAnchors
from experiments.openalex_windows_20261024.prepare import setup
from types import SimpleNamespace
import numpy as np
import copy
import sys
import time


def run(count):
    start=time.monotonic();n=int(count);assert n in [1000000,2000000]
    oldreg=read(WINDOW/'registrations/round61-v1.json');old=read(oldreg['partition']['path'])
    assert bind(oldreg['partition']['path'])==oldreg['partition'];oldn=old['reference_count'];assert oldn==8000000
    name=f'reference-prefix{n}-fixed512-v2';out=ROOT/'partitions'/name;out.mkdir(parents=True)
    p=copy.deepcopy(old);take=np.r_[np.arange(n),np.arange(oldn,old['point_count'])]
    for field,filename in [('initial','initial.f64.npy'),('owner','owner.i32.npy'),('ids','stable_ids.i64.npy')]:
        assert bind(old[field]['path'])==old[field];np.save(out/filename,np.load(old[field]['path'],mmap_mode='r')[take]);p[field]=bind(out/filename)
    p.update(name=name,reference_count=n,query_offset=n,point_count=len(take),panel=f'projection-{n}',
        mode='Nested projection reference prefix; all queries excluded from reference fitting.',
        reference_selection=dict(role='proj_8m',rule='ordered prefix',count=n),
        inherited_partition=oldreg['partition'],created_utc=now(),source=bind(Path(__file__)))
    pf=out/'partition.json';write(pf,p);owner=np.load(p['owner']['path']);ids=np.load(p['ids']['path'])
    source=Source('openalex-denseon')
    np.testing.assert_array_equal(ids[:n],source.arrays('proj_8m')[1][:n]);np.testing.assert_array_equal(ids[n:],source.arrays('dev_queries')[1])
    x=source.vectors('proj_8m',np.arange(n),normalize=True);q=source.vectors('dev_queries',normalize=True)
    torch=setup();chooser=SimpleNamespace(torch=torch,tie_fallback_rows=0)
    dest=ROOT/'data/local-graphs'/name;dest.mkdir(parents=True);files=[];witnesses=[]
    for cell in range(p['realized_leaves']):
        rows=np.flatnonzero(owner==cell);rows=rows[np.argsort(ids[rows],kind='stable')]
        ref_local=np.flatnonzero(rows<n);ref_rows=rows[ref_local];assert len(ref_rows)>=16
        tx=torch.from_numpy(x[ref_rows]).cuda();indices=np.empty((len(rows),16),np.int32);indices[:,0]=np.arange(len(rows))
        for a in range(0,len(rows),256):
            b=min(a+256,len(rows));rr=rows[a:b];block=np.empty((len(rr),x.shape[1]),np.float32);isref=rr<n
            block[isref]=x[rr[isref]];block[~isref]=q[rr[~isref]-n]
            padded=block[np.minimum(np.arange(256),len(block)-1)]
            with torch.inference_mode():
                sim=torch.from_numpy(padded).cuda()@tx.T
                local_rows=np.arange(a,b);ref_queries=isref
                if ref_queries.any():
                    cols=np.searchsorted(ref_local,local_rows[ref_queries]);sim[np.flatnonzero(ref_queries),cols]=-torch.inf
                got,values=ExactAnchors.choose(chooser,sim);got=got[:len(block)].cpu().numpy();values=values[:len(block)].cpu().numpy()
            indices[a:b,1:]=ref_local[got]
            if a==0 and cell in [0,p['realized_leaves']-1]:
                full=sim[0].sort(descending=True,stable=True)
                np.testing.assert_array_equal(got[0],full.indices[:15].cpu().numpy())
                scalar=x[ref_rows].astype(np.float64)@block[0].astype(np.float64)
                if rows[0]<n:scalar[np.flatnonzero(ref_rows==rows[0])[0]]=-np.inf
                err=float(np.max(abs(scalar[got[0]]-values[0])));assert err<2e-6
                assert int(np.count_nonzero(scalar>values[0,-1]+2e-6))<15
                witnesses.append(dict(cell=cell,stable_sort_exact=True,fp64_error=err))
        assert (rows[indices[:,1:]]<n).all()
        assert not (indices[:,1:]==np.arange(len(rows))[:,None]).any()
        path=dest/f'leaf{cell:04d}.npz';np.savez(path,rows=rows.astype(np.int32),indices=indices);files.append(bind(path));del tx
        if cell%64==0:print('NESTED PREFIX GRAPH',n,cell,p['realized_leaves'],time.monotonic()-start,flush=True)
    source.close()
    write(dest/'complete.json',dict(status='complete',partition=bind(pf),files=files,reference_count=n,query_count=4096,
        query_graph_rows_not_used_for_fit=True,reference_rows_have_zero_query_endpoints=True,
        metric='Exhaustive FP32 normalized cosine against references in the same frozen owner, self excluded; stable source-ID ties.',
        why_recompute='The inherited8M source90 lists are not sufficient to certify every15-neighbor1M/2M restriction.',
        witnesses=witnesses,source=bind(Path(__file__)),selection_core=bind(Path(__file__).with_name('anchors4m.py')),
        tie_fallback_rows=chooser.tie_fallback_rows,elapsed_seconds=time.monotonic()-start,completed_utc=now()))


if __name__=='__main__':run(sys.argv[1])
