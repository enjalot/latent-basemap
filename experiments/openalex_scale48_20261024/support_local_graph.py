"""Exact local source neighborhoods on actual2M/4M training-only support."""
from .common import *
from experiments.openalex_windows_20261024.prepare import setup
import numpy as np
import sys
import time


def run(partition):
    torch=setup();start=time.monotonic();pf=ROOT/'partitions'/partition/'partition.json';p=read(pf)
    owner=np.load(p['owner']['path']);m=p['training_rows'];assert len(owner)==m
    manifest=read(ROOT/'data/support-atlas/manifest.json');gather=read(manifest['graphs'][str(m)]['gather_receipt']['path'])
    from experiments.benchmark_20261019.parametric_fit import NormalizedRole
    from .public_source import Source
    source=Source('openalex-denseon');ids=source.arrays(f'train_{m//1000000}m')[1]
    x=NormalizedRole({},dict(vectors=gather['output']['path'],rows=m))
    out=ROOT/'data/local-graphs'/partition;assert not out.exists();out.mkdir(parents=True)
    files=[];witnesses=[];ties_count=0
    for cell in range(int(owner.max())+1):
        rows=np.flatnonzero(owner==cell);rows=rows[np.argsort(ids[rows],kind='stable')]
        local=np.asarray(x[rows]);n=len(rows);k=min(90,n-1);tx=torch.from_numpy(local).cuda()
        indices=np.empty((n,k+1),np.int32);distances=np.zeros((n,k+1),np.float32)
        indices[:,0]=np.arange(n)
        for first in range(0,n,512):
            end=min(first+512,n)
            with torch.inference_mode():
                sim=tx[first:end]@tx.T;sim[torch.arange(end-first,device='cuda'),torch.arange(first,end,device='cuda')]=-torch.inf
                nk=min(k+1,n);_,ix=sim.topk(nk,dim=1,sorted=False);ix=ix.sort(dim=1,stable=True).values
                vals=sim.gather(1,ix);order=vals.sort(dim=1,descending=True,stable=True).indices
                ix=ix.gather(1,order);vals=vals.gather(1,order)
                tied=(vals[:,k-1]==vals[:,k]) if nk>k else torch.zeros(end-first,device='cuda',dtype=torch.bool)
                for r in torch.nonzero(tied).flatten().tolist():
                    full=sim[r].sort(descending=True,stable=True);ix[r]=full.indices[:nk];vals[r]=full.values[:nk]
                ties_count+=int(tied.sum())
                indices[first:end,1:]=ix[:,:k].cpu().numpy();distances[first:end,1:]=np.maximum(0,1-vals[:,:k].cpu().numpy())
                if first==0 and cell in (0,int(owner.max())):
                    full=sim[0].sort(descending=True,stable=True)
                    np.testing.assert_array_equal(indices[0,1:],full.indices[:k].cpu().numpy())
                    fp64=local.astype(np.float64)@local[0].astype(np.float64);fp64[0]=-np.inf
                    error=float(np.abs((1-fp64[indices[0,1:]])-distances[0,1:]).max())
                    assert error<2e-6;witnesses.append(dict(cell=cell,row=0,fp64_max_abs_error=error))
        f=out/f'leaf{cell:04d}.npz';np.savez(f,rows=rows.astype(np.int32),indices=indices,distances=distances)
        files.append(bind(f));del tx
        if cell%16==0:print('local graphs',partition,cell,int(owner.max())+1,flush=True)
    source.close()
    write(out/'complete.json',dict(status='complete',partition=bind(pf),files=files,
        metric='exhaustive FP32 normalized cosine; TF32 off; self in column0 then90 neighbors; stable source-ID ties',
        source_vectors=gather['output'],tie_rows=ties_count,witnesses=witnesses,
        source=bind(Path(__file__)),elapsed_seconds=time.monotonic()-start,completed_utc=now()))


if __name__=='__main__':run(*sys.argv[1:])
