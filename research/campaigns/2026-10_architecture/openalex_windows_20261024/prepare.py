"""Latest-parent projection and an exhaustive source graph for the cheap panel."""
from .common import *
import numpy as np
import sys
import time


def setup():
    from basemap.run_controller import require_active_lease
    require_active_lease()
    os.environ['NVIDIA_TF32_OVERRIDE'] = '0'
    os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
    import torch
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    return torch


def projections():
    torch = setup(); started=time.monotonic()
    from experiments.tile_zoom_round2_20261022.project import load_parent_network
    audit = read(ROOT/'reports/recipe-and-target-audit-v1.json')
    x = np.load(ROOT/'data/legacy255k/vectors.f32.npy', mmap_mode='r')
    for key, parent in audit['parents'].items():
        p=ROOT/'data/legacy255k'/f'{key}.npy'; assert not p.exists()
        model=load_parent_network('openalex-denseon',parent['model']['path'])
        ys=[]
        with torch.inference_mode():
            for start in range(0,len(x),4096):
                ys.append(model.model(torch.from_numpy(np.array(x[start:start+4096])).cuda()).float().cpu().numpy())
        y=np.concatenate(ys); assert np.isfinite(y).all()
        np.save(p,y)
        # A reload on the same fixed-size batch witnesses saved-parent inference.
        reloaded=load_parent_network('openalex-denseon',parent['model']['path'])
        with torch.inference_mode():
            again=reloaded.model(torch.from_numpy(np.array(x[:4096])).cuda()).float().cpu().numpy()
        np.testing.assert_array_equal(y[:4096],again)
        write(p.with_suffix('.json'),dict(status='complete', coordinates=bind(p), parent=parent,
            rows=len(x), inference_dtype='FP32, TF32 disabled', source=bind(Path(__file__)),
            reload_bitwise=True, completed_utc=now()))
        del model,reloaded; torch.cuda.empty_cache()
        print('projected latest parent',key,flush=True)
    write(ROOT/'reports/latest-parent-projections-v1.json',dict(status='complete',elapsed_seconds=time.monotonic()-started))


def source_graph():
    torch=setup(); started=time.monotonic(); folder=ROOT/'data/legacy255k'
    x=np.load(folder/'vectors.f32.npy',mmap_mode='r'); n=len(x); k=50
    ids=np.load(folder/'stable_ids.u32.npy'); order=np.argsort(ids,kind='stable')
    tx=torch.from_numpy(np.array(x[order])).cuda()
    ix=np.lib.format.open_memmap(folder/'knn50.i32.npy',mode='w+',dtype='<i4',shape=(n,k))
    val=np.lib.format.open_memmap(folder/'knn50.f32.npy',mode='w+',dtype='<f4',shape=(n,k))
    inv=np.empty(n,np.int64); inv[order]=np.arange(n); tie_rows=0; witnesses=[]
    for first in range(0,n,256):
        last=min(first+256,n)
        with torch.inference_mode():
            sim=torch.from_numpy(np.array(x[first:last])).cuda()@tx.T
            sim[torch.arange(last-first,device='cuda'),torch.from_numpy(inv[first:last]).cuda()]=-torch.inf
            _,sel=sim.topk(k+1,dim=1,sorted=False); sel=sel.sort(dim=1,stable=True).values
            vals=sim.gather(1,sel); rank=vals.sort(dim=1,descending=True,stable=True).indices
            sel=sel.gather(1,rank); vals=vals.gather(1,rank)
            ties=vals[:,k-1]==vals[:,k]
            for row in torch.nonzero(ties).flatten().tolist():
                full=sim[row].sort(descending=True,stable=True)
                sel[row]=full.indices[:k+1];vals[row]=full.values[:k+1]
            tie_rows+=int(ties.sum())
            ix[first:last]=order[sel[:,:k].cpu().numpy()]
            val[first:last]=vals[:,:k].cpu().numpy()
            if first in (0,128000,254976):
                full=sim[0].sort(descending=True,stable=True)
                np.testing.assert_array_equal(ix[first],order[full.indices[:k].cpu().numpy()])
                witnesses.append(int(first))
        if first%32768==0: print('exact source graph',first,n,flush=True)
    ix.flush();val.flush(); assert not np.any(ix==np.arange(n)[:,None])
    fp64=[]
    for row in [0,127500,254999]:
        sim=np.asarray(x,dtype=np.float64)@np.asarray(x[row],dtype=np.float64);sim[row]=-np.inf
        chosen=ix[row];err=float(np.abs(sim[chosen]-val[row]).max())
        assert err<2e-6
        better=int(np.sum(sim>float(val[row,-1])+2e-6));assert better<k
        fp64.append(dict(row=row,max_abs_error=err,strictly_better_beyond_tolerance=better))
    write(folder/'graph.json',dict(status='complete',algorithm='Exhaustive FP32 cosine, normalized source vectors, TF32 disabled, stable source-ID tie order',
        nodes=n,k=k,indices=bind(folder/'knn50.i32.npy'),similarities=bind(folder/'knn50.f32.npy'),
        vectors=bind(folder/'vectors.f32.npy'),tie_fallback_rows=tie_rows,
        full_sort_witnesses=witnesses,fp64_witnesses=fp64,elapsed_seconds=time.monotonic()-started,
        source=bind(Path(__file__)),completed_utc=now(),scope='training geometry; evaluation truth remains the original fixed reference-only source truth'))


if __name__=='__main__': {'projections':projections,'graph':source_graph}[sys.argv[1]]()
