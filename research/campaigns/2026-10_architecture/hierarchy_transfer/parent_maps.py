"""Fit identical small global controls before any heldout quality is computed."""
from concurrent.futures import ProcessPoolExecutor, as_completed
import multiprocessing as mp
import os
from pathlib import Path
import time
import numba
import numpy as np
from scipy.sparse import save_npz
from threadpoolctl import threadpool_limits
from common import H, C, guard, now, read, write, sha
from layout import graph_from_neighbors, fit, partition


def one(name,dimension,out):
    numba.set_num_threads(4)
    with threadpool_limits(limits=4):return one_inner(name,dimension,Path(out))


def one_inner(name,dimension,out):
    tick=time.monotonic();folder=out/f'{name}-{dimension}d';folder.mkdir();source=H/'training-panels-v1'/name;profile=H/'profiles-v1'/name
    receipt=read(profile/'complete.json')
    assert receipt['source_neighbor_qualification']['mean_recall']>=.995
    for n in ['neighbors.i32.npy','cosine.f64.npy']:assert sha(profile/n)==receipt['files'][n]
    x=np.array(np.load(source/'vectors.f32.npy',mmap_mode='r')[:65536],np.float64)
    centered=x-x.mean(0);eigenvalues,eigenvectors=np.linalg.eigh(centered.T@centered)
    basis=eigenvectors[:,-dimension:][:,::-1]
    for j in range(dimension):
        if basis[np.argmax(np.abs(basis[:,j])),j]<0:basis[:,j]*=-1
    initial=centered@basis;initial=(initial/np.max(np.abs(initial))*10).astype(np.float32)
    nn=np.load(profile/'neighbors.i32.npy');cos=np.load(profile/'cosine.f64.npy')
    seed=202610181420+dimension
    graph,sigma,rho=graph_from_neighbors(nn,cos,seed)
    save_npz(folder/'graph.npz',graph);np.save(folder/'initial.f32.npy',initial)
    parent,r1=fit(initial,graph,100,seed);np.save(folder/'parent100.f32.npy',parent)
    owner,windows=partition(parent)
    np.save(folder/'owner.i16.npy',owner)
    for w,window in enumerate(windows):
        np.save(folder/f'window{w:02d}-ids.i32.npy',window['ids'])
        np.save(folder/f'window{w:02d}-core.i32.npy',window['core'])
    write(folder/'parent-ready.json',{'status':'complete','utc':now(),'parent_sha256':sha(folder/'parent100.f32.npy'),
        'profile_receipt_sha256':sha(profile/'complete.json'),'fit':r1,'windows':16,'core_rows':4096,'halo_rows':2048})
    # 16 windows each1.5 times its core; total child cost150N. Flatcontrol250N.
    whole,r2=fit(parent,graph,150,seed+10000);np.save(folder/'whole250-restart.f32.npy',whole)
    result={'status':'complete','utc':now(),'name':name,'dimension':dimension,'training_rows':len(x),
        'parent':r1,'whole_continuation':r2,'total_flat_row_epochs':250*len(x),
        'profile_receipt_sha256':sha(profile/'complete.json'),
        'files':{p.name:sha(p) for p in folder.iterdir() if p.suffix in ['.npy','.npz']},
        'heldout_used':False,'seconds':time.monotonic()-tick}
    write(folder/'complete.json',result);return result


def run():
    out=Path(os.environ['TRANSFER_OUT']);tick=time.monotonic();intent=read(H/'parent-maps-intent-v1.json')
    write(out/'intent.json',intent)
    vendor=C/'window-umap-source-v1'
    for n,digest in read(vendor/'manifest.json').items():assert sha(vendor/n)==digest
    while not (H/'profiles-v1/summary.json').exists():
        guard()
        if (H/'profiles-v1/terminal.json').exists():assert read(H/'profiles-v1/terminal.json')['status']=='complete'
        time.sleep(5)
    cases=[(name,d) for name in intent['panels'] for d in [2,3]];records=[]
    with ProcessPoolExecutor(max_workers=3,mp_context=mp.get_context('spawn')) as pool:
        futures=[pool.submit(one,name,d,str(out)) for name,d in cases]
        for future in as_completed(futures):
            r=future.result();records.append(r);write(out/'progress.json',{'status':'parent_controls','utc':now(),'completed':len(records),'total':len(cases)})
            print({'completed':r['name'],'dimension':r['dimension'],'seconds':r['seconds']},flush=True)
    write(out/'summary.json',{'status':'complete','utc':now(),'seconds':time.monotonic()-tick,'fits':records,
        'scope':'Common65Ktraining support parent and250Nwholecontrol; no unseen-quality result.'})


if __name__=='__main__':run()
