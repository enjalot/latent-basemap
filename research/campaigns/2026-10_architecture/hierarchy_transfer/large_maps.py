"""Nested262K coarse level and two controls covering a three-level policy."""
from concurrent.futures import ProcessPoolExecutor,as_completed
import multiprocessing as mp
import os
from pathlib import Path
import time
import numba
import numpy as np
from threadpoolctl import threadpool_limits
from common import H,guard,now,read,write,sha
from layout import graph_from_neighbors,fit


def one(name,d,out):
    numba.set_num_threads(2)
    with threadpool_limits(limits=2):return inner(name,d,Path(out))


def inner(name,d,out):
    tick=time.monotonic();key=f'{name}-{d}d';folder=out/key;folder.mkdir();profile=H/'scale-profiles-v1'/name
    receipt=read(profile/'complete.json');assert receipt['rows']==262144
    for filename in ['neighbors.i32.npy','cosine.f64.npy']:assert sha(profile/filename)==receipt['files'][filename]
    x=np.array(np.load(H/'training-panels-v1'/name/'vectors.f32.npy',mmap_mode='r'),np.float64)
    assert len(x)==262144;centered=x-x.mean(0);_,basis=np.linalg.eigh(centered.T@centered);basis=basis[:,-d:][:,::-1]
    for j in range(d):
        if basis[np.argmax(abs(basis[:,j])),j]<0:basis[:,j]*=-1
    initial=centered@basis;initial=(initial/np.max(abs(initial))*10).astype(np.float32)
    nn=np.load(profile/'neighbors.i32.npy');cos=np.load(profile/'cosine.f64.npy');seed=202610181520+d
    graph,_,_=graph_from_neighbors(nn,cos,seed);del x,centered,nn,cos
    np.save(folder/'initial.f32.npy',initial);base,r0=fit(initial,graph,200,seed);np.save(folder/'coarse200.f32.npy',base)
    write(folder/'coarse-ready.json',{'status':'complete','utc':now(),'fit':r0,'coordinates_sha256':sha(folder/'coarse200.f32.npy'),
        'profile_receipt_sha256':sha(profile/'complete.json')})
    restart,r1=fit(base,graph,63,seed+10000);np.save(folder/'flat263-restart.f32.npy',restart)
    longer,r2=fit(initial,graph,263,seed);np.save(folder/'flat263-long.f32.npy',longer)
    result={'status':'complete','utc':now(),'name':name,'dimension':d,'training_rows':262144,
        'fits':{'coarse200':r0,'restart63':r1,'flat263long':r2},
        'three_level_total_row_epochs':200*262144+250*65536,'control_total_row_epochs':263*262144,
        'profile_receipt_sha256':sha(profile/'complete.json'),'seconds':time.monotonic()-tick,
        'files':{p.name:sha(p) for p in folder.glob('*.npy')},'quality_scored':False,
        'scope':'Fourfoldsupport and fixed three-levelmatchedcost controls; no claim about equal totaledge/searchwork.'}
    assert result['control_total_row_epochs']>=result['three_level_total_row_epochs']
    write(folder/'complete.json',result);return result


def run():
    tick=time.monotonic();out=Path(os.environ['TRANSFER_OUT']);intent=read(H/'large-maps-intent-v1.json');write(out/'intent.json',intent)
    records=[]
    with ProcessPoolExecutor(max_workers=2,mp_context=mp.get_context('spawn')) as pool:
        pending=[pool.submit(one,name,d,str(out)) for name in intent['panels'] for d in [2,3]]
        for future in as_completed(pending):
            r=future.result();records.append(r);write(out/'progress.json',{'status':'large_coarse_controls','utc':now(),'completed':len(records),'total':16})
            print({'completed':r['name'],'dimension':r['dimension'],'seconds':r['seconds']},flush=True)
    write(out/'summary.json',{'status':'complete','utc':now(),'seconds':time.monotonic()-tick,'fits':records,'quality_scored':False})


if __name__=='__main__':run()
