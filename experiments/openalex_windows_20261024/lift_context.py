"""Window-normalized partition functions and smooth local average precision."""
from .common import *
from .prepare import setup
import numpy as np
import sys
import time


def prepare():
    start=time.monotonic();reg=read(ROOT/'registrations/round6-v1.json');parent=reg['parent_name']
    fp=ROOT/'fits'/parent/'fit.json';fit=read(fp);p=read(fit['partition']['path'])
    owner=np.load(p['owner']['path']);local=np.load(fit['local']['path']);knn=np.asarray(np.load(ROOT/'data/legacy255k/knn50.i32.npy',mmap_mode='r')[:,:15])
    mask=owner[knn]==owner[:,None];counts=np.bincount(owner);order=np.argsort(owner,kind='stable')
    begins=np.r_[0,np.cumsum(counts)[:-1]];position=np.empty(len(owner),np.int64);position[order]=np.arange(len(owner))
    initial=np.empty_like(local);hard=np.empty((len(owner),64),np.int32);scales=[]
    from scipy.spatial import cKDTree
    for cell in range(len(counts)):
        rows=np.flatnonzero(owner==cell);assert len(rows)>=80
        distances=np.linalg.norm(local[rows,None,:]-local[knn[rows]],axis=2)
        scale=max(float(np.median(distances[mask[rows]])),1e-4);center=local[rows].mean(axis=0,dtype=np.float64)
        initial[rows]=((local[rows]-center)/scale).astype(np.float32);scales.append(scale)
        tree=cKDTree(local[rows])
        for first in range(0,len(rows),4096):
            selected=rows[first:first+4096];near=rows[tree.query(local[selected],k=80,workers=4)[1]]
            valid=(near!=selected[:,None])&~(near[:,:,None]==knn[selected,None,:]).any(axis=2)
            pick=np.argsort(~valid,axis=1,kind='stable')[:,:64]
            chosen=np.take_along_axis(near,pick,axis=1)
            assert np.take_along_axis(valid,pick,axis=1).all()
            hard[selected]=chosen
    out=ROOT/'data/lift-objective';out.mkdir()
    arrays=dict(initial=initial,owner=owner,positive=knn,positive_mask=mask,hard=hard,counts=counts,order=order,begins=begins,position=position)
    for key,value in arrays.items():np.save(out/f'{key}.npy',value)
    write(out/'complete.json',dict(status='complete',parent=bind(fp),partition=fit['partition'],
        arrays={key:bind(out/f'{key}.npy') for key in arrays},source15_same_owner_fraction=float(mask.mean()),
        rows_without_positive=int((~mask.any(axis=1)).sum()),hard_negative_count=64,
        negative_proposal='64 nearest parent-map nonself non-source15 rows per owner; proposal frozen, uniform remainder remains sampled',
        per_owner_source_edge_distance_median=scales,elapsed_seconds=time.monotonic()-start,source=bind(Path(__file__)),completed_utc=now()))
    print('window objective proposals ready',time.monotonic()-start,flush=True)



if __name__=='__main__':prepare()
