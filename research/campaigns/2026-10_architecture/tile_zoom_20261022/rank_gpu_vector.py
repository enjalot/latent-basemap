"""Performance diagnostic: exact FP64 ranks with batched stable GPU sorts.

No benchmark uses this backend without separate full-array qualification.
"""
from __future__ import annotations
import time
import numpy as np
from experiments.benchmark_20261019.metrics import _validate_truth
from experiments.benchmark_20261019.truth import array_sha256


class RankCache:
    def __init__(self,reference_map,reference_ids,chunk_rows=131072,query_batch=32):
        from basemap.run_controller import require_active_lease
        require_active_lease()
        import torch
        self.torch=torch;self.chunk=int(chunk_rows);self.batch=int(query_batch)
        self.rm=np.asanyarray(reference_map);self.ri=np.asarray(reference_ids,dtype=np.int64)
        assert self.rm.ndim==2 and len(self.rm)==len(self.ri)>0
        assert self.chunk>=15 and self.batch>0
        self.order=np.argsort(self.ri,kind='stable');self.sorted_ids=self.ri[self.order]
        assert np.all(self.sorted_ids[1:]>self.sorted_ids[:-1])
        assert np.isfinite(self.rm).all()
        self.coords=torch.as_tensor(np.array(self.rm[self.order],dtype=np.float64),device='cuda')
        self.ids=torch.as_tensor(self.sorted_ids,device='cuda')
        self.positions=torch.as_tensor(self.order,device='cuda')

    def ranks(self,query_map,query_ids,truth,eligible_ref_mask=None):
        torch=self.torch;start=time.monotonic();qm=np.asarray(query_map);qi=np.asarray(query_ids,dtype=np.int64)
        assert qm.shape==(len(qi),self.rm.shape[1]) and np.isfinite(qm).all()
        offsets,tids,_=_validate_truth(truth,qi,self.ri,15)
        tp=np.searchsorted(self.sorted_ids,tids)
        assert np.all(tp<len(self.ri)) and np.array_equal(self.sorted_ids[tp],tids)
        mask=np.ones(len(self.ri),bool) if eligible_ref_mask is None else np.asarray(eligible_ref_mask,bool)
        assert mask.shape==(len(self.ri),)
        device_mask=torch.as_tensor(mask[self.order],device='cuda')
        strict=np.full(len(tids),-1,np.int64);ties=np.zeros(len(tids),np.int64)
        keep=min(15,len(self.ri));top=np.full((len(qi),keep),-1,np.int64);topd=np.full(top.shape,np.inf)
        with torch.inference_mode():
            for first in range(0,len(qi),self.batch):
                last=min(first+self.batch,len(qi));num=last-first
                q=torch.as_tensor(np.array(qm[first:last],dtype=np.float64),device='cuda')
                ids=torch.as_tensor(qi[first:last],device='cuda')
                lengths=np.diff(offsets[first:last+1]);width=int(lengths.max())
                pad=np.zeros((num,width),np.int64);valid=np.zeros((num,width),bool)
                for j in range(num):
                    a,b=offsets[first+j:first+j+2];pad[j,:b-a]=tp[a:b]
                    valid[j,:b-a]=mask[self.order[tp[a:b]]] & (tids[a:b]!=qi[first+j])
                p=torch.as_tensor(pad,device='cuda');ok=torch.as_tensor(valid,device='cuda')
                delta=self.coords[p][...,0]-q[:,None,0];threshold=delta*delta
                for dim in range(1,q.shape[1]):
                    delta=self.coords[p][...,dim]-q[:,None,dim];threshold=threshold+delta*delta
                lows=torch.zeros((num,width),device='cuda',dtype=torch.int64);counts=torch.zeros_like(lows)
                bestd=torch.full((num,keep),float('inf'),device='cuda',dtype=torch.float64)
                bestp=torch.full((num,keep),-1,device='cuda',dtype=torch.int64)
                for begin in range(0,len(self.ri),self.chunk):
                    end=min(begin+self.chunk,len(self.ri));r=self.coords[begin:end]
                    delta=r[None,:,0]-q[:,None,0];distance=delta*delta
                    for dim in range(1,q.shape[1]):
                        delta=r[None,:,dim]-q[:,None,dim];distance=distance+delta*delta
                    eligible=device_mask[None,begin:end] & (self.ids[None,begin:end]!=ids[:,None])
                    distance.masked_fill_(~eligible,float('inf'))
                    sd,sp=torch.sort(distance,dim=1,stable=True)
                    left=torch.searchsorted(sd,threshold,right=False)
                    right=torch.searchsorted(sd,threshold,right=True)
                    lows+=left;counts+=right-left
                    candd=sd[:,:keep];candp=sp[:,:keep]+begin
                    candp=torch.where(torch.isfinite(candd),candp,torch.full_like(candp,-1))
                    mergedp=torch.cat((bestp,candp),dim=1);mergedd=torch.cat((bestd,candd),dim=1)
                    # Sorted reference positions are stable-ID order; invalid
                    # entries sort after every valid ID and have distance inf.
                    byid=torch.argsort(torch.where(mergedp>=0,mergedp,len(self.ri)),dim=1,stable=True)
                    mergedd=torch.gather(mergedd,1,byid);mergedp=torch.gather(mergedp,1,byid)
                    bydist=torch.argsort(mergedd,dim=1,stable=True)[:,:keep]
                    bestd=torch.gather(mergedd,1,bydist);bestp=torch.gather(mergedp,1,bydist)
                lows=torch.where(ok,lows,torch.full_like(lows,-1)).cpu().numpy()
                counts=torch.where(ok,counts,torch.zeros_like(counts)).cpu().numpy()
                for j in range(num):
                    a,b=offsets[first+j:first+j+2];strict[a:b]=lows[j,:b-a];ties[a:b]=counts[j,:b-a]
                bp=bestp.cpu().numpy();top[first:last]=np.where(bp>=0,self.order[np.maximum(bp,0)],-1)
                topd[first:last]=bestd.cpu().numpy()
        return dict(rank_strictly_closer=strict,rank_tie_count=ties,
            map_top15_reference_positions=top,map_top15_distance_squared=topd,
            query_ids_sha256=array_sha256(qi),reference_ids_set_sha256=array_sha256(self.sorted_ids),
            backend='vector-stable-sort-cuda',distance_arithmetic='FP64 component subtraction, square, ordered sum',
            tie_policy='Full rank intervals; lexicographic distance/stable-ID top15',
            cuda_receipt=dict(query_batch=self.batch,reference_chunk_rows=self.chunk,seconds=time.monotonic()-start))
