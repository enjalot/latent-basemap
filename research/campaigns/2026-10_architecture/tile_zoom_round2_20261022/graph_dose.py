"""Replay a separately qualified insertion schedule with static CUDA graph inputs.

CPU Adam step counters are consumed only while recording the graph: each of
its registered updates receives exactly the original Python bias-correction constants.
Every replay resets delta/moments and copies new per-record inputs. This avoids
changing to capturable Adam's distinct numerical path.
"""
import numpy as np
from .insertion import CachedInsertion,decode_bounds,fixed_sum,independent_difference
from .tiles import numpy_owner,owner_bounds


class GraphDoseInsertion(CachedInsertion):
    def __init__(self,*args,steps=256,**kwargs):
        self.steps=int(steps);assert self.steps in (16,64,256)
        super().__init__(*args,**kwargs);self.graph=None;self.graph_preparation_seconds=0.

    def prepare_inputs(self,base,ids,anchors):
        import torch
        self.count=len(base);take=np.minimum(np.arange(1024),self.count-1)
        base=np.asarray(base)[take];ids=np.asarray(ids)[take];anchors=np.asarray(anchors)[take]
        if self.geometry is None:
            qo=numpy_owner(base,self.grid,self.level)
            _,lo,_,up=owner_bounds(torch.as_tensor(base,device='cuda'),self.grid,self.level)
        else:
            qo,lo,up=self.geometry.route(base);lo=torch.as_tensor(lo,device='cuda');up=torch.as_tensor(up,device='cuda')
        starts=np.array([self.mapping.get(tuple(c),(0,0))[0] for c in qo])
        sizes=np.array([self.mapping.get(tuple(c),(0,0))[1] for c in qo])
        positive=(np.ones(anchors.shape,bool) if self.arm!='tile_only' else np.all(self.owner[anchors]==qo[:,None,:],axis=2))
        self.active=positive.any(1);self.base_cpu=base;self.positive_cpu=positive
        data=dict(b=torch.as_tensor(base,device='cuda'),lo=lo,up=up,
            aa=torch.as_tensor(anchors.astype(np.int64),device='cuda'),pm=torch.as_tensor(positive,device='cuda',dtype=torch.float32),
            starts=torch.as_tensor(starts,device='cuda'),sizes=torch.as_tensor(sizes,device='cuda'),
            qid=torch.as_tensor(ids.astype(np.int64)%2147483647,device='cuda')[:,None],
            mask=torch.as_tensor(self.active,device='cuda',dtype=torch.float32))
        if not hasattr(self,'v'):self.v={k:x.clone() for k,x in data.items()}
        else:
            for k,x in data.items():self.v[k].copy_(x)

    def body(self):
        import torch
        from torch.optim.adam import adam
        c=self.v;delta=self.delta;self.cpu_step.zero_()
        with torch.no_grad():delta.zero_();self.avg.zero_();self.avg2.zero_()
        slot=torch.arange(135,device='cuda')[None,:]
        is_global=slot>=101 if self.arm!='tile_only' else torch.zeros_like(slot,dtype=torch.bool)
        is_global=is_global.expand(1024,-1)|((c['sizes'][:,None]==0)&(self.arm!='tile_only'))
        local_weight=(c['sizes'].float()/self.n).pow(.75)[:,None]
        nw=torch.where(is_global,torch.ones_like(local_weight),local_weight).expand(-1,135)
        weights=torch.cat((c['pm'],nw),1);labels=torch.cat((torch.ones_like(c['pm']),torch.zeros_like(nw)),1)
        denominator=fixed_sum(weights).clamp_min(1)
        for step in range(self.steps):
            draw=(c['qid']*48271+(step+1)*104729+(slot+1)*13007+(self.level+1)*7919+self.seed)%2147483647
            for _ in range(3):draw=(draw*48271)%2147483647
            local=self.order[c['starts'][:,None]+draw%c['sizes'][:,None].clamp_min(1)]
            neg=torch.where(is_global,draw%self.n,local);delta.grad=None
            y=decode_bounds(c['b'],delta,c['lo'],c['up']);targets=torch.cat((self.tc[c['aa']],self.tc[neg]),1)
            diff=independent_difference(y,targets);r2=diff[:,:,0].square()
            for axis in range(1,diff.shape[2]):r2=r2+diff[:,:,axis].square()
            radial=torch.where(r2==0,torch.zeros_like(r2),r2.clamp_min(torch.finfo(r2.dtype).tiny).pow(.7905))
            probability=(1+1.9328*radial).reciprocal().clamp(1e-7,1-1e-7)
            loss=torch.nn.functional.binary_cross_entropy(probability,labels,reduction='none')
            per=fixed_sum(loss*weights)/denominator;(per*c['mask']).sum().backward()
            with torch.no_grad():
                adam([delta],[delta.grad],[self.avg],[self.avg2],[],[self.cpu_step],
                    foreach=None,capturable=False,differentiable=False,fused=None,amsgrad=False,
                    beta1=.9,beta2=.999,lr=.05*.5*(1+np.cos(np.pi*step/self.steps)),weight_decay=0,eps=1e-8,maximize=False)
                if step==0:self.first_loss.copy_(per)
                if step==self.steps-1:self.last_loss.copy_(per)
        with torch.no_grad():self.output.copy_(decode_bounds(c['b'],delta,c['lo'],c['up']))

    def insert(self,base,ids,anchors,steps=256):
        import torch
        import time
        assert steps==self.steps
        self.prepare_inputs(base,ids,anchors)
        if self.graph is None:
            start=time.monotonic();self.delta=torch.nn.Parameter(torch.zeros_like(self.v['b']))
            self.avg=torch.zeros_like(self.delta);self.avg2=torch.zeros_like(self.delta)
            self.cpu_step=torch.tensor(0.,device='cpu');self.first_loss=torch.empty(1024,device='cuda');self.last_loss=torch.empty_like(self.first_loss)
            self.output=torch.empty_like(self.v['b']);stream=torch.cuda.Stream();stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):self.body()
            torch.cuda.current_stream().wait_stream(stream);torch.cuda.synchronize()
            self.graph=torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph):self.body()
            self.graph_preparation_seconds=time.monotonic()-start
        self.graph.replay();value=self.output.cpu().numpy().copy();assert np.isfinite(value).all()
        assert torch.isfinite(self.delta.grad).all()
        np.testing.assert_array_equal(value[~self.active],self.base_cpu[~self.active])
        active=self.v['mask'][:self.count].bool()
        losses=[float(x[:self.count][active].mean()) if bool(active.any()) else 0. for x in (self.first_loss,self.last_loss)]
        return value[:self.count],dict(identity_fallback_rows=int((~self.active[:self.count]).sum()),
            retained_source_anchor_fraction=float(self.positive_cpu[:self.count].mean()),initial_sampled_loss=losses[0],final_sampled_loss=losses[1])
