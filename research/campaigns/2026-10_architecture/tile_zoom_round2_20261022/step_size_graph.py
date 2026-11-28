"""Captured step-size variant; shared input/reset/replay path stays frozen."""
import numpy as np
from .graph_dose import GraphDoseInsertion
from .insertion import decode_bounds,fixed_sum,independent_difference

class StepSizeGraph(GraphDoseInsertion):
    def __init__(self,*args,learning_rate=.05,**kwargs):
        self.learning_rate=float(learning_rate)
        assert self.learning_rate in (.005,.01,.02,.05)
        super().__init__(*args,**kwargs)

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
                    beta1=.9,beta2=.999,lr=self.learning_rate*.5*(1+np.cos(np.pi*step/self.steps)),weight_decay=0,eps=1e-8,maximize=False)
                if step==0:self.first_loss.copy_(per)
                if step==self.steps-1:self.last_loss.copy_(per)
        with torch.no_grad():self.output.copy_(decode_bounds(c['b'],delta,c['lo'],c['up']))

