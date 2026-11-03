"""Frozen overview with one teacher detail or two genuinely conditioned scales."""
import torch
from torch import nn
import math

class Detail(nn.Module):
    def __init__(self,dim,bound,levels=2,bias=False):
        super().__init__();torch.manual_seed(2026102795);self.levels=levels;self.bound=float(bound)
        self.embedding=nn.Embedding(levels,16);nn.init.zeros_(self.embedding.weight)
        self.net=nn.Sequential(nn.Linear(dim+16,512),nn.SiLU(),nn.Linear(512,512),nn.SiLU(),nn.Linear(512,2))
        nn.init.zeros_(self.net[-1].weight);nn.init.zeros_(self.net[-1].bias)
        self.logit_bias=nn.Parameter(torch.zeros(levels),requires_grad=bias)
    def forward(self,x,level):
        return self.bound*torch.tanh(self.net(torch.cat((x,self.embedding.weight[level].expand(len(x),-1)),1)))

def optimizer(model):return torch.optim.AdamW(model.parameters(),lr=3e-4,weight_decay=.01,foreach=False)

def kernel(z,a,b,bias):
    d=(z[:,0]-z[:,1]).square().sum(1).clamp_min(1e-12)
    return torch.sigmoid(-torch.log(torch.as_tensor(a,device=d.device))-b*torch.log(d)+bias).clamp(1e-7,1-1e-7)

def trainstep(model,opt,data,step,kind,arm,horizon):
    from torch.nn import functional as F
    level=0 if kind=='teacher' else step%2;n=len(data['x'])
    if kind=='teacher':
        c=torch.randint(512,(512,),device='cuda');i=torch.randint(256,(512,),device='cuda');j=torch.randint(255,(512,),device='cuda');j+=j>=i
        pair=torch.stack((data['contexts'][c,i],data['contexts'][c,j]),1);target_z=torch.stack((data['teacher'][c,i],data['teacher'][c,j]),1);scale=data['context_scale'][c]
    else:
        ix=torch.randint(len(data['pairs']),(512,),device='cuda');pair=data['pairs'][ix]
    z=data['base'][pair]+model(data['x'][pair.reshape(-1)],level).reshape(-1,2,2)
    if kind=='teacher':
        if arm=='native':
            target=(data['near'][pair[:,0]]==pair[:,1,None]).any(1).float();q=kernel(z,data['a'],data['b'],0);relation=F.binary_cross_entropy(q,target)
        else:
            d=torch.linalg.vector_norm(z[:,0]-z[:,1],dim=1)/scale;t=torch.linalg.vector_norm(target_z[:,0]-target_z[:,1],dim=1)/scale
            relation=F.huber_loss(d,t,delta=.1)
        coordinate=(((z-target_z)/scale[:,None,None]).square().mean()) if arm in ['frame','frame_anchor'] else z.sum()*0
        anchors=torch.randint(n,(512,),device='cuda');anchor=(model(data['x'][anchors],level)/data['radius']).square().mean()
        weight=.1 if arm in ['anchor','frame_anchor'] else .001
        loss=relation+.5*coordinate+weight*anchor
    else:
        if arm=='native':target=(data['near'][pair[:,0]]==pair[:,1,None]).any(1).float()
        else:
            tag='raw' if arm=='raw_distinct' else 'cal';a0=data[tag+'1'][ix];a1=data[tag+'16'][ix]
            target=(a0+a1)*.5 if arm=='cal_average_bias' else a0 if level==1 else a1
        q=kernel(z,data['a'],data['b'],model.logit_bias[level]);relation=F.binary_cross_entropy(q,target)
        anchors=torch.randint(n,(512,),device='cuda');anchor=(model(data['x'][anchors],level)/data['radius']).square().mean();coordinate=z.sum()*0
        loss=relation+.001*anchor
    assert torch.isfinite(loss)
    for g in opt.param_groups:g['lr']=3e-4*.5*(1+math.cos(math.pi*step/horizon))
    opt.zero_grad(set_to_none=True);loss.backward();norm=torch.nn.utils.clip_grad_norm_(model.parameters(),float('inf'),error_if_nonfinite=True);opt.step()
    return torch.stack((loss.detach(),relation.detach(),coordinate.detach(),anchor.detach(),norm.detach()))
