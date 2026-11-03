"""MONET retrieval codes and separate nonlinear display decoders."""
from .common import *
import torch
from torch import nn
from torch.nn import functional as F

ARMS=['independent16','independent32','independent96','nested']


class CodeModel(nn.Module):
    def __init__(self,arm):
        super().__init__();torch.manual_seed(2026102752)
        self.widths=[16,32,96] if arm=='nested' else [int(arm.removeprefix('independent'))]
        self.encoder=nn.Sequential(nn.Linear(1536,512),nn.SiLU(),nn.Linear(512,max(self.widths)))
        self.decoders=nn.ModuleDict({str(w):nn.Sequential(nn.Linear(w,128),nn.SiLU(),nn.Linear(128,2)) for w in self.widths})
        for decoder in self.decoders.values():nn.init.zeros_(decoder[-1].weight);nn.init.zeros_(decoder[-1].bias)

    def forward(self,x):
        z=self.encoder(x)
        return {w:F.normalize(z[:,:w],dim=1,eps=1e-8) for w in self.widths}


def optimizer(model):return torch.optim.AdamW(model.parameters(),lr=3e-4,weight_decay=.01,foreach=False)


def step(model,opt,data,draw,update,horizon=16384):
    import math
    retrieval=update%2==0
    indices=draw['pairs'] if retrieval else draw['display']
    x=data['raw'][indices.reshape(-1)].float();x=F.normalize(x,dim=1,eps=1e-8)
    codes=model(x);losses=[]
    if retrieval:
        target=(x.reshape(-1,2,1536)[:,0]*x.reshape(-1,2,1536)[:,1]).sum(1).detach()
        for width,z in codes.items():
            pair=z.reshape(-1,2,width);pred=(pair[:,0]*pair[:,1]).sum(1)
            losses.append(F.mse_loss(pred,target))
    else:
        target=(data['display'][indices]-data['display_mean'])/data['display_scale']
        for width,z in codes.items():losses.append(F.mse_loss(model.decoders[str(width)](z),target))
    loss=torch.stack(losses).mean()
    if not torch.isfinite(loss):raise FloatingPointError('Nonfinite code loss')
    lr=3e-4*.5*(1+math.cos(math.pi*update/horizon))
    for group in opt.param_groups:group['lr']=lr
    opt.zero_grad(set_to_none=True);loss.backward()
    norm=torch.nn.utils.clip_grad_norm_(model.parameters(),float('inf'),error_if_nonfinite=True);opt.step()
    return torch.stack((loss.detach(),norm.detach()))
