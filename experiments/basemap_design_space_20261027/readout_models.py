"""Frozen-code readouts; capacity and input representation are separate controls."""
from .common import *
import torch
from torch import nn
from torch.nn import functional as F
import numpy as np
import math

ARMS=['learned128','learned512','pca512','source512']
HORIZON=32768


class Readout(nn.Module):
    def __init__(self,arm):
        super().__init__();torch.manual_seed(2026102797);width=1536 if arm=='source512' else 96
        self.net=nn.Sequential(nn.Linear(width,128),nn.SiLU(),nn.Linear(128,2)) if arm=='learned128' else nn.Sequential(nn.Linear(width,512),nn.SiLU(),nn.Linear(512,512),nn.SiLU(),nn.Linear(512,2))
        nn.init.zeros_(self.net[-1].weight);nn.init.zeros_(self.net[-1].bias)
    def forward(self,x):return self.net(x)


def optimizer(model):return torch.optim.AdamW(model.parameters(),lr=3e-4,weight_decay=.01,foreach=False)


def step(model,opt,data,i):
    ix=data['draws'][i].long();x=data['features'][ix].float()
    if data['raw_source']:x=F.normalize(x,dim=1,eps=1e-8)
    target=(data['target'][ix]-data['mean'])/data['scale'];loss=F.mse_loss(model(x),target)
    if not torch.isfinite(loss):raise FloatingPointError('nonfinite readout')
    for group in opt.param_groups:group['lr']=3e-4*.5*(1+math.cos(math.pi*i/HORIZON))
    opt.zero_grad(set_to_none=True);loss.backward();norm=torch.nn.utils.clip_grad_norm_(model.parameters(),float('inf'),error_if_nonfinite=True);opt.step()
    return torch.stack((loss.detach(),norm.detach()))


def load(prep,arm):
    raw=arm=='source512';binding=prep['raw'] if raw else prep['features']['pca' if arm=='pca512' else 'learned']
    x=np.load(checked(binding),mmap_mode='r');features=torch.empty(x.shape,dtype=torch.float16 if raw else torch.float32,device='cuda')
    for begin in range(0,len(x),16384):features[begin:begin+16384].copy_(torch.from_numpy(np.array(x[begin:begin+16384],copy=True)))
    return dict(features=features,raw_source=raw,draws=torch.from_numpy(np.load(checked(prep['draws']))).cuda(),target=torch.from_numpy(np.load(checked(prep['target']))).cuda(),
        mean=torch.tensor(prep['display_mean'],device='cuda',dtype=torch.float32),scale=prep['display_scale'])


def project(model,features,mean,scale,raw_source=False):
    output=np.empty((len(features),2),np.float32);model.eval()
    with torch.inference_mode():
        for begin in range(0,len(features),2048):
            x=features[begin:begin+2048];x=x.to(device='cuda',dtype=torch.float32) if torch.is_tensor(x) else torch.as_tensor(np.array(x,copy=True),device='cuda',dtype=torch.float32)
            if raw_source:x=F.normalize(x,dim=1,eps=1e-8)
            padded=torch.zeros((2048,x.shape[1]),device='cuda');padded[:len(x)]=x
            output[begin:begin+len(x)]=(model(padded)[:len(x)]*scale+mean).cpu().numpy()
    return output
