"""UNADMITTED M1 three fresh encoders and exactly four common-window heads.

Serving, frozen prototypes/frames, source sampling, native geometry fixtures,
exposure and complete-card costs require separate registered qualification.
"""
from __future__ import annotations

import copy
import hashlib
import math

import torch
from torch import nn
from torch.nn import functional as F

from basemap.pumap.parametric_umap.models.mlp import ResidualBottleneckMLP
from . import m1_geometry_v1 as geometry


def generator(tag):
    payload=b'M1-curved-atlas-screen-v2-initializer\0'+(42).to_bytes(8,'little')+tag.encode()
    return torch.Generator(device='cpu').manual_seed(int.from_bytes(hashlib.sha256(payload).digest()[:8],'little')&((1<<63)-1))


def initialize(module,prefix):
    """Prospective named native Linear initializer; all common tensors copy."""
    with torch.no_grad():
        for name,layer in module.named_modules():
            if isinstance(layer,nn.Linear):
                if layer.weight.device.type!='cpu':raise ValueError('Build initializer artifact on CPU')
                nn.init.kaiming_uniform_(layer.weight,a=math.sqrt(5.),generator=generator(prefix+'/'+name+'/weight'))
                if layer.bias is not None:
                    bound=1/math.sqrt(layer.in_features)
                    layer.bias.uniform_(-bound,bound,generator=generator(prefix+'/'+name+'/bias'))


class CurvedRoot(nn.Module):
    def __init__(self,arm):
        super().__init__()
        if arm not in ('E32-scale','E32-radial','E16xH16'):raise ValueError('Unknown M1 initial encoder')
        self.arm=arm
        self.body=ResidualBottleneckMLP(768,1024,32,num_layers=3)
        self.body.up[1]=nn.LeakyReLU(.01)
        self.root=nn.Sequential(nn.Linear(32,128),nn.SiLU(),nn.Linear(128,3))
        # Nominal beta=1 or c=.25; persist actual rounded raw/effective bytes.
        ratio=.2 if arm=='E32-scale' else (.25-.01)/.99
        self.raw_scalar=nn.Parameter(torch.tensor(math.log(ratio/(1-ratio)),dtype=torch.float32))
        initialize(self.body,'shared/body');initialize(self.root,'shared/root')

    def encode(self,x,*,body_amp=False):
        if x.dtype!=torch.float32 or x.ndim!=2 or x.shape[1]!=768:raise ValueError('Exact canonical FP32 source rows required')
        geometry.finite(x,'canonical input')
        if body_amp and x.device.type!='cuda':raise ValueError('The registered inherited FP16 body path requires CUDA')
        with torch.autocast(device_type=x.device.type,dtype=torch.float16,enabled=body_amp):
            hidden=F.relu(self.body.proj_in(x));hidden=self.body.down(hidden)
            for block in self.body.blocks:hidden=hidden+block(hidden)
            hidden=self.body.up(hidden)
        with torch.autocast(device_type=x.device.type,enabled=False):
            raw=geometry.finite(self.body.proj_out(hidden.float()),'FP32 latent head')
        e=raw[:,:16].double();value=geometry.cap(raw[:,16:].double())
        scalar=geometry.scalar_value(self.raw_scalar,self.arm)
        return e,value,scalar,raw

    def forward(self,x,*,body_amp=False):
        e,value,scalar,raw=self.encode(x,body_amp=body_amp)
        with torch.autocast(device_type=x.device.type,enabled=False):
            coordinates=self.root(torch.cat((e,value),dim=1).float())
        return geometry.finite(coordinates,'FP32 root coordinates'),e,value,scalar,raw


def encoder_roster():
    scale=CurvedRoot('E32-scale');radial=CurvedRoot('E32-radial');hyperbolic=CurvedRoot('E16xH16')
    for model in (radial,hyperbolic):
        model.body=copy.deepcopy(scale.body);model.root=copy.deepcopy(scale.root)
    return scale,radial,hyperbolic


class ChartDecoder(nn.Module):
    def __init__(self):
        super().__init__();self.tokens=nn.Embedding(16,8)
        self.layers=nn.Sequential(nn.Linear(40,128),nn.SiLU(),nn.Linear(128,3))
        initialize(self.layers,'shared/chart')
        with torch.no_grad():self.tokens.weight.normal_(0,.02,generator=generator('shared/chart/tokens'))

    def forward(self,features,chart_ids):
        if features.dtype!=torch.float32 or features.ndim!=2 or features.shape[1]!=32:raise ValueError('The declared chart-input FP32 cast is required')
        if chart_ids.dtype not in (torch.int32,torch.int64) or chart_ids.shape!=(len(features),) or bool(((chart_ids<0)|(chart_ids>=16)).any()):
            raise ValueError('One valid explicit named chart per row is required')
        # Every valid named chart is permitted, including distant charts.
        # A radius flag is diagnostic, not an eligibility or root-fallback rule.
        with torch.autocast(device_type=features.device.type,enabled=False):
            result=self.layers(torch.cat((features,self.tokens(chart_ids)),dim=1))
        return geometry.finite(result,'FP32 chart coordinates')


def head_roster():
    template=ChartDecoder()
    return dict(E_scale=template,E_radial=copy.deepcopy(template),H_log=copy.deepcopy(template),H_tangent=copy.deepcopy(template))


def freeze_encoder(model):
    model.requires_grad_(False);model.eval()
    return model


def optimizer(model):
    return torch.optim.AdamW((p for p in model.parameters() if p.requires_grad),lr=.001,
                             betas=(.9,.999),eps=1e-8,weight_decay=.01,foreach=False,fused=False)


def learning_rate(successful_updates,stage):
    if type(successful_updates) is not int or successful_updates<0:raise ValueError('Nonnegative successful-update cursor required')
    if stage=='chart':
        if successful_updates>=16384:raise ValueError('Chart stage exhausted its fixed endpoint')
        return .001
    if stage!='global' or successful_updates>=323102:raise ValueError('Invalid M1 stage/common horizon')
    return .001*.5*(1+math.cos(math.pi*successful_updates/323102))
