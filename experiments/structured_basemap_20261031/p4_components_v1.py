"""UNADMITTED P4 fixed-state J/C/R_HX components; no corpus or CLI side effects.

Only the selected three-arm screen is represented. This is one switched
residual, not evidence of sharing across learned scales. A registered wrapper
must bind the exact MONET A4M small 3D parent, source roles and event law.
"""
from __future__ import annotations

import copy
import itertools
import math

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from basemap.pumap.parametric_umap.models.mlp import ResidualBottleneckMLP


class FrozenParent(nn.Module):
    """Exact native output plus neck after residual sums, before up/ReLU."""
    def __init__(self,model):
        super().__init__()
        if type(model) is not ResidualBottleneckMLP:
            raise TypeError('P4 requires the exact native ResidualBottleneckMLP')
        if (model.proj_in.in_features,model.proj_in.out_features,
            model.down[0].out_features,model.proj_out.out_features,len(model.blocks))!=(768,1024,768,3,2):
            raise ValueError('P4 does not substitute a different parent architecture')
        self.native=model
        self.native.requires_grad_(False);self.train(False)

    def train(self,mode=True):
        super().train(False)
        return self

    @torch.no_grad()
    def forward(self,x):
        if x.dtype!=torch.float32 or x.ndim!=2 or x.shape[1]!=768:
            raise ValueError('Canonical P4 input must be FP32 with 768 features')
        h=self.native.down(F.relu(self.native.proj_in(x)))
        for block in self.native.blocks:h=h+block(h)
        y=self.native.proj_out(self.native.up(h))
        return y,h


class StateResidual(nn.Module):
    """One frozen radius and the two selected display states, s=0 and s=1."""
    def __init__(self,width,radius):
        super().__init__()
        radius=float(np.float32(radius))
        if not math.isfinite(radius) or radius<=0:raise ValueError('Positive finite training calibration radius required')
        self.register_buffer('radius',torch.tensor(radius,dtype=torch.float32))
        self.register_buffer('condition',torch.tensor([1.,0.,0.,0.,math.log(radius)],dtype=torch.float32))
        self.state_first=nn.Linear(5,64);self.state_last=nn.Linear(64,2*width)
        self.hidden=nn.Linear(width,width);self.output=nn.Linear(width,3)
        self.width=width

    def forward(self,y0,features,scale=1):
        if not bool(torch.isfinite(y0).all()):raise FloatingPointError('Nonfinite frozen parent coordinates')
        if scale==0:return y0,None
        if scale!=1:raise ValueError('Only parent and fixed residual states are selected by P4 R1')
        state_logits=self.state_last(F.leaky_relu(self.state_first(self.condition),negative_slope=.1))
        if not bool(torch.isfinite(state_logits).all()):raise FloatingPointError('Nonfinite P4 state logits')
        g,beta_raw=state_logits.split(self.width)
        gamma=1+.25*torch.tanh(g);beta=.25*torch.tanh(beta_raw)
        hidden=features+self.hidden(F.leaky_relu(gamma*features+beta,negative_slope=.1))
        raw=self.output(hidden)
        if not bool(torch.isfinite(raw).all()):raise FloatingPointError('Nonfinite P4 display logits')
        result=y0+(self.radius/math.sqrt(3))*torch.tanh(raw)
        if not bool(torch.isfinite(result).all()):raise FloatingPointError('Nonfinite P4 display coordinates')
        return result,raw


class CodeEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.first=nn.Linear(768,256);self.output=nn.Linear(256,32)
        self.source_skip=nn.Linear(768,32,bias=False)

    def forward(self,x,h):
        return self.output(F.leaky_relu(self.first(h),negative_slope=.1))+self.source_skip(x)


def initialize(module,seed):
    """Prospective CPU Kaiming-normal fan-in, slope .1; every bias zero.

    Layer traversal order is bound by this source. State-final draws are then
    overwritten by zero; display readouts use Xavier normal with gain .01.
    The exact initializer artifact, not only this seed, must be retained.
    """
    generator=torch.Generator(device='cpu').manual_seed(seed)
    with torch.no_grad():
        for layer in module.modules():
            if isinstance(layer,nn.Linear):
                if layer.weight.device.type!='cpu':raise ValueError('Initialize on CPU before device transfer')
                nn.init.kaiming_normal_(layer.weight,a=.1,mode='fan_in',nonlinearity='leaky_relu',generator=generator)
                if layer.bias is not None:layer.bias.zero_()
        display=module.display
        display.state_last.weight.zero_();display.state_last.bias.zero_()
        nn.init.xavier_normal_(display.output.weight,gain=.01,generator=generator)
        display.output.bias.zero_()


class BottleneckResidual(nn.Module):
    def __init__(self,radius,*,stop_display=False,seed=20261030):
        super().__init__()
        self.encoder=CodeEncoder();self.decoder_input=nn.Linear(32,256)
        self.display=StateResidual(256,radius);self.stop_display=bool(stop_display)
        initialize(self,seed)

    def latent(self,x,h):return self.encoder(x,h)

    def decode(self,y0,z,scale=1):
        if scale==0:return y0,None
        return self.display(y0,F.leaky_relu(self.decoder_input(z),negative_slope=.1),scale)

    def forward(self,x,h,y0,scale=1):
        if scale==0:return y0,None,None
        z=self.latent(x,h)
        # C's encoder still changes through latent gradients. Only this path detaches.
        y,raw=self.decode(y0,z.detach() if self.stop_display else z,scale)
        return y,z,raw

    def latent_parameters(self):return self.encoder.parameters()


class DirectResidual(nn.Module):
    def __init__(self,radius,*,seed=20261031):
        super().__init__()
        self.input=nn.Linear(1536,179);self.auxiliary=nn.Linear(179,32)
        self.display=StateResidual(179,radius)
        initialize(self,seed)

    def features(self,x,h):return F.leaky_relu(self.input(torch.cat((h,x),dim=-1)),negative_slope=.1)

    def latent(self,x,h):return self.auxiliary(self.features(x,h))

    def forward(self,x,h,y0,scale=1):
        if scale==0:return y0,None,None
        v=self.features(x,h);z=self.auxiliary(v)
        # The direct display bypasses the auxiliary bottleneck.
        y,raw=self.display(y0,v,scale)
        return y,z,raw

    def latent_parameters(self):return itertools.chain(self.input.parameters(),self.auxiliary.parameters())


def clone_joint_and_control(warm_model):
    if not isinstance(warm_model,BottleneckResidual) or warm_model.stop_display:
        raise ValueError('Expected the one shared warm producer')
    joint=copy.deepcopy(warm_model);control=copy.deepcopy(warm_model);control.stop_display=True
    return joint,control


def fresh_optimizer(model,stage):
    """Warm display blocks are absent, preventing even AdamW decay on them.

    All three residual arms get new optimizer states after warm production;
    no warm moments or scheduler cursor enter the residual comparison.
    """
    if stage not in ('warm','residual'):raise ValueError('Unknown P4 stage')
    parameters=model.latent_parameters() if stage=='warm' else model.parameters()
    return torch.optim.AdamW(parameters,lr=.001,betas=(.9,.999),eps=1e-8,
                             weight_decay=.01,foreach=False,fused=False)


def residual_learning_rate(successful_updates,*,warmup_steps):
    """Successful-update common horizon; warmup is explicitly bound by caller."""
    horizon=650874;u=int(successful_updates);warmup=int(warmup_steps)
    if not 0<=u<horizon or not 0<=warmup<horizon:raise ValueError('Invalid common schedule cursor/policy')
    if warmup and u<warmup:return .001*(u+1)/warmup
    return .001*.5*(1+float(np.cos(np.pi*(u-warmup)/max(1,horizon-warmup))))


def radial_probability(left,right,*,length):
    """Inspected safe-zero UMAP power, native FP32 operation order.

    Unlike the parent's optional training recovery, nonfinite values fail.
    No cap on negative losses, distance-band weight or adaptive rank sampler.
    """
    if left.dtype!=torch.float32 or right.dtype!=torch.float32:raise ValueError('P4 requires FP32 pair coordinates')
    if left.ndim!=2 or left.shape!=right.shape or left.shape[1]==0:raise ValueError('Matching nonempty coordinate dimensions required')
    scale=torch.as_tensor(length,dtype=torch.float32,device=left.device)
    if scale.ndim!=0 or not bool(torch.isfinite(scale)) or not bool(scale>0):raise ValueError('Invalid frozen latent/display length')
    scale_squared=scale*scale
    if not bool(torch.isfinite(scale_squared)) or not bool(scale_squared>0):raise FloatingPointError('Invalid FP32 squared length')
    delta=left-right;r2=delta.square().sum(dim=1)
    if not bool(torch.isfinite(r2).all()):raise FloatingPointError('Nonfinite raw P4 squared distance')
    r2s=r2/scale_squared
    if not bool(torch.isfinite(r2s).all()):raise FloatingPointError('Nonfinite P4 squared distance')
    radial_nz=r2s.clamp_min(torch.finfo(r2s.dtype).tiny).pow(.7905)
    radial=torch.where(r2==0,torch.zeros_like(radial_nz),radial_nz)
    raw=torch.pow(1+1.9328*radial,-1.)
    if not bool(torch.isfinite(raw).all()):raise FloatingPointError('Nonfinite P4 probability')
    return raw.clamp(min=1e-7,max=1-1e-7),raw


def pair_loss(coordinates,left_positions,right_positions,labels,*,length):
    if labels.dtype!=torch.float32 or labels.ndim!=1 or not len(labels) or not bool(((labels==0)|(labels==1)).all()):
        raise ValueError('P4 requires original binary event labels')
    if left_positions.shape!=labels.shape or right_positions.shape!=labels.shape:
        raise ValueError('All events and multiplicities must remain aligned')
    for positions in (left_positions,right_positions):
        if positions.dtype not in (torch.int32,torch.int64) or bool(((positions<0)|(positions>=len(coordinates))).any()):
            raise ValueError('P4 endpoints must be valid nonnegative integer positions')
    probability,raw=radial_probability(coordinates[left_positions],coordinates[right_positions],length=length)
    values=F.binary_cross_entropy(probability,labels,reduction='none')
    if not bool(torch.isfinite(values).all()):raise FloatingPointError('Nonfinite P4 BCE')
    mean=values.mean()
    if not bool(torch.isfinite(mean)):raise FloatingPointError('Nonfinite P4 event mean')
    return mean,raw


def objective(model,x,h,y0,left_positions,right_positions,labels,*,latent_length,stage):
    if stage=='warm':
        z=model.latent(x,h)
        loss,raw=pair_loss(z,left_positions,right_positions,labels,length=latent_length)
        return loss,dict(latent_loss=loss,latent_raw_q=raw)
    if stage!='residual':raise ValueError('Unknown P4 stage')
    y,z,raw_display=model(x,h,y0)
    display,raw_y=pair_loss(y,left_positions,right_positions,labels,length=1.)
    latent,raw_z=pair_loss(z,left_positions,right_positions,labels,length=latent_length)
    return display+.1*latent,dict(display_loss=display,latent_loss=latent,display_raw_q=raw_y,
                                latent_raw_q=raw_z,pre_tanh=raw_display,coordinates=y,code=z)
