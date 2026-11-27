"""UNADMITTED P3 R2 finite field/static primitives with ordered arithmetic.

This eager reference intentionally separates multiplication and addition.
Compilation, fused replacements and AMP are not silently selected. A future
runner must qualify the actual canonical serving path and charge its costs.
No prototype selection, corpus access, fitting or numerical test runs here.
"""
from __future__ import annotations

import copy
import hashlib
import math

import torch
from torch import nn
from torch.nn import functional as F

from basemap.pumap.parametric_umap.models.mlp import ResidualBottleneckMLP


def finite(value,label):
    if not bool(torch.isfinite(value).all()):raise FloatingPointError('Nonfinite P3 '+label)
    return value


def ordered_sum(value,dim=-1):
    """Ascending component sum, separate eager additions, no reduction tree."""
    value=value.movedim(dim,-1)
    result=torch.zeros(value.shape[:-1],dtype=value.dtype,device=value.device)
    for index in range(value.shape[-1]):result=result+value[...,index]
    return result


def norm_squared64(value):
    wide=finite(value,'raw coordinates').to(torch.float64)
    return ordered_sum(wide*wide)


def radial_conversion(raw,radius):
    """Ordered FP64 norm and quotient, rounded to input parameter dtype.

    Scientific parameters are FP32. FP64 input is reserved for independently
    registered derivative/conversion reference fixtures, never a release swap.
    """
    if raw.dtype not in (torch.float32,torch.float64) or raw.shape[-1]!=35:
        raise ValueError('The registered radial state has35 floating coordinates')
    wide=raw.to(torch.float64)
    denominator=torch.sqrt(norm_squared64(raw)+float(radius)*float(radius))
    return finite((float(radius)*wide/denominator[...,None]).to(raw.dtype),'effective radial coordinates')


def ball8(raw):
    """Interior identity including the boundary; exterior tangent derivative."""
    squared=norm_squared64(raw)
    safe_norm=torch.sqrt(squared.clamp_min(64.))
    projected=8.*raw.to(torch.float64)/safe_norm[...,None]
    return finite(torch.where((squared<=64.)[...,None],raw.to(torch.float64),projected).to(raw.dtype),'static ball projection')


def clip_source_dot(value):
    finite(value,'source dot')
    interior=(value>-1)&(value<1)
    # Framework clamp commonly propagates at exact endpoints; this declared
    # convention instead has zero derivative at both -1 and +1.
    return torch.where(interior,value,value.clamp(-1,1).detach())


def source_distances(x,prototypes):
    if x.ndim!=2 or x.shape[1]!=768 or prototypes.shape!=(128,768) or x.dtype!=prototypes.dtype:
        raise ValueError('Canonical source rows and128 frozen source prototypes required')
    finite(x,'source input');finite(prototypes,'source prototypes')
    dot=torch.zeros((len(x),128),device=x.device,dtype=x.dtype)
    for index in range(768):
        product=x[:,index:index+1]*prototypes[None,:,index]
        dot=dot+product
    return finite(2.-2.*clip_source_dot(dot),'clipped source squared range')


def source_features(distances,beta,temperatures):
    if distances.ndim!=2 or distances.shape[1]!=128 or temperatures.shape!=(3,):raise ValueError('Wrong P3 source feature shape')
    if not bool(torch.isfinite(temperatures).all()) or not bool((temperatures>0).all()):raise ValueError('Finite positive training temperatures required')
    if beta.ndim!=0 or not bool(torch.isfinite(beta)) or not .5<=float(beta)<=2.:raise ValueError('Invalid effective beta')
    epsilon=distances.new_tensor(.05)
    delta=finite(torch.sqrt((beta*beta)*distances+epsilon*epsilon),'source target ranges')
    weights=[]
    for level,m in enumerate((16,64,128)):
        logits=-distances[:,:m]/temperatures[level]
        shifted=logits-logits.amax(dim=1,keepdim=True)
        exp=finite(torch.exp(shifted),'source affinity exponential')
        total=ordered_sum(exp,dim=1)
        probability=exp/total[:,None]
        weights.append(finite(.95*probability+.05/m,'source affinities'))
    return delta,weights


def field_step(state,warm,locations,delta,weight,eta):
    m=weight.shape[1]
    if m not in (16,64,128):raise ValueError('Unknown nested field level')
    displacement=state[:,None,:]-locations[None,:m,:]
    epsilon=state.new_tensor(.05)
    radius=torch.sqrt(ordered_sum(displacement*displacement)+epsilon*epsilon)
    radial=delta[:,:m,None]*displacement/radius[:,:,None]
    contribution=locations[None,:m,:]+radial
    weighted=weight[:,:,None]*contribution
    majorizer=.5*(warm+ordered_sum(weighted,dim=1))
    next_state=(1.-eta)*state+eta*majorizer
    finite(next_state,'field state')
    if bool((norm_squared64(next_state)>(8.+1e-4)**2).any()):raise FloatingPointError('Registered field radius check failed')
    return next_state


def field_energy(state,warm,locations,delta,weight):
    m=weight.shape[1];displacement=state[:,None,:]-locations[None,:m,:]
    epsilon=state.new_tensor(.05)
    radius=torch.sqrt(ordered_sum(displacement*displacement)+epsilon*epsilon)
    error=radius-delta[:,:m];difference=state-warm
    return .5*ordered_sum(difference*difference)+.5*ordered_sum(weight*error*error,dim=1)


def field_path(warm,locations,delta,weights,steps,*,intervention='ordinary',energies=False):
    if intervention not in ('ordinary','clamp','continued'):raise ValueError('Unregistered field intervention')
    if warm.ndim!=2 or warm.shape[1]!=35 or locations.shape!=(128,35) or steps.shape!=(6,):raise ValueError('Wrong field state shape')
    if not bool(torch.isfinite(steps).all()) or not bool(((steps>=.5)&(steps<=1.)).all()):raise ValueError('Invalid effective field steps')
    state=warm;path={0:warm};energy=[]
    for index in range(6):
        level=index//2
        if intervention=='clamp':state=torch.cat((warm[:,:32],state[:,32:]),dim=1)
        before=field_energy(state,warm,locations,delta,weights[level]) if energies else None
        state=field_step(state,warm,locations,delta,weights[level],steps[index])
        if intervention=='clamp':state=torch.cat((warm[:,:32],state[:,32:]),dim=1)
        if energies:
            after=field_energy(state,warm,locations,delta,weights[level])
            energy.append(dict(level=level,before=before,after=after,
                               scope='off-manifold clamp' if intervention=='clamp' else 'same-level objective'))
        if index in (1,3,5):path[index+1]=state
    if intervention=='continued':
        before=field_energy(state,warm,locations,delta,weights[2]) if energies else None
        for index in range(58):state=field_step(state,warm,locations,delta,weights[2],steps[4+index%2])
        path[64]=state
        if energies:energy.append(dict(level=2,before=before,after=field_energy(state,warm,locations,delta,weights[2]),scope='same final-level continuation objective'))
    return state,path,energy


def named_generator(tag):
    digest=hashlib.sha256(b'P3-R2-initializer-v1\0'+(42).to_bytes(8,'little')+tag.encode()).digest()
    return torch.Generator(device='cpu').manual_seed(int.from_bytes(digest[:8],'little')&((1<<63)-1))


def common_trunk():
    result=ResidualBottleneckMLP(768,1024,35,num_layers=3)
    result.up[1]=nn.SiLU()
    # Native Linear's Kaiming-uniform/ordinary uniform-bias policy, pinned to
    # named CPU streams rather than an unrecorded global construction cursor.
    with torch.no_grad():
        for name,module in result.named_modules():
            if isinstance(module,nn.Linear):
                nn.init.kaiming_uniform_(module.weight,a=math.sqrt(5),generator=named_generator('trunk/'+name+'/weight'))
                module.bias.uniform_(-1/math.sqrt(module.in_features),1/math.sqrt(module.in_features),generator=named_generator('trunk/'+name+'/bias'))
    return result


class CommonInput(nn.Module):
    def __init__(self,trunk,prototypes,temperatures):
        super().__init__()
        if prototypes.dtype!=torch.float32 or prototypes.shape!=(128,768) or temperatures.dtype!=torch.float32 or temperatures.shape!=(3,):
            raise ValueError('Exact FP32 frozen source assets required')
        if not bool(torch.isfinite(prototypes).all()) or not bool(torch.isfinite(temperatures).all()) or not bool((temperatures>0).all()):
            raise ValueError('Invalid frozen source assets')
        self.trunk=trunk;self.register_buffer('prototypes',prototypes.detach().clone());self.register_buffer('temperatures',temperatures.detach().clone())

    def forward(self,x,beta):
        warm=radial_conversion(self.trunk(x),8.)
        distances=source_distances(x,self.prototypes)
        delta,weights=source_features(distances,beta,self.temperatures)
        return warm,delta,weights


def effective_beta(raw):
    finite(raw,'raw beta')
    return .5+1.5*torch.sigmoid(raw)


class LearnedField(nn.Module):
    def __init__(self,common,raw_locations):
        super().__init__();self.common=common
        if raw_locations.dtype!=torch.float32 or raw_locations.shape!=(128,35):raise ValueError('Exact initialized raw field locations required')
        self.raw_locations=nn.Parameter(raw_locations.detach().clone())
        self.raw_beta=nn.Parameter(torch.tensor(-math.log(2.),dtype=torch.float32))
        self.raw_steps=nn.Parameter(torch.zeros(6,dtype=torch.float32))

    def effective(self):
        finite(self.raw_steps,'raw field steps')
        return radial_conversion(self.raw_locations,3.9),effective_beta(self.raw_beta),.5+.5*torch.sigmoid(self.raw_steps)

    def forward(self,x,*,intervention='ordinary',energies=False):
        locations,beta,steps=self.effective();warm,delta,weights=self.common(x,beta)
        state,path,energy=field_path(warm,locations,delta,weights,steps,intervention=intervention,energies=energies)
        return state,dict(path=path,energies=energy,warm=warm,delta=delta,weights=weights,
                          locations=locations,beta=beta,steps=steps)

    def export_effective(self):
        # Exact conversion graph shared with forward; loaded tensors are never
        # reconstructed from raw sigmoid/norm parameters at inference.
        locations,beta,steps=self.effective()
        return EffectiveField(copy.deepcopy(self.common),locations,beta,steps)


class EffectiveField(nn.Module):
    def __init__(self,common,locations,beta,steps):
        super().__init__();self.common=common
        for name,value in [('locations',locations),('beta',beta),('steps',steps)]:self.register_buffer(name,value.detach().clone())
        self.requires_grad_(False);self.eval()

    def forward(self,x,*,intervention='ordinary',energies=False):
        warm,delta,weights=self.common(x,self.beta)
        state,path,energy=field_path(warm,self.locations,delta,weights,self.steps,intervention=intervention,energies=energies)
        return state,dict(path=path,energies=energy,warm=warm,delta=delta,weights=weights,
                          locations=self.locations,beta=self.beta,steps=self.steps)


class StaticDecoder(nn.Module):
    def __init__(self,common):
        super().__init__();self.common=common
        self.raw_beta=nn.Parameter(torch.tensor(-math.log(2.),dtype=torch.float32))
        self.first=nn.Linear(371,64);self.output=nn.Linear(64,35)
        with torch.no_grad():
            nn.init.xavier_uniform_(self.first.weight,generator=named_generator('static/first/weight'))
            self.first.bias.zero_();self.output.weight.zero_();self.output.bias.zero_()

    def forward(self,x):
        return static_state(self.common,self.first,self.output,x,effective_beta(self.raw_beta))

    def export_effective(self):
        return EffectiveStatic(copy.deepcopy(self.common),copy.deepcopy(self.first),
                               copy.deepcopy(self.output),effective_beta(self.raw_beta))


def static_state(common,first,output,x,beta):
    """Identical decoder graph for raw training and effective serving state."""
    warm,delta,weights=common(x,beta)
    features=torch.cat((warm,delta,*weights),dim=1)
    raw=finite(warm+output(F.silu(first(features))),'static pre-projection')
    return ball8(raw),dict(warm=warm,delta=delta,weights=weights)


class EffectiveStatic(nn.Module):
    def __init__(self,common,first,output,beta):
        super().__init__();self.common=common;self.first=first;self.output=output
        self.register_buffer('beta',beta.detach().clone())
        self.requires_grad_(False);self.eval()

    def forward(self,x):
        return static_state(self.common,self.first,self.output,x,self.beta)


def initial_pair(prototypes,temperatures):
    if prototypes.device.type!='cpu' or temperatures.device.type!='cpu':raise ValueError('Initialize the common artifact on CPU')
    common=CommonInput(common_trunk(),prototypes,temperatures)
    with torch.no_grad():
        initial=radial_conversion(common.trunk(prototypes),8.)
        squared=norm_squared64(initial)
        scale=3.5/torch.sqrt(squared.clamp_min(3.5**2))
        desired=initial.double()*scale[:,None]
        denominator=torch.sqrt(3.9**2-norm_squared64(desired))
        raw=(3.9*desired/denominator[:,None]).float()
    return LearnedField(common,raw),StaticDecoder(copy.deepcopy(common))


def pair_loss(states,left,right,targets):
    if states.dtype!=torch.float32 or states.ndim!=2 or states.shape[1]!=35:raise ValueError('FP32 normalized35D states required')
    if targets.shape!=(16384,) or targets.dtype!=torch.float32 or not bool(torch.isfinite(targets).all()) or not bool(((targets>=0)&(targets<=1)).all()):
        raise ValueError('Full16384-event original soft targets required')
    if not bool((targets[1638:]==0).all()):raise ValueError('Negative events follow1638 positives and have zero targets')
    for positions in (left,right):
        if positions.shape!=targets.shape or positions.dtype not in (torch.int32,torch.int64) or bool(((positions<0)|(positions>=len(states))).any()):
            raise ValueError('Invalid event endpoints or multiplicities')
    difference=states[left]-states[right]
    terms=[]
    for part in (difference[:,32:],difference[:,:32]):
        squared=finite(ordered_sum(part*part),'pair squared distance')
        epsilon=squared.new_tensor(1e-6)
        value=torch.log1p(squared)-targets*torch.log(1.-epsilon)-(1.-targets)*torch.log(squared+epsilon)
        finite(value,'soft-target pair loss')
        terms.append(value[:1638].mean()+(.5**.75)*value[1638:].mean())
    return finite(terms[0]+.1*terms[1],'display plus hidden objective')


def optimizer(model):
    return torch.optim.AdamW(model.parameters(),lr=.001,betas=(.9,.999),eps=1e-8,weight_decay=.01,foreach=False,fused=False)


def learning_rate(successful_updates):
    if type(successful_updates) is not int or not 0<=successful_updates<650874:raise ValueError('Successful-update cursor outside common schedule')
    return .001*.5*(1+math.cos(math.pi*successful_updates/650874))
