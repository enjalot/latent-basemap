"""UNADMITTED M3 O6/A2/M256 private-slot architecture and exact finite adjoint.

The finite adjoint differentiates six explicit steps, never an equilibrium.
Edge accumulation uses a fixed signed incidence matmul; its measured costs,
determinism and parity need qualification against the scalar reference. It is
not claimed to have the scalar-loop FLOP count in the design estimate.
"""
from __future__ import annotations

from contextlib import contextmanager
import copy
import hashlib
import math

import torch
from torch import nn
from torch.nn import functional as F
from torch.autograd.function import once_differentiable

from .p4_components_v1 import radial_probability


_checks=None

@contextmanager
def batch_checks():
    global _checks
    if _checks is not None:raise RuntimeError('Nested M3 validity scope')
    _checks=[]
    try:
        yield
        groups={}
        for value,label in _checks:groups.setdefault(str(value.device),[]).append((value,label))
        for values in groups.values():
            flags=torch.stack([v for v,_ in values])
            if not bool(flags.all()):raise FloatingPointError('M3 nonfinite: '+','.join(label for flag,(_,label) in zip(flags.cpu().tolist(),values) if not flag))
    finally:_checks=None

def finite(value,label):
    good=torch.isfinite(value).all()
    if _checks is None:
        if not bool(good):raise FloatingPointError('Nonfinite M3 '+label)
    else:_checks.append((good.detach(),label))
    return value


def generator(name):
    seed=int.from_bytes(hashlib.sha256(('M3-R2-v1|42|'+name).encode()).digest()[:8],'little')%((1<<63)-1)
    return torch.Generator(device='cpu').manual_seed(seed)


def linear(inputs,outputs,name,*,trunk=False,gain=1.):
    layer=nn.Linear(inputs,outputs)
    bound=1/math.sqrt(inputs) if trunk else gain*math.sqrt(6/(inputs+outputs))
    with torch.no_grad():
        layer.weight.uniform_(-bound,bound,generator=generator(name+'.weight'))
        if trunk:layer.bias.uniform_(-bound,bound,generator=generator(name+'.bias'))
        else:layer.bias.zero_()
    return layer


class Trunk(nn.Module):
    def __init__(self):
        super().__init__()
        self.proj_in=linear(768,1024,'trunk.proj_in',trunk=True)
        self.down=linear(1024,768,'trunk.down',trunk=True)
        self.blocks=nn.ModuleList([linear(768,768,f'trunk.blocks.{i}',trunk=True) for i in range(2)])
        self.up=linear(768,1024,'trunk.up',trunk=True)

    def forward(self,x):
        h=F.relu(finite(self.proj_in(x),'trunk projection'))
        h=F.relu(finite(self.down(h),'trunk down'))
        for layer in self.blocks:h=finite(h+F.relu(finite(layer(h),'trunk block')),'trunk residual')
        return F.relu(finite(self.up(h),'trunk up'))


def topology():
    endpoints=torch.tensor([(i,j) for i in range(32) for j in range(i+1,32)],dtype=torch.int64)
    incidence=torch.zeros((496,32),dtype=torch.float32)
    row=torch.arange(496);incidence[row,endpoints[:,0]]=1.;incidence[row,endpoints[:,1]]=-1.
    return endpoints[:,0].contiguous(),endpoints[:,1].contiguous(),incidence


def edge_sum(flux,incidence):
    return torch.matmul(flux.transpose(1,2),incidence).transpose(1,2)


def radial_edges(z,left,right):
    difference=z[:,left]-z[:,right]
    norm2=finite(difference.square().sum(dim=2),'edge squared norm')
    radial=torch.rsqrt(1+norm2/4.)
    return difference,radial


def operator_step(z,forcing,g,left,right,incidence):
    difference,radial=radial_edges(z,left,right)
    flux=(g/48.)[:,:,None]*radial[:,:,None]*difference
    return finite((2*z+forcing)/3.-edge_sum(flux,incidence),'operator state')


class FiniteOperator(torch.autograd.Function):
    @staticmethod
    def forward(ctx,forcing,g,left,right,incidence,steps):
        if forcing.ndim!=3 or forcing.shape[1:]!=(32,16) or forcing.dtype not in (torch.float32,torch.float64):raise ValueError('Private32x16 field required')
        if g.shape!=(len(forcing),496) or g.dtype!=forcing.dtype or incidence.dtype!=forcing.dtype:raise ValueError('Compatible per-point gates/topology required')
        if type(steps) is not int or not 0<=steps<=64:raise ValueError('Fixed finite diagnostic step count required')
        finite(forcing,'forcing');finite(g,'conductance')
        if bool(((g<.05)|(g>1.)).any()):raise ValueError('Conductance outside the registered finite range')
        states=torch.empty((steps+1,*forcing.shape),dtype=forcing.dtype,device=forcing.device);states[0]=forcing
        with torch.autocast(device_type=forcing.device.type,enabled=False):
            for start in range(0,len(forcing),2048):
                stop=min(start+2048,len(forcing))
                for step in range(steps):states[step+1,start:stop]=operator_step(states[step,start:stop],forcing[start:stop],g[start:stop],left,right,incidence)
        ctx.save_for_backward(states,g,left,right,incidence);ctx.steps=steps
        return states[-1]

    @staticmethod
    @once_differentiable
    def backward(ctx,incoming):
        states,g,left,right,incidence=ctx.saved_tensors
        force_grad=torch.empty_like(incoming);gate_grad=torch.empty_like(g)
        with torch.autocast(device_type=incoming.device.type,enabled=False):
            for start in range(0,len(incoming),2048):
                stop=min(start+2048,len(incoming));adjoint=finite(incoming[start:stop],'incoming adjoint')
                df=torch.zeros_like(adjoint);dg=torch.zeros_like(g[start:stop])
                for step in range(ctx.steps-1,-1,-1):
                    s,radial=radial_edges(states[step,start:stop],left,right)
                    edge_v=adjoint[:,left]-adjoint[:,right]
                    cross=finite((s*edge_v).sum(dim=2),'cross-channel adjoint product')
                    jv=radial[:,:,None]*edge_v-(radial.pow(3)/4.)[:,:,None]*s*cross[:,:,None]
                    df=df+adjoint/3.
                    dg=dg-(radial*cross)/48.
                    adjoint=finite((2.*adjoint)/3.-edge_sum((g[start:stop]/48.)[:,:,None]*jv,incidence),'state adjoint')
                force_grad[start:stop]=finite(df+adjoint,'forcing gradient')
                gate_grad[start:stop]=finite(dg,'gate gradient')
        return force_grad,gate_grad,None,None,None,None


class PopulationLayerNorm(nn.Module):
    def __init__(self):
        super().__init__();self.weight=nn.Parameter(torch.ones(16));self.bias=nn.Parameter(torch.zeros(16))

    def forward(self,z):
        centered=z-z.mean(dim=-1,keepdim=True)
        variance=finite(centered.square().mean(dim=-1,keepdim=True),'attention variance')
        return finite(centered*torch.rsqrt(variance+1e-5)*self.weight+self.bias,'attention normalization')


class AttentionBlock(nn.Module):
    def __init__(self,index):
        super().__init__();prefix=f'mixer.blocks.{index}'
        self.ln1=PopulationLayerNorm();self.ln2=PopulationLayerNorm()
        self.q=linear(16,16,prefix+'.q');self.k=linear(16,16,prefix+'.k');self.v=linear(16,16,prefix+'.v');self.out=linear(16,16,prefix+'.out')
        self.ffn_in=linear(16,64,prefix+'.ffn_in');self.ffn_out=linear(64,16,prefix+'.ffn_out')

    def forward(self,z,gate_logs):
        norm=self.ln1(z);heads=[]
        for layer in (self.q,self.k,self.v):heads.append(finite(layer(norm),'attention projection').reshape(len(z),32,2,8).transpose(1,2))
        q,k,v=heads
        logits=finite(torch.matmul(q,k.transpose(-2,-1))/math.sqrt(8)+gate_logs[:,None],'attention logits')
        centered=logits-logits.amax(dim=-1,keepdim=True);exp=torch.exp(centered)
        probabilities=exp/exp.sum(dim=-1,keepdim=True)
        mixed=torch.matmul(probabilities,v).transpose(1,2).reshape(len(z),32,16)
        y=finite(z+self.out(mixed),'attention residual')
        hidden=F.silu(finite(self.ffn_in(self.ln2(y)),'attention FFN input'))
        return finite(y+self.ffn_out(hidden),'attention FFN residual')


class AttentionMixer(nn.Module):
    def __init__(self):
        super().__init__();self.blocks=nn.ModuleList([AttentionBlock(i) for i in range(2)])

    def forward(self,forcing,g,left,right):
        gate_logs=torch.zeros((len(forcing),32,32),device=forcing.device,dtype=forcing.dtype)
        values=torch.log(g);gate_logs[:,left,right]=values;gate_logs[:,right,left]=values
        z=forcing
        for block in self.blocks:z=block(z,gate_logs)
        return z


class StaticMixer(nn.Module):
    def __init__(self):
        super().__init__();self.input=linear(1008,256,'mixer.in');self.output=linear(256,512,'mixer.out')

    def forward(self,forcing,g):
        joined=torch.cat((forcing.flatten(1),g),dim=1)
        hidden=F.silu(finite(self.input(joined),'static mixer hidden'))
        return finite(forcing+self.output(hidden).reshape_as(forcing),'static mixer output')


class Common(nn.Module):
    def __init__(self):
        super().__init__();self.trunk=Trunk()
        self.forcing=linear(1024,512,'forcing',gain=.5);self.query=linear(1024,32,'query',gain=.5)
        self.skip=linear(768,64,'skip');self.decoder=nn.Sequential(linear(608,128,'decoder.0'),nn.SiLU(),linear(128,3,'decoder.2'))
        keys=torch.empty((32,32),dtype=torch.float32).normal_(generator=generator('raw_keys'))
        keys=keys/torch.linalg.vector_norm(keys,dim=1,keepdim=True).clamp_min(1e-6)
        self.raw_keys=nn.Parameter(keys);self.raw_edges=nn.Parameter(torch.zeros(496,dtype=torch.float32))

    def features(self,x,*,trunk_amp):
        if x.dtype!=torch.float32 or x.ndim!=2 or x.shape[1]!=768:raise ValueError('Canonical normalized FP32 source vectors required')
        finite(x,'source input')
        rounded=finite(x.to(torch.float16).to(torch.float32),'neural-boundary roundtrip')
        with torch.autocast(device_type=x.device.type,dtype=torch.float16,enabled=trunk_amp):h=self.trunk(rounded)
        with torch.autocast(device_type=x.device.type,enabled=False):
            h=finite(h.to(torch.float32),'trunk features32')
            forcing=torch.tanh(finite(self.forcing(h),'forcing projection')).reshape(-1,32,16)
            q=torch.tanh(finite(self.query(h),'query projection'))
            v=finite(self.skip(rounded),'raw source bypass')
        return forcing,q,v

    def gates(self,q,left,right):
        key_norm=finite(torch.linalg.vector_norm(self.raw_keys,dim=1,keepdim=True),'key norm')
        keys=finite(self.raw_keys/key_norm.clamp_min(1e-6),'normalized keys')
        a=torch.tanh(finite(torch.matmul(q,keys.T),'key response'))
        theta=2*torch.tanh(finite(self.raw_edges,'raw edge biases'))
        logits=finite(theta+a[:,left]*a[:,right],'conductance logits')
        return finite(.05+.95*torch.sigmoid(logits),'conductance')


class PrivateMemoryMap(nn.Module):
    def __init__(self,kind):
        super().__init__()
        if kind not in ('O6','A2','M256'):raise ValueError('One of the three mandatory M3 architectures required')
        self.kind=kind;self.common=Common()
        if kind=='A2':self.mixer=AttentionMixer()
        elif kind=='M256':self.mixer=StaticMixer()
        left,right,incidence=topology()
        for name,value in dict(left=left,right=right,incidence=incidence).items():self.register_buffer(name,value)

    def forward(self,x,*,trunk_amp=False,operator_steps=6,return_internal=False):
        forcing,q,v=self.common.features(x,trunk_amp=trunk_amp)
        with torch.autocast(device_type=x.device.type,enabled=False):
            g=self.common.gates(q,self.left,self.right)
            if self.kind=='O6':z=FiniteOperator.apply(forcing,g,self.left,self.right,self.incidence,operator_steps)
            elif self.kind=='A2':
                if operator_steps!=6:raise ValueError('Step interventions apply only to O6')
                z=self.mixer(forcing,g,self.left,self.right)
            else:
                if operator_steps!=6:raise ValueError('Step interventions apply only to O6')
                z=self.mixer(forcing,g)
            joined=torch.cat((z.flatten(1),q,v),dim=1)
            hidden=F.silu(finite(self.common.decoder[0](joined),'decoder hidden'))
            coordinates=finite(self.common.decoder[2](hidden),'3D coordinates')
        if return_internal:return coordinates,dict(forcing=forcing,query=q,bypass=v,gates=g,final=z)
        return coordinates


def matched_models():
    models={name:PrivateMemoryMap(name) for name in ('O6','A2','M256')}
    for name in ('A2','M256'):models[name].common=copy.deepcopy(models['O6'].common)
    return models


def objective(left,right,positive_kind):
    if left.dtype!=torch.float32 or right.dtype!=torch.float32 or left.shape!=right.shape or left.ndim!=2 or left.shape[1]!=3:
        raise ValueError('Original FP32 pair endpoint occurrences required')
    if positive_kind.dtype!=torch.bool or positive_kind.shape!=(len(left),):raise ValueError('Explicit event roles required')
    positives=int(positive_kind.sum());negatives=len(left)-positives
    if not 1<=positives<=1638 or negatives!=14746:raise ValueError('Registered graph-pass tail and fixed negative count required')
    finite(left,'loss left');finite(right,'loss right')
    with torch.autocast(device_type=left.device.type,enabled=False):
        q,_=radial_probability(left,right,length=1.)
        raw=F.binary_cross_entropy(q,positive_kind.to(torch.float32),reduction='none')
        losses=torch.where(positive_kind,raw,4*torch.tanh(raw/4))
        with torch.no_grad():
            endpoints=torch.cat((left.detach(),right.detach()),dim=0)
            center=endpoints.mean(dim=0)
            radii=finite(torch.linalg.vector_norm(endpoints-center,dim=1),'occurrence radius')
            radius=torch.quantile(radii,.9,interpolation='linear')
            distances=finite(torch.linalg.vector_norm(left.detach()-right.detach(),dim=1),'fog pair distance')
            fog=(~positive_kind)&(distances>=.1*radius)&(distances<=.4*radius)
            weights=torch.where(positive_kind,torch.ones_like(raw),torch.full_like(raw,.5**.75))+fog.to(torch.float32)
        value=finite((weights*losses).sum()/weights.sum(),'weighted BCE')
    return value,dict(radius=radius,fog_negative_count=fog.sum(),positive_count=positives,negative_count=negatives)


def optimizer(model):
    return torch.optim.AdamW(model.parameters(),lr=.001,betas=(.9,.999),eps=1e-8,weight_decay=.01,amsgrad=False,foreach=False,fused=False,capturable=False,differentiable=False)


def learning_rate(committed_updates):
    if type(committed_updates) is not int or not 0<=committed_updates<650874:raise ValueError('Invalid successful-update cursor')
    return .001*.5*(1+math.cos(math.pi*committed_updates/650874))
