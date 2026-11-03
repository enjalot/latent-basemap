"""UNADMITTED M2 compositional/untied/unconditioned chart heads and loss.

All heads share canonical parent features, selected named memberships and the
same immutable event stream. The untied head packs trainable prefix slots only;
missing suffix zeros are buffers/operations, never optimizer parameters.
"""
from __future__ import annotations

import copy
import hashlib
import math

import torch
from torch import nn
from torch.nn import functional as F

from .m2_router_v1 import finite,prefix_ids,validate_active
from .p4_components_v1 import radial_probability


def generator(tag):
    data=b'M2-R2-initializer-v1\0'+(42).to_bytes(8,'little')+tag.encode()
    return torch.Generator(device='cpu').manual_seed(int.from_bytes(hashlib.sha256(data).digest()[:8],'little')&((1<<63)-1))


def core(inputs,width,dimension,tag):
    result=nn.Sequential(nn.Linear(inputs,width),nn.SiLU(),nn.Linear(width,width),nn.SiLU(),nn.Linear(width,dimension))
    with torch.no_grad():
        for name,layer in result.named_modules():
            if isinstance(layer,nn.Linear):
                nn.init.kaiming_uniform_(layer.weight,a=math.sqrt(5),generator=generator(tag+'/'+name+'/weight'))
                layer.bias.uniform_(-1/math.sqrt(layer.in_features),1/math.sqrt(layer.in_features),generator=generator(tag+'/'+name+'/bias'))
        result[-1].weight.zero_();result[-1].bias.zero_()
    return result


class ChartHead(nn.Module):
    def __init__(self,dimension,active,*,kind):
        super().__init__()
        if dimension not in (2,3) or kind not in ('C','A','U'):raise ValueError('Registered M2 head required')
        validate_active(active);self.dimension=dimension;self.kind=kind
        self.register_buffer('active',active.detach().clone())
        if kind=='U':self.core=core(dimension+19,140,dimension,'U/core')
        else:self.core=core(dimension+43,128,dimension,'CA/core')
        if kind=='C':
            self.tokens=nn.Parameter(torch.empty((3,16,8),dtype=torch.float32))
            with torch.no_grad():self.tokens.normal_(0,.02,generator=generator('C/tokens'))
        elif kind=='A':
            ids=torch.nonzero(active,as_tuple=False).flatten();ids=ids[ids!=0]
            depths=torch.where(ids<17,1,torch.where(ids<273,2,3))
            lengths=8*depths
            offsets=torch.zeros(4369,dtype=torch.int64,device=active.device)
            if len(ids):offsets[ids]=torch.cumsum(lengths,dim=0)-lengths
            self.register_buffer('offsets',offsets)
            self.packed_context=nn.Parameter(torch.zeros(int(lengths.sum()),dtype=torch.float32,device=active.device))

    def context(self,codes,levels):
        paths=prefix_ids(codes);row=torch.arange(len(codes),device=codes.device)
        selected=paths[row,levels-1]
        if not bool(self.active[selected].all()):raise ValueError('Only supported selected nonroot charts have trained heads')
        slots=torch.arange(24,device=codes.device)[None,:]
        mask=slots<8*levels[:,None]
        if self.kind=='C':
            result=torch.cat([self.tokens[level,codes[:,level]] for level in range(3)],dim=1)
        elif self.kind=='A':
            if not len(self.packed_context):raise ValueError('The atomic registry has no active nonroot chart')
            indices=self.offsets[selected,None]+slots
            # Unselected suffix slots may pass the table end; clamp is used only
            # for their masked gather, never for an eligible prefix value.
            result=self.packed_context[indices.clamp_max(len(self.packed_context)-1)]
        else:return None
        return torch.where(mask,result,torch.zeros_like(result))

    def forward(self,h,yhat,root,codes,levels,sigma):
        if h.dtype!=torch.float32 or h.shape!=(len(h),16) or yhat.dtype!=torch.float32 or yhat.shape!=(len(h),self.dimension) or root.dtype!=torch.float32 or root.shape!=yhat.shape:
            raise ValueError('Canonical FP32 h16 and inherited overview coordinates required')
        if levels.shape!=(len(h),) or levels.dtype!=torch.int64 or bool(((levels<1)|(levels>3)).any()):raise ValueError('A supported level1..3 per record required')
        if codes.shape!=(len(h),3):raise ValueError('One frozen address per record required')
        if sigma.dtype!=torch.float32 or sigma.ndim or not bool(torch.isfinite(sigma)) or not bool(sigma>0):raise ValueError('Once-cast FP32 inherited scale required')
        for value,label in ((h,'h16'),(yhat,'normalized overview'),(root,'overview')):finite(value,label)
        context=self.context(codes,levels)
        level_bits=F.one_hot(levels-1,num_classes=3).to(torch.float32)
        pieces=(yhat,h,level_bits) if self.kind=='U' else (yhat,h,context,level_bits)
        with torch.autocast(device_type=h.device.type,enabled=False):
            residual=finite(self.core(torch.cat(pieces,dim=1)),'head residual')
            scaled=finite(sigma*residual,'scaled residual')
            return finite(root+scaled,'placed coordinates')


def paired_heads(active,dimension=2):
    c=ChartHead(dimension,active,kind='C');a=ChartHead(dimension,active,kind='A');u=ChartHead(dimension,active,kind='U')
    a.core=copy.deepcopy(c.core)
    with torch.no_grad():
        for prefix in torch.nonzero(active,as_tuple=False).flatten().tolist():
            if prefix==0:continue
            if prefix<17:codes=[prefix-1];depth=1
            elif prefix<273:code=prefix-17;codes=[code//16,code%16];depth=2
            else:code=prefix-273;codes=[code//256,(code//16)%16,code%16];depth=3
            values=torch.cat([c.tokens[level,codes[level]] for level in range(depth)])
            offset=int(a.offsets[prefix]);a.packed_context[offset:offset+8*depth].copy_(values)
    return dict(C=c,A=a,U=u)


def objective(left_y,right_y,left_root,right_root,positive_kind,rho):
    if left_y.shape!=right_y.shape or left_y.shape!=left_root.shape or left_y.shape!=right_root.shape or left_y.ndim!=2 or len(left_y)!=10240:
        raise ValueError('All1024 positive and9216 negative endpoint occurrences required')
    if positive_kind.dtype!=torch.bool or positive_kind.shape!=(10240,) or int(positive_kind.sum())!=1024:
        raise ValueError('Preserve the original positive/negative event roles')
    if rho.dtype!=torch.float32 or rho.shape!=(10240,) or not bool(torch.isfinite(rho).all()) or not bool((rho>0).all()):
        raise ValueError('Frozen per-event eligible-prefix movement scale required')
    for value in (left_y,right_y,left_root,right_root):
        if value.dtype!=torch.float32:raise ValueError('Native FP32 coordinate arithmetic required')
        finite(value,'objective endpoints')
    q,_=radial_probability(left_y,right_y,length=1.)
    targets=positive_kind.to(torch.float32)
    losses=F.binary_cross_entropy(q,targets,reduction='none')
    gamma=.5**.75;weights=torch.where(positive_kind,torch.ones_like(losses),torch.full_like(losses,gamma))
    pair=(weights*losses).sum()/(1024+9216*gamma)
    # All2B occurrences retain multiplicity; rho is shared by the two endpoints.
    rho2=finite(rho.square(),'squared movement scale')
    if not bool((rho2>0).all()):raise FloatingPointError('Underflowed M2 squared movement scale')
    denominator=finite(2*rho2,'endpoint movement denominator')
    left_move=finite((left_y-left_root).square().sum(dim=1),'left movement square')
    right_move=finite((right_y-right_root).square().sum(dim=1),'right movement square')
    total_move=finite(left_move+right_move,'sum of endpoint movements')
    move=finite(total_move/denominator,'scaled endpoint movements')
    movement=move.mean()
    return finite(pair+.01*movement,'objective'),dict(pair=pair,movement=movement)


def optimizer(model):
    return torch.optim.AdamW(model.parameters(),lr=1e-3,betas=(.9,.999),eps=1e-8,weight_decay=1e-4,foreach=False,fused=False)


def learning_rate(committed_updates):
    if type(committed_updates) is not int or not 0<=committed_updates<65536:raise ValueError('Invalid successful-update cursor')
    return 1e-5+(1e-3-1e-5)*.5*(1+math.cos(math.pi*committed_updates/65536))
