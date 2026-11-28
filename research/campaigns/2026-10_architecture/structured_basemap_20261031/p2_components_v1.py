"""UNADMITTED P2 R2 full-input attention/gated roots and three local heads.

No corpus discovery, graph creation, fitting or CLI. These modules implement
the selected R2 comparison; event replay, serving qualification, role bindings,
calibration, frames and complete-path measured admission remain prerequisites.
"""
from __future__ import annotations

import copy
import hashlib
import math

import torch
from torch import nn
from torch.nn import functional as F


def generator(seed,tag):
    """Prospective named initializer: SHA256 tag, LE seed, first63 bits."""
    payload=b'P2-R2-initializer-v1\0'+int(seed).to_bytes(8,'little')+tag.encode('utf-8')
    value=int.from_bytes(hashlib.sha256(payload).digest()[:8],'little')&((1<<63)-1)
    return torch.Generator(device='cpu').manual_seed(value)


def initialize_affines(module,tag):
    with torch.no_grad():
        for name,layer in module.named_modules():
            if isinstance(layer,nn.Linear):
                if layer.weight.device.type!='cpu':raise ValueError('Named initialization must run on CPU')
                nn.init.xavier_uniform_(layer.weight,generator=generator(2026103021,tag+'/'+name+'/weight'))
                if layer.bias is not None:layer.bias.zero_()
            elif isinstance(layer,nn.LayerNorm):
                layer.weight.fill_(1.);layer.bias.zero_()


def finite(value,label):
    if not bool(torch.isfinite(value).all()):raise FloatingPointError('Nonfinite P2 '+label)
    return value


def hadamard1024(value):
    if value.shape[-1]!=1024:raise ValueError('Expected the registered 1024-wide bank')
    shape=value.shape
    for width in (1,2,4,8,16,32,64,128,256,512):
        paired=value.reshape(*shape[:-1],-1,2,width)
        left,right=paired[...,0,:],paired[...,1,:]
        value=torch.cat((left+right,left-right),dim=-1).reshape(shape)
    return value/32.


class FullInputBank(nn.Module):
    def __init__(self):
        super().__init__()
        self.extra=nn.Linear(768,256,bias=False)
        self.offset=nn.Parameter(torch.empty(16,64))
        # Persist the exact compact descriptor. Expanded signs and index casts
        # are transient runtime allocations and must be counted in the pilot.
        bits=torch.randint(0,2,(128,8),generator=generator(2026103024,'Q/signs'))
        packed=(bits*(1<<torch.arange(8))).sum(dim=1).to(torch.uint8)
        permutation=torch.randperm(1024,generator=generator(2026103024,'Q/permutation')).to(torch.uint16)
        self.register_buffer('packed_signs',packed)
        self.register_buffer('permutation',permutation)
        with torch.no_grad():
            self.extra.weight.zero_()
            self.offset.normal_(0,.02,generator=generator(2026103021,'common/bank/offset'))

    def signs(self):
        shifts=torch.arange(8,device=self.packed_signs.device)
        return 1.-2.*((self.packed_signs[:,None].long()>>shifts)&1).reshape(1024).float()

    def forward(self,x):
        if x.dtype!=torch.float32 or x.ndim!=2 or x.shape[1]!=768:
            raise ValueError('P2 expects canonical FP32 rows without repeated preprocessing')
        finite(x,'canonical input')
        augmented=torch.cat((x,self.extra(x)),dim=1)
        mixed=hadamard1024(augmented*self.signs()).index_select(1,self.permutation.long())
        return finite(mixed.reshape(-1,16,64)+self.offset,'raw bank')

    def inverse_input(self,raw_bank):
        """Algebra witness only; never an alternate serving/preprocessing path."""
        value=(raw_bank-self.offset).reshape(-1,1024)
        value=value.index_select(1,torch.argsort(self.permutation.long()))
        return (hadamard1024(value)*self.signs())[:,:768]


def attention(query,key,value):
    """Records remain the batch axis. Exactly two feature heads of width32."""
    batch,nquery,width=query.shape
    if width!=64 or key.shape[0]!=batch or value.shape!=key.shape or key.shape[2]!=64:
        raise ValueError('P2 attention axes do not match the registered feature bank')
    q=query.reshape(batch,nquery,2,32).transpose(1,2)
    k=key.reshape(batch,-1,2,32).transpose(1,2)
    v=value.reshape(batch,-1,2,32).transpose(1,2)
    logits=finite((q@k.transpose(-1,-2))/math.sqrt(32.),'attention logits')
    weights=torch.softmax(logits-logits.amax(dim=-1,keepdim=True),dim=-1)
    result=(weights@v).transpose(1,2).reshape(batch,nquery,64)
    return finite(result,'attention result')


class AttentionBlock(nn.Module):
    def __init__(self,index):
        super().__init__()
        self.attention_norm=nn.LayerNorm(64,eps=1e-5)
        self.query=nn.Linear(64,64);self.key=nn.Linear(64,64);self.value=nn.Linear(64,64);self.output=nn.Linear(64,64)
        self.ffn_norm=nn.LayerNorm(64,eps=1e-5);self.ffn_first=nn.Linear(64,128);self.ffn_last=nn.Linear(128,64)
        initialize_affines(self,'attention/block-'+str(index))
        with torch.no_grad():self.output.weight.zero_();self.ffn_last.weight.zero_()

    def forward(self,bank):
        normalized=self.attention_norm(bank)
        value=bank+self.output(attention(self.query(normalized),self.key(normalized),self.value(normalized)))
        return finite(value+self.ffn_last(F.silu(self.ffn_first(self.ffn_norm(value)))),'attention residual')


class GatedBlock(nn.Module):
    def __init__(self,index):
        super().__init__()
        self.input_norm=nn.LayerNorm(64,eps=1e-5)
        self.expansion=nn.Linear(64,336);self.gate_norm=nn.LayerNorm(168,eps=1e-5)
        self.spatial=nn.Linear(16,16);self.output=nn.Linear(168,64)
        initialize_affines(self,'gated/block-'+str(index))
        with torch.no_grad():
            self.spatial.weight.normal_(0,.001,generator=generator(2026103021,'gated/block-'+str(index)+'/spatial'))
            self.spatial.bias.fill_(1.);self.output.weight.zero_()

    def forward(self,bank):
        u,v=F.silu(self.expansion(self.input_norm(bank))).split(168,dim=-1)
        gate=self.spatial(self.gate_norm(v).transpose(1,2)).transpose(1,2)
        return finite(bank+self.output(u*gate),'gated residual')


class FullInputRoot(nn.Module):
    def __init__(self,kind):
        super().__init__()
        if kind not in ('A','G'):raise ValueError('The selected root roster contains only A and G')
        self.kind=kind;self.bank=FullInputBank()
        block=AttentionBlock if kind=='A' else GatedBlock
        self.blocks=nn.ModuleList([block(index) for index in range(4)])
        self.code=nn.Linear(1024,32)
        self.overview=nn.Sequential(nn.Linear(32,128),nn.SiLU(),nn.Linear(128,3))
        initialize_affines(self.code,'common/code');initialize_affines(self.overview,'common/overview')

    def forward(self,x):
        raw=self.bank(x);mixed=raw
        for block in self.blocks:mixed=block(mixed)
        code=finite(self.code(mixed.flatten(1)),'root code')
        overview=finite(self.overview(code),'root coordinates')
        return overview,code,raw,mixed


def root_pair():
    attention_root=FullInputRoot('A');gated_root=FullInputRoot('G')
    # Actual tensor copies make the common producer explicit, independently
    # of whether matching named seeds would reconstruct the same bytes.
    gated_root.bank=copy.deepcopy(attention_root.bank)
    gated_root.code=copy.deepcopy(attention_root.code)
    gated_root.overview=copy.deepcopy(attention_root.overview)
    return attention_root,gated_root


def chart_embedding():
    result=nn.Embedding(16,16)
    with torch.no_grad():result.weight.normal_(0,.02,generator=generator(2026103021,'local/common/chart-embedding'))
    return result


def validate_local(code,raw,mixed,chart):
    if code.dtype!=torch.float32 or code.ndim!=2 or code.shape[1]!=32:
        raise ValueError('P2 local head requires the frozen FP32 root code')
    if raw.shape!=(len(code),16,64) or mixed.shape!=raw.shape or raw.dtype!=torch.float32 or mixed.dtype!=torch.float32:
        raise ValueError('P2 local head requires both raw and mixed banks')
    if chart.shape!=(len(code),) or chart.dtype not in (torch.int32,torch.int64) or bool(((chart<0)|(chart>=16)).any()):
        raise ValueError('One valid requested chart per point is required')
    finite(code,'local code');finite(raw,'local raw bank');finite(mixed,'local mixed bank')
    # Membership/eligibility is enforced by the immutable routing wrapper;
    # this primitive must never be exposed as an unconditional chart API.


class AttentionLocal(nn.Module):
    def __init__(self,delta):
        super().__init__()
        if delta not in (0,1):raise ValueError('Only full and p-only access heads are registered')
        self.delta=int(delta);self.charts=chart_embedding()
        self.offset=nn.Parameter(torch.empty(16,128))
        self.query_input=nn.Linear(48,64);self.query_norm=nn.LayerNorm(64,eps=1e-5);self.bank_norm=nn.LayerNorm(128,eps=1e-5)
        self.query=nn.Linear(64,64);self.key=nn.Linear(128,64);self.value=nn.Linear(128,64);self.output=nn.Linear(64,64)
        self.ffn_norm=nn.LayerNorm(64,eps=1e-5);self.ffn_first=nn.Linear(64,128);self.ffn_last=nn.Linear(128,64)
        self.coordinates=nn.Linear(64,3)
        initialize_affines(self,'local/attention')
        with torch.no_grad():self.offset.normal_(0,.02,generator=generator(2026103021,'local/attention/offset'))

    def forward(self,code,raw,mixed,chart):
        validate_local(code,raw,mixed,chart)
        q=self.query_input(torch.cat((code,self.charts(chart)),dim=1))[:,None,:]
        bank=self.delta*torch.cat((raw,mixed),dim=-1)+code.repeat(1,4)[:,None,:]+self.offset
        # Keys normalize the bank; values explicitly retain the raw bank.
        read=attention(self.query(self.query_norm(q)),self.key(self.bank_norm(bank)),self.value(bank))
        hidden=q+self.output(read)
        hidden=hidden+self.ffn_last(F.silu(self.ffn_first(self.ffn_norm(hidden))))
        return finite(self.coordinates(hidden[:,0,:]),'local attention coordinates')


class GatedLocal(nn.Module):
    def __init__(self):
        super().__init__()
        self.charts=chart_embedding();self.controller=nn.Linear(48,19)
        self.gate_output=nn.Linear(19,2048);self.value_output=nn.Linear(2048,3);self.code_skip=nn.Linear(32,3)
        initialize_affines(self,'local/gated')
        with torch.no_grad():self.gate_output.weight.zero_();self.gate_output.bias.zero_()

    def forward(self,code,raw,mixed,chart):
        validate_local(code,raw,mixed,chart)
        control=F.silu(self.controller(torch.cat((code,self.charts(chart)),dim=1)))
        gate=1+self.gate_output(control)
        values=torch.cat((raw,mixed),dim=-1).flatten(1)
        return finite(self.value_output(gate*values)+self.code_skip(code),'local gated coordinates')


def local_roster():
    full=AttentionLocal(1);bottleneck=copy.deepcopy(full);bottleneck.delta=0
    gated=GatedLocal();gated.charts=copy.deepcopy(full.charts)
    return full,bottleneck,gated


def optimizer(model):
    decay_ids={id(layer.weight) for layer in model.modules() if isinstance(layer,nn.Linear)}
    decay=[];no_decay=[];mask={}
    for name,parameter in model.named_parameters():
        selected=id(parameter) in decay_ids
        (decay if selected else no_decay).append(parameter);mask[name]=1e-4 if selected else 0.
    result=torch.optim.AdamW([dict(params=decay,weight_decay=1e-4),dict(params=no_decay,weight_decay=0.)],
                            lr=1e-3,betas=(.9,.999),eps=1e-8,foreach=False,fused=False)
    return result,mask


def learning_rate(committed_updates,stage):
    if type(committed_updates) is not int:raise ValueError('Integer successful-update cursor required')
    if stage=='root':warmup,horizon=4096,650874
    elif stage=='local':warmup,horizon=1024,65536
    else:raise ValueError('Unknown P2 stage')
    u=committed_updates
    if not 0<=u<horizon:raise ValueError('Successful-update cursor outside the fixed schedule')
    if u<warmup:return .001*(u+1)/warmup
    return 1e-5+(.001-1e-5)*.5*(1+math.cos(math.pi*(u-warmup)/(horizon-warmup)))


def pair_bce(coordinates,left,right,labels):
    if coordinates.dtype!=torch.float32 or coordinates.ndim!=2 or not coordinates.shape[1]:
        raise ValueError('FP32 pair coordinates required')
    if labels.dtype!=torch.float32 or labels.ndim!=1 or not len(labels) or not bool(((labels==0)|(labels==1)).all()):
        raise ValueError('Original nonempty binary event labels required')
    for positions in (left,right):
        if positions.shape!=labels.shape or positions.dtype not in (torch.int32,torch.int64) or bool(((positions<0)|(positions>=len(coordinates))).any()):
            raise ValueError('Integer nonnegative event endpoints required')
    squared=finite((coordinates[left]-coordinates[right]).square().sum(dim=1),'squared pair distance')
    probability=finite((1/(1+squared)).clamp(1e-7,1-1e-7),'pair probability')
    return finite(F.binary_cross_entropy(probability,labels,reduction='none'),'event BCE')


def event_losses(overview,code,left,right,labels,stage):
    """Unreduced events: each accumulation slice divides by16384 in runner."""
    display=pair_bce(overview,left,right,labels)
    if stage=='root':return finite(display+.25*pair_bce(code,left,right,labels),'joint event objective')
    if stage=='local':return display
    raise ValueError('Unknown P2 objective stage')
