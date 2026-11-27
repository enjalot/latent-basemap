"""UNADMITTED M4 R2 common features, view banks, objectives and selectors.

Named views are complete coordinate functions. The input-only selector chooses
one whole view; it never picks a separate coordinate frame for each reference.
Source roles, fixed tree, event tapes, complete truth and admission are external
registered prerequisites. No corpus, training or selector labels are opened.
"""
from __future__ import annotations

import copy
import hashlib
import json
import math

import torch
from torch import nn
from torch.nn import functional as F

from basemap.pumap.parametric_umap.models.mlp import ResidualBottleneckMLP


def finite(value,label):
    if not bool(torch.isfinite(value).all()):raise FloatingPointError('Nonfinite M4 '+label)
    return value


def generator(tag):
    data=b'M4-R2-initializer-v1\0'+(2026103042).to_bytes(8,'little')+tag.encode()
    return torch.Generator(device='cpu').manual_seed(int.from_bytes(hashlib.sha256(data).digest()[:8],'little')&((1<<63)-1))


def initialize(module,prefix):
    with torch.no_grad():
        for name,layer in module.named_modules():
            if isinstance(layer,nn.Linear):
                if layer.weight.device.type!='cpu':raise ValueError('Persist initialization from CPU')
                nn.init.kaiming_uniform_(layer.weight,a=math.sqrt(5),generator=generator(prefix+'/'+name+'/weight'))
                bound=1/math.sqrt(layer.in_features)
                layer.bias.uniform_(-bound,bound,generator=generator(prefix+'/'+name+'/bias'))


def feature_body():
    result=ResidualBottleneckMLP(768,1024,64,num_layers=3)
    result.up[1]=nn.SiLU();initialize(result,'shared/h64')
    return result


def head(width,tag):
    result=nn.Sequential(nn.Linear(64,width),nn.SiLU(),nn.Linear(width,3))
    initialize(result,tag)
    return result


def validate_owners(owners,rows):
    if owners.shape!=(rows,) or owners.dtype not in (torch.int32,torch.int64) or bool(((owners<0)|(owners>=16)).any()):
        raise ValueError('One frozen owner ID in0..15 per row required')


class CoordinateBank(nn.Module):
    def __init__(self,kind):
        super().__init__()
        if kind not in ('bank','wide'):raise ValueError('M4 supports the three-view bank or width384 control')
        self.kind=kind;self.views=3 if kind=='bank' else 1;width=128 if kind=='bank' else 384
        self.owners=nn.ModuleList([nn.ModuleList([head(width,f'{kind}/owner-{owner}/view-{view}') for view in range(self.views)]) for owner in range(16)])

    def forward(self,features,owner_ids):
        if features.dtype!=torch.float32 or features.ndim!=2 or features.shape[1]!=64:raise ValueError('Frozen FP32 h64 features required')
        validate_owners(owner_ids,len(features));finite(features,'frozen features')
        result=torch.empty((len(features),self.views,3),device=features.device,dtype=torch.float32)
        for owner in range(16):
            indices=torch.nonzero(owner_ids==owner,as_tuple=False).flatten()
            if not len(indices):continue
            values=features[indices]
            for view in range(self.views):result[indices,view]=self.owners[owner][view](values)
        return finite(result,'bank coordinates')

    def selected(self,features,owner_ids,view_ids):
        if self.kind!='bank':raise ValueError('Only a three-view bank has a record-selected view')
        if features.dtype!=torch.float32 or features.shape!=(len(owner_ids),64):raise ValueError('Frozen FP32 h64 features required')
        validate_owners(owner_ids,len(features));finite(features,'frozen features')
        if view_ids.shape!=owner_ids.shape or view_ids.dtype not in (torch.int32,torch.int64) or bool(((view_ids<0)|(view_ids>=3)).any()):
            raise ValueError('One selected named view per query required')
        result=torch.empty((len(features),3),device=features.device,dtype=torch.float32)
        for owner in range(16):
            for view in range(3):
                indices=torch.nonzero((owner_ids==owner)&(view_ids==view),as_tuple=False).flatten()
                if len(indices):result[indices]=self.owners[owner][view](features[indices])
        return finite(result,'selected coordinates')


class UtilitySelector(nn.Module):
    def __init__(self,kind):
        super().__init__()
        if kind=='linear':self.layers=nn.Sequential(nn.Linear(80,3),nn.Sigmoid())
        elif kind=='mlp':self.layers=nn.Sequential(nn.Linear(80,64),nn.SiLU(),nn.Linear(64,3),nn.Sigmoid())
        else:raise ValueError('Only the mandatory linear and MLP selector are registered')
        self.kind=kind;initialize(self,'selector/'+kind)

    def forward(self,features,owners):
        if features.dtype!=torch.float32 or features.shape!=(len(owners),64):raise ValueError('Frozen FP32 h64 features required')
        validate_owners(owners,len(features));finite(features,'selector input')
        onehot=F.one_hot(owners.long(),num_classes=16).float()
        value=torch.cat((features,onehot),dim=1)
        for layer in list(self.layers)[:-1]:value=finite(layer(value),'selector affine/hidden state')
        return finite(self.layers[-1](value),'predicted utility')


def paired_selectors():
    linear=UtilitySelector('linear');mlp=UtilitySelector('mlp')
    return dict(I_linear=linear,D_linear=copy.deepcopy(linear),I_mlp=mlp,D_mlp=copy.deepcopy(mlp))


def optimizer(model,stage):
    if stage not in ('features','geometry','refinement','selector'):raise ValueError('Unknown M4 fit stage')
    return torch.optim.AdamW(model.parameters(),lr=1e-4 if stage=='features' else 1e-3,
                             betas=(.9,.999),eps=1e-8,weight_decay=0.,foreach=False,fused=False)


def learning_rate(committed_updates,stage):
    if stage in ('features','geometry'):horizon=32768
    elif stage in ('refinement','selector'):horizon=4096
    else:raise ValueError('Unknown M4 fit stage')
    if type(committed_updates) is not int or not 0<=committed_updates<horizon:raise ValueError('Invalid successful-update cursor')
    peak=1e-4 if stage=='features' else 1e-3;warmup=min(512,horizon//8)
    if committed_updates<warmup:return peak*(committed_updates+1)/warmup
    return peak*(.1+.9*.5*(1+math.cos(math.pi*(committed_updates-warmup)/(horizon-warmup))))


NUMERICAL_CONFIGURATION=dict(dtype='float32',amp=False,grad_scaler=False,global_gradient_clip=10.,
    allow_tf32=False,optimizer_foreach=False,optimizer_fused=False,
    successful_update_index='zero_based_before_step',initializer='M4-R2-initializer-v1')


def numerical_configuration():
    result=copy.deepcopy(NUMERICAL_CONFIGURATION)
    result['identity_sha256']=hashlib.sha256(json.dumps(result,sort_keys=True,separators=(',',':')).encode()).hexdigest()
    return result


def fork_banks(common,common_optimizer,*,committed_updates,schedule,event_state,numerical):
    """In-memory fork; durable atomic checkpoint publication is runner work."""
    if common.kind!='bank' or committed_updates!=8192:raise ValueError('Fork only the completed8192-update common bank')
    if schedule.get('horizon')!=32768 or schedule.get('committed_updates')!=8192 or event_state.get('next_update')!=8192:
        raise ValueError('Fork must preserve common scheduler and next event cursor')
    if numerical!=numerical_configuration():raise ValueError('Fork requires the pinned FP32, clip10, no-AMP numerical configuration')
    state=copy.deepcopy(common_optimizer.state_dict());result={}
    for name in ('I','D'):
        model=copy.deepcopy(common);opt=optimizer(model,'geometry');opt.load_state_dict(copy.deepcopy(state))
        result[name]=dict(model=model,optimizer=opt,schedule=copy.deepcopy(schedule),event_state=copy.deepcopy(event_state),
                          numerical=copy.deepcopy(numerical),inherited_updates=8192,new_required_updates=24576)
    return result


def pair_bce(coordinates,left,right,targets):
    if coordinates.dtype!=torch.float32 or coordinates.ndim not in (2,3):raise ValueError('FP32 features/coordinate banks required')
    if targets.dtype!=torch.float32 or targets.ndim!=1 or not len(targets) or not bool(torch.isfinite(targets).all()) or not bool(((targets>=0)&(targets<=1)).all()):
        raise ValueError('Original soft/binary targets required')
    for indices in (left,right):
        if indices.shape!=targets.shape or indices.dtype not in (torch.int32,torch.int64) or bool(((indices<0)|(indices>=len(coordinates))).any()):
            raise ValueError('Valid repeated event endpoints required')
    squared=finite((coordinates[left]-coordinates[right]).square().sum(dim=-1),'pair squared distance')
    probability=(1/(1+squared)).clamp(1e-7,1-1e-7)
    labels=targets if squared.ndim==1 else targets[:,None].expand_as(squared)
    return finite(F.binary_cross_entropy(probability,labels,reduction='none'),'pair BCE')


def anchor_losses(coordinates,left,right,targets,anchor_slots,positive_kind,positive_counts,*,refinement=False):
    if anchor_slots.shape!=targets.shape or anchor_slots.dtype!=torch.int64 or bool(((anchor_slots<0)|(anchor_slots>=32)).any()):
        raise ValueError('Each event needs its original anchor slot0..31')
    if positive_kind.shape!=targets.shape or positive_kind.dtype!=torch.bool:raise ValueError('Preserve event roles separately from soft targets')
    if positive_counts.shape!=(32,) or positive_counts.dtype!=torch.int64 or bool(((positive_counts<1)|(positive_counts>15)).any()):
        raise ValueError('Every bundle needs all1..15 eligible positives')
    if refinement and bool((positive_counts!=15).any()):raise ValueError('W refinement requires exactly15 sampled positive slots per anchor')
    counts=torch.bincount(anchor_slots,minlength=32)
    positives=torch.bincount(anchor_slots[positive_kind],minlength=32)
    if not torch.equal(positives,positive_counts) or not torch.equal(counts,4*positive_counts):raise ValueError('Wrong per-anchor positive/negative dose')
    if not bool((targets[~positive_kind]==0).all()):raise ValueError('Negative targets must remain zero')
    if refinement and not bool((targets[positive_kind]==1).all()):raise ValueError('Teacher positive slots have binary target one')
    values=pair_bce(coordinates,left,right,targets)
    if values.ndim==1:values=values[:,None]
    result=torch.zeros((32,values.shape[1]),dtype=torch.float32,device=values.device)
    result.index_add_(0,anchor_slots,values)
    return result/counts[:,None]


def bank_objective(per_anchor,*,diversified):
    if per_anchor.shape!=(32,3) or per_anchor.dtype!=torch.float32:raise ValueError('One whole-bundle loss per anchor and view required')
    finite(per_anchor,'anchor/view losses')
    if diversified:
        softmin=-.1*(torch.logsumexp(-per_anchor/.1,dim=1)-math.log(3.))
        objective=(.8*softmin+.2*per_anchor.mean(dim=1)).mean()
        weights=.8*torch.softmax(-per_anchor/.1,dim=1)+.2/3.
    else:
        objective=per_anchor.mean();weights=torch.full_like(per_anchor,1/3.)
    return finite(objective,'bank objective'),weights


def selector_loss(predictions,utilities):
    if predictions.shape!=(128,3) or utilities.shape!=predictions.shape:raise ValueError('Complete128-query/three-utility selector batch required')
    finite(predictions,'selector predictions');finite(utilities,'selector labels')
    if predictions.dtype!=torch.float32 or utilities.dtype!=torch.float32 or bool(((utilities<0)|(utilities>1)).any()):raise ValueError('Registered FP32 utility targets in[0,1] required')
    return (predictions-utilities).square().mean()


def fixed_choices(utilities,owners,*,kind):
    views=3 if kind=='selector_fit' else 2 if kind=='wide_calibration' else None
    if views is None or utilities.shape!=(len(owners),views) or utilities.dtype!=torch.float64:
        raise ValueError('Full-precision per-view utilities and explicit fit/calibration role required')
    validate_owners(owners,len(utilities));finite(utilities,'fixed-choice labels')
    if bool(((utilities<0)|(utilities>1)).any()):raise ValueError('Utilities must lie in[0,1]')
    counts=torch.bincount(owners.long(),minlength=16)
    totals=torch.zeros((16,views),dtype=torch.float64,device=utilities.device);totals.index_add_(0,owners.long(),utilities)
    means=totals/counts.clamp_min(1)[:,None]
    # Both missing-fit and empty-wide-calibration owners select index zero.
    # These are different recorded role flags, not one interchangeable panel.
    return means.argmax(dim=1),counts,means


def select_view(predicted,owners,defaults,fit_counts):
    if predicted.dtype!=torch.float32 or predicted.shape!=(len(owners),3):raise ValueError('FP32 predictions for all three views required')
    validate_owners(owners,len(predicted));finite(predicted,'selector prediction')
    if bool(((predicted<0)|(predicted>1)).any()):raise ValueError('Sigmoid utility predictions must lie in[0,1]')
    if defaults.shape!=(16,) or defaults.dtype!=torch.int64 or bool(((defaults<0)|(defaults>=3)).any()):raise ValueError('Frozen selector-fit m0 table required')
    if fit_counts.shape!=(16,) or fit_counts.dtype!=torch.int64 or bool((fit_counts<0).any()):raise ValueError('Frozen selector-fit owner counts required')
    row=torch.arange(len(owners),device=owners.device);default=defaults[owners];best=predicted.argmax(dim=1)
    advantage=predicted[row,best]-predicted[row,default]
    selected=torch.where(advantage>.01,best,default)
    no_fit=fit_counts[owners]==0;selected=torch.where(no_fit,torch.zeros_like(selected),selected)
    return selected,dict(best=best,default=default,advantage=advantage,no_fit_owner=no_fit)
