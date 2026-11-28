"""Prospective P3 algebraic FP32 execution; original scientific L/S model.

Ordered source dots and FP64 radial conversion remain literal. Reassociated
FP32 affinity/state/pair reductions and algebraic fields are a new numerical
identity, not an assertion of byte equality with the old eager execution.
"""
from contextlib import contextmanager
import copy
import torch
from torch import nn
from torch.nn import functional as F
from . import p3_components_v1 as reference

_checks = None
_roundoff = None
ordered_sum = reference.ordered_sum
named_generator = reference.named_generator
common_trunk = reference.common_trunk
optimizer = reference.optimizer
learning_rate = reference.learning_rate


def require_tensor(value,label):
    if _checks is None:
        if not bool(value): raise FloatingPointError('P3 algebraic '+label)
    else: _checks.append((value.detach(),label))


def finite(value,label):
    require_tensor(torch.isfinite(value).all(),'nonfinite '+label)
    return value


@contextmanager
def batch_checks():
    global _checks
    if _checks is not None: raise RuntimeError('Nested numerical validity scope')
    _checks=[]
    try:
        yield
        if _checks:
            groups={}
            for value,label in _checks:groups.setdefault(str(value.device),[]).append((value,label))
            for values in groups.values():
                flags=torch.stack([v for v,_ in values])
                if not bool(flags.all()):
                    bad=[label for flag,(_,label) in zip(flags.cpu().tolist(),values) if not flag]
                    raise FloatingPointError('P3 algebraic validity failed: '+', '.join(bad))
    finally: _checks=None


def norm_squared64(value):
    wide=finite(value,'raw coordinates').to(torch.float64)
    return ordered_sum(wide*wide)


def radial_conversion(raw,radius):
    if raw.dtype not in (torch.float32,torch.float64) or raw.shape[-1]!=35:raise ValueError('Registered35D radial conversion required')
    denominator=torch.sqrt(norm_squared64(raw)+float(radius)*float(radius))
    return finite((float(radius)*raw.to(torch.float64)/denominator[...,None]).to(raw.dtype),'effective radial')


def ball8(raw):
    squared=norm_squared64(raw);safe_norm=torch.sqrt(squared.clamp_min(64.))
    projected=8.*raw.to(torch.float64)/safe_norm[...,None]
    return finite(torch.where((squared<=64.)[...,None],raw.to(torch.float64),projected).to(raw.dtype),'static ball')


clip_source_dot=reference.clip_source_dot
source_distances=reference.source_distances


def effective_beta(raw):
    finite(raw,'raw beta');return .5+1.5*torch.sigmoid(raw)


def source_features(distances,beta,temperatures):
    if distances.ndim!=2 or distances.shape[1]!=128 or temperatures.shape!=(3,) or beta.ndim!=0:raise ValueError('Wrong P3 feature shape')
    require_tensor(torch.isfinite(temperatures).all()&(temperatures>0).all(),'temperatures')
    require_tensor(torch.isfinite(beta)&(beta>=.5)&(beta<=2),'beta range')
    epsilon=distances.new_tensor(.05);delta=finite(torch.sqrt((beta*beta)*distances+epsilon*epsilon),'source ranges');weights=[]
    for level,m in enumerate((16,64,128)):
        logits=-distances[:,:m]/temperatures[level];shifted=logits-logits.amax(dim=1,keepdim=True)
        exp=finite(torch.exp(shifted),'source exponential');probability=exp/exp.sum(dim=1,keepdim=True)
        weights.append(finite(.95*probability+.05/m,'source affinities'))
    return delta,weights


def field_step(state,warm,locations,delta,weight,eta):
    m=weight.shape[1]
    if m not in (16,64,128):raise ValueError('Unknown field level')
    loc=locations[:m];epsilon=state.new_tensor(.05)
    squared=(state*state).sum(1,keepdim=True)+(loc*loc).sum(1)[None,:]-2*(state@loc.T)
    if _roundoff is not None:_roundoff.append((squared<0).sum().detach())
    radius=torch.sqrt(squared.clamp_min(0)+epsilon*epsilon)
    coefficient=(weight*delta[:,:m])/radius
    weighted=weight@loc+coefficient.sum(1,keepdim=True)*state-coefficient@loc
    majorizer=.5*(warm+weighted);result=(1.-eta)*state+eta*majorizer
    finite(result,'field state')
    # A validation-only FP64 reduction; model radial conversions above retain
    # the original ordered FP64 sums. Every intermediate state is checked.
    require_tensor((result.double().square().sum(1)<=(8.+1e-4)**2).all(),'field radius')
    return result


field_energy=reference.field_energy


def field_path(warm,locations,delta,weights,steps,*,intervention='ordinary',energies=False):
    if intervention not in ('ordinary','clamp','continued'):raise ValueError('Unregistered field intervention')
    if warm.ndim!=2 or warm.shape[1]!=35 or locations.shape!=(128,35) or steps.shape!=(6,):raise ValueError('Wrong field shape')
    require_tensor(torch.isfinite(steps).all()&((steps>=.5)&(steps<=1)).all(),'field steps')
    state=warm;path={0:warm};energy=[]
    for index in range(6):
        level=index//2
        if intervention=='clamp':state=torch.cat((warm[:,:32],state[:,32:]),dim=1)
        before=field_energy(state,warm,locations,delta,weights[level]) if energies else None
        state=field_step(state,warm,locations,delta,weights[level],steps[index])
        if intervention=='clamp':state=torch.cat((warm[:,:32],state[:,32:]),dim=1)
        if energies:energy.append(dict(level=level,before=before,after=field_energy(state,warm,locations,delta,weights[level]),scope='off-manifold clamp' if intervention=='clamp' else 'same-level objective'))
        if index in (1,3,5):path[index+1]=state
    if intervention=='continued':
        before=field_energy(state,warm,locations,delta,weights[2]) if energies else None
        for index in range(58):state=field_step(state,warm,locations,delta,weights[2],steps[4+index%2])
        path[64]=state
        if energies:energy.append(dict(level=2,before=before,after=field_energy(state,warm,locations,delta,weights[2]),scope='same final-level continuation objective'))
    return state,path,energy


class CommonInput(reference.CommonInput):
    def forward(self,x,beta,*,distances=None):
        warm=radial_conversion(self.trunk(x),8.)
        distances=source_distances(x,self.prototypes) if distances is None else distances
        if distances.shape!=(len(x),128):raise ValueError('Frozen source distance cache row alignment changed')
        delta,weights=source_features(distances,beta,self.temperatures)
        return warm,delta,weights


class LearnedField(reference.LearnedField):
    def effective(self):
        finite(self.raw_steps,'raw field steps');return radial_conversion(self.raw_locations,3.9),effective_beta(self.raw_beta),.5+.5*torch.sigmoid(self.raw_steps)
    def forward(self,x,*,distances=None,intervention='ordinary',energies=False):
        loc,beta,steps=self.effective();warm,delta,weights=self.common(x,beta,distances=distances)
        state,path,energy=field_path(warm,loc,delta,weights,steps,intervention=intervention,energies=energies)
        return state,dict(path=path,energies=energy,warm=warm,delta=delta,weights=weights,locations=loc,beta=beta,steps=steps)
    def export_effective(self):
        return EffectiveField(copy.deepcopy(self.common),*self.effective())


class EffectiveField(reference.EffectiveField):
    def forward(self,x,*,distances=None,intervention='ordinary',energies=False):
        warm,delta,weights=self.common(x,self.beta,distances=distances)
        state,path,energy=field_path(warm,self.locations,delta,weights,self.steps,intervention=intervention,energies=energies)
        return state,dict(path=path,energies=energy,warm=warm,delta=delta,weights=weights,locations=self.locations,beta=self.beta,steps=self.steps)


def static_state(common,first,output,x,beta,distances=None):
    warm,delta,weights=common(x,beta,distances=distances);features=torch.cat((warm,delta,*weights),dim=1)
    raw=finite(warm+output(F.silu(first(features))),'static pre-projection')
    return ball8(raw),dict(warm=warm,delta=delta,weights=weights)


class StaticDecoder(reference.StaticDecoder):
    def forward(self,x,*,distances=None):return static_state(self.common,self.first,self.output,x,effective_beta(self.raw_beta),distances)
    def export_effective(self):return EffectiveStatic(copy.deepcopy(self.common),copy.deepcopy(self.first),copy.deepcopy(self.output),effective_beta(self.raw_beta))


class EffectiveStatic(reference.EffectiveStatic):
    def forward(self,x,*,distances=None):return static_state(self.common,self.first,self.output,x,self.beta,distances)


def initial_pair(prototypes,temperatures):
    old_l,old_s=reference.initial_pair(prototypes,temperatures)
    common=CommonInput(old_l.common.trunk,prototypes,temperatures)
    learned=LearnedField(common,old_l.raw_locations);static=StaticDecoder(copy.deepcopy(common))
    learned.load_state_dict(old_l.state_dict());static.load_state_dict(old_s.state_dict())
    return learned,static


def objective_parts(states,left,right,targets):
    if states.dtype!=torch.float32 or states.ndim!=2 or states.shape[1]!=35 or targets.shape!=(16384,) or targets.dtype!=torch.float32:raise ValueError('Full FP32 P3 state/event roster required')
    require_tensor(torch.isfinite(targets).all()&((targets>=0)&(targets<=1)).all()&(targets[1638:]==0).all(),'original soft targets')
    for positions in (left,right):
        if positions.shape!=targets.shape or positions.dtype not in (torch.int32,torch.int64):raise ValueError('Event position roster changed')
        require_tensor(((positions>=0)&(positions<len(states))).all(),'event positions')
    difference=states[left]-states[right];parts=[]
    for part in (difference[:,32:],difference[:,:32]):
        squared=finite((part*part).sum(dim=1),'pair squared distance');epsilon=squared.new_tensor(1e-6)
        value=torch.log1p(squared)-targets*torch.log(1.-epsilon)-(1.-targets)*torch.log(squared+epsilon)
        finite(value,'pair loss');parts.extend((value[:1638].mean(),value[1638:].mean()))
    return parts


def pair_loss(states,left,right,targets):
    a,b,c,d=objective_parts(states,left,right,targets)
    return finite((a+(.5**.75)*b)+.1*(c+(.5**.75)*d),'display plus hidden objective')


def canonical(model,x,*,intervention='ordinary',path_step=None):
    """Fixed4096 FP32 padded evaluator, independent of arrival composition."""
    if x.dtype!=torch.float32 or x.ndim!=2 or x.shape[1]!=768:raise ValueError('Canonical768D source rows required')
    output=[]
    for first in range(0,len(x),4096):
        block=x[first:first+4096];padded=model.common.prototypes[0].expand(4096,-1).clone();padded[:len(block)]=block
        with batch_checks():
            if isinstance(model,(LearnedField,EffectiveField)):
                state,details=model(padded,intervention=intervention)
                if path_step is not None:state=details['path'][path_step]
            else:state,_=model(padded)
        output.append(state[:len(block)])
    return torch.cat(output) if output else x.new_empty((0,35))
