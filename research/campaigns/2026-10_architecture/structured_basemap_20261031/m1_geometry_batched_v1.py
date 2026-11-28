"""Batched validity checks; unchanged FP64 tensor port of the frozen M1 tangent-input algorithm.

The145-case Decimal/dual reference, native backward, device parity and actual
FP64 costs remain required. No acosh/ambient-point replacement, negative-core
clamp or approximation to the registered25-term entire series is introduced.
"""
from __future__ import annotations

import math

import torch


from contextlib import contextmanager
_pending = None

def require_tensor(value,label):
    if _pending is None:
        if not bool(value):raise FloatingPointError('M1 '+label)
    else:_pending.append((value.detach(),label))

@contextmanager
def batch_checks():
    global _pending
    if _pending is not None:raise RuntimeError('Nested M1 validity scope')
    _pending=[]
    try:
        yield
        groups={}
        for value,label in _pending:groups.setdefault(str(value.device),[]).append((value,label))
        for values in groups.values():
            flags=torch.stack([v for v,_ in values])
            if not bool(flags.all()):
                bad=[label for ok,(_,label) in zip(flags.cpu().tolist(),values) if not ok]
                raise FloatingPointError('M1 validity failed: '+', '.join(bad))
    finally:_pending=None

def finite(value,label):
    require_tensor(torch.isfinite(value).all(),'nonfinite '+label)
    return value


def dot(left,right):
    if left.shape!=right.shape or left.dtype!=torch.float64 or right.dtype!=torch.float64:
        raise ValueError('Matching FP64 tangent coordinates required')
    result=torch.zeros(left.shape[:-1],dtype=torch.float64,device=left.device)
    for index in range(left.shape[-1]):result=result+left[...,index]*right[...,index]
    return result


def cap(raw):
    """Cast before geometry; identity Jacobian at an exactly zero vector."""
    if raw.dtype not in (torch.float32,torch.float64) or raw.ndim<1:raise ValueError('Floating tangent inputs required')
    wide=finite(raw,'raw tangent').double();squared=finite(dot(wide,wide),'raw tangent squared norm')
    safe=torch.where(squared==0,torch.ones_like(squared),squared)
    radius=torch.sqrt(safe)
    factor=4.*torch.tanh(radius/4.)/radius
    factor=torch.where(squared==0,torch.ones_like(factor),factor)
    return finite(wide*factor[...,None],'capped tangent')


def entire_ca(t):
    """C(t)=cosh(sqrt(t)), A(t)=sinh(sqrt(t))/sqrt(t), n=0..24."""
    pc=pa=torch.ones_like(t);c=a=torch.ones_like(t)
    for n in range(1,25):
        pc=pc*t/((2*n-1)*(2*n));pa=pa*t/((2*n)*(2*n+1))
        c=c+pc;a=a+pa
    return c,a


def divided_ca(t,z):
    hp=zp=torch.ones_like(t);dc=da=torch.zeros_like(t);fc=fa=1.
    for n in range(1,25):
        fc=fc/((2*n-1)*(2*n));fa=fa/((2*n)*(2*n+1))
        dc=dc+fc*hp;da=da+fa*hp
        zp=zp*z;hp=t*hp+zp
    return dc,da


def stable_fq(q):
    finite(q,'stable squared-distance core')
    require_tensor((q>=0).all(),'negative stable squared-distance core; no clamp')
    small=q<1e-4
    # Avoid0/0 and NaN gradients in the unselected ordinary branch. These
    # surrogate arguments affect only the unused branch, never a valid result.
    small_arg=torch.where(small,q,torch.zeros_like(q))
    ordinary_arg=torch.where(small,torch.ones_like(q),q)
    beta=series=torch.ones_like(q);power=torch.ones_like(q);coefficient=1.
    for n in range(1,9):
        coefficient*=-(2*n)/(2*n+1);power=power*small_arg
        beta=beta+coefficient*power;series=series+coefficient*power/(n+1)
    root=torch.sqrt(ordinary_arg);arc=torch.asinh(root)
    ordinary_f=arc*arc/ordinary_arg;ordinary_b=arc/(root*torch.sqrt(1+ordinary_arg))
    return torch.where(small,series,ordinary_f),torch.where(small,beta,ordinary_b)


def validate_tangents(prototype,value,curvature):
    if prototype.shape!=value.shape or prototype.ndim<1 or prototype.shape[-1]==0:
        raise ValueError('Aligned nonempty tangent dimensions required')
    if prototype.dtype!=torch.float64 or value.dtype!=torch.float64 or curvature.dtype!=torch.float64:
        raise ValueError('FP64 must begin before M1 cap/curvature/geometry')
    if curvature.ndim!=0:raise ValueError('Scalar curvature required')
    require_tensor(torch.isfinite(curvature)&(curvature>=0)&(curvature<=1),'curvature outside[0,1]')
    finite(prototype,'prototype tangent');finite(value,'query tangent')
    # Only rounding slack for the radius4 cap, recorded as a numerical domain
    # guard; it does not enlarge the model's intrinsic cap or route policy.
    max_squared=16.+64*math.ulp(16.)
    require_tensor((dot(prototype,prototype)<=max_squared).all()&(dot(value,value)<=max_squared).all(),'tangent radius4 domain')


def stable_geometry(prototype,value,curvature):
    validate_tangents(prototype,value,curvature)
    difference=value-prototype
    delta=dot(difference,prototype+value)
    t=curvature*dot(prototype,prototype);z=curvature*dot(value,value)
    cp,ap=entire_ca(t);_,av=entire_ca(z);dc,da=divided_ca(t,z)
    spatial=av[...,None]*difference+(curvature*delta*da)[...,None]*prototype
    time_over_c=delta*dc
    core=dot(spatial,spatial)-curvature*time_over_c*time_over_c
    finite(core,'stable Lorentz chord core')
    require_tensor((core>=0).all(),'negative stable chord core; no clamp')
    q=curvature*core/4.
    factor,beta=stable_fq(q)
    correction=(curvature*(time_over_c+core/2.)*ap)[...,None]*prototype/(cp+1.)[...,None]
    tangent=beta[...,None]*(spatial-correction)
    return finite(core*factor,'intrinsic squared distance'),finite(tangent,'transported log')


def radial_warp(value,curvature):
    validate_tangents(value,value,curvature)
    _,a=entire_ca(curvature*dot(value,value))
    return finite(a[...,None]*value,'Euclidean radial warp')


def scalar_value(raw,arm):
    wide=finite(raw,'raw scalar').double()
    if wide.ndim!=0:raise ValueError('M1 uses exactly one scalar per arm')
    if arm=='E32-scale':return .25+3.75*torch.sigmoid(wide)
    if arm in ('E32-radial','E16xH16'):return .01+.99*torch.sigmoid(wide)
    raise ValueError('Unknown registered M1 arm')


def hidden_squared(e_left,v_left,e_right,v_right,scalar,arm):
    difference=e_left-e_right;euclidean=dot(difference,difference)
    if arm=='E32-scale':
        dv=v_left-v_right;other=scalar*scalar*dot(dv,dv)
    elif arm=='E32-radial':
        dv=radial_warp(v_left,scalar)-radial_warp(v_right,scalar);other=dot(dv,dv)
    elif arm=='E16xH16':other,_=stable_geometry(v_left,v_right,scalar)
    else:raise ValueError('Unknown registered M1 arm')
    return finite(euclidean+other,'product squared distance'),dict(euclidean=euclidean,second_factor=other)


def chart_feature(e,value,e_prototype,v_prototype,scalar,arm,*,tangent_control=False):
    if tangent_control:
        if arm!='E16xH16':raise ValueError('Same-code tangent control is registered only for H')
        second=value-v_prototype
    elif arm=='E32-scale':second=scalar*(value-v_prototype)
    elif arm=='E32-radial':second=radial_warp(value,scalar)-radial_warp(v_prototype,scalar)
    elif arm=='E16xH16':_,second=stable_geometry(v_prototype,value,scalar)
    else:raise ValueError('Unknown registered M1 arm')
    return finite(torch.cat((e-e_prototype,second),dim=-1),'chart feature')


def event_loss(squared,labels):
    if squared.dtype!=torch.float64 or labels.shape!=squared.shape or labels.dtype not in (torch.float32,torch.float64):
        raise ValueError('FP64 squared distances and aligned binary events required')
    finite(squared,'loss squared distance')
    require_tensor((squared>=0).all()&((labels==0)|(labels==1)).all(),'invalid distance/binary labels')
    logits=math.log(1.9328)+.7905*torch.log(squared+1e-8)
    # Equivalent binary objective from the closure, without subtracting two
    # large nearly equal values for distant negative pairs.
    signed=(2*labels.double()-1)*logits
    return finite(torch.logaddexp(torch.zeros_like(signed),signed),'FP64 event loss')


def global_loss(overview,e,value,scalar,arm,left,right,labels):
    if overview.dtype!=torch.float32 or overview.shape!=(len(e),3) or e.dtype!=torch.float64 or value.dtype!=torch.float64 or e.shape!=value.shape or e.shape[1]!=16:
        raise ValueError('Actual FP32 root and FP64 E16/capped tangent16 required')
    if labels.shape!=(16384,):raise ValueError('Full16384 event pack required')
    require_tensor((labels[:1638]==1).all()&(labels[1638:]==0).all(),'event polarity roster')
    for positions in (left,right):
        if positions.shape!=labels.shape or positions.dtype not in (torch.int32,torch.int64):raise ValueError('Invalid event endpoint shape/type')
        require_tensor(((positions>=0)&(positions<len(e))).all(),'event endpoint range')
    delta=overview[left].double()-overview[right].double()
    display=event_loss(dot(delta,delta),labels).mean()
    hidden,parts=hidden_squared(e[left],value[left],e[right],value[right],scalar,arm)
    metric=event_loss(hidden,labels).mean()
    # Full endpoint occurrences, including repeats, remain differentiable.
    occurrence=torch.cat((left,right))
    mean_e=dot(e[occurrence],e[occurrence]).mean();mean_v=dot(value[occurrence],value[occurrence]).mean()
    penalty=.001*((mean_e-4.)**2+(mean_v-4.)**2)
    return finite(display+metric+penalty,'global objective'),dict(display=display,hidden=metric,scale_penalty=penalty,
                                                                mean_e_squared=mean_e,mean_v_squared=mean_v,distance_parts=parts)
