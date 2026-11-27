"""UNINSTALLED P4 registered training-only observations.

No dataset discovery or CLI. The wrapper freezes diagnostic packs before any
initializer outcome, supplies canonical resident source/parent, and owns cost,
artifact identities and retirement. These are not held-out utility profiles.
"""
from __future__ import annotations

import copy
import hashlib
import math

import numpy as np
import torch

from . import p4_components_v1 as components
from .p4_training_v5 import cpu_copy, tree_digest


def encoder_parameters(model):
    allowed={id(p) for p in model.latent_parameters()}
    return [(name,p) for name,p in sorted(model.named_parameters()) if id(p) in allowed]


def ordered_squared(left,right):
    a=np.asarray(left,dtype=np.float64);b=np.asarray(right,dtype=np.float64)
    if a.shape!=b.shape or a.ndim!=2:raise ValueError('Matching matrix rows required')
    result=np.zeros(len(a),np.float64)
    for column in range(a.shape[1]):
        delta=a[:,column]-b[:,column];result+=delta*delta
    if not np.isfinite(result).all():raise FloatingPointError('Nonfinite ordered squared distance')
    return result


def flat_dot(left,right):
    a=np.asarray(left,dtype=np.float64).reshape(-1);b=np.asarray(right,dtype=np.float64).reshape(-1)
    if a.shape!=b.shape:raise ValueError('Canonical parameter shapes differ')
    value=math.fsum(float(v) for v in a*b)
    if not math.isfinite(value):raise FloatingPointError('Nonfinite gradient dot')
    return value


def distribution(values):
    value=np.asarray(values,dtype=np.float64).reshape(-1)
    if not len(value):return dict(count=0,mean=None,quantiles=None)
    if not np.isfinite(value).all():raise FloatingPointError('Nonfinite diagnostic distribution')
    ordered=np.sort(value)
    return dict(count=len(value),mean=math.fsum(float(x) for x in value)/len(value),
        quantiles={str(q):float(ordered[math.ceil(q*(len(value)-1))]) for q in (0,.5,.9,.95,.99,1.)})


def fraction(count,total):
    return dict(count=int(count),denominator=int(total),fraction=None if total==0 else int(count)/int(total),
        status='empty_denominator' if total==0 else 'defined')


def make_fixed_packs(offsets,targets,ordered_ids):
    """Exact prospectively frozen PCG64 law; serialize before initializer use."""
    offsets=np.asarray(offsets);targets=np.asarray(targets);ids=np.asarray(ordered_ids)
    if offsets.dtype!=np.int64 or targets.dtype!=np.int64 or ids.dtype!=np.int64:
        raise ValueError('Canonical int64 graph/ID arrays required')
    n=len(ids);degree=np.diff(offsets);positive=np.flatnonzero(degree>0)
    if n<2 or len(offsets)!=n+1 or not len(positive):raise ValueError('Invalid diagnostic support')
    rng=np.random.Generator(np.random.PCG64(2026110143));records=[]
    for number in range(16):
        anchors=positive[rng.integers(0,len(positive),size=1638,dtype=np.int64)]
        edge=np.array([int(offsets[a])+int(rng.integers(0,int(degree[a]))) for a in anchors],np.int64)
        pos=targets[edge];left=anchors[np.arange(14746)%1638]
        neg=np.array([int(rng.integers(0,n-1)) for _ in left],np.int64)
        neg+=neg>=left
        lhs=np.concatenate((anchors,left));rhs=np.concatenate((pos,neg))
        labels=np.concatenate((np.ones(1638,np.float32),np.zeros(14746,np.float32)))
        record=dict(number=number,left=torch.from_numpy(lhs),right=torch.from_numpy(rhs),
            left_ids=torch.from_numpy(ids[lhs].copy()),right_ids=torch.from_numpy(ids[rhs].copy()),
            original_csr_edge_rows=torch.from_numpy(edge),labels=torch.from_numpy(labels))
        record['order_sha256']=tree_digest(record);records.append(record)
    return records


def witness(fit):
    stream=fit.stream
    stream_values={name:getattr(stream,name) for name in ('successful_updates','position','cycles_started',
        'permutation','hash_chain','anchor_counts','positive_endpoint_counts','negative_endpoint_counts',
        'edge_counts','directed_conflicts','reverse_conflicts','union_conflicts','total_pair_events','healthy')}
    stream_values['generator']=stream.generator.get_state()
    stream_values['pending']=None if stream.pending is None else stream.pending[0].digest(stream.ids)
    return tree_digest(dict(models={k:v.state_dict() for k,v in fit.models.items()},
        parent=fit.parent.state_dict(),optimizers={k:v.state_dict() for k,v in fit.optimizers.items()},
        grads={k:{n:p.grad for n,p in m.named_parameters()} for k,m in fit.models.items()},
        stream=stream_values,cpu_rng=torch.get_rng_state(),
        device_rng=torch.cuda.get_rng_state(fit.device) if fit.device.type=='cuda' else None,
        source_version=fit.source._version))


@torch.no_grad()
def canonical_parent(fit,x):
    outputs=[];necks=[]
    for start in range(0,len(x),4096):
        block=x[start:start+4096];padded=torch.zeros((4096,768),device=x.device,dtype=torch.float32)
        padded[:len(block)]=block;y,h=fit.parent(padded)
        outputs.append(y[:len(block)].clone());necks.append(h[:len(block)].clone())
    return torch.cat(outputs),torch.cat(necks)


@torch.no_grad()
def canonical_residual(fit,model,x):
    outputs=[];codes=[];logits=[];parent_equal=True
    for start in range(0,len(x),4096):
        block=x[start:start+4096];padded=torch.zeros((4096,768),device=x.device,dtype=torch.float32)
        padded[:len(block)]=block;y0,h=fit.parent(padded)
        y,z,raw=model(padded,h,y0,scale=1);s0,_,_=model(padded,h,y0,scale=0)
        parent_equal=parent_equal and torch.equal(s0,y0)
        outputs.append(y[:len(block)].clone());codes.append(z[:len(block)].clone());logits.append(raw[:len(block)].clone())
    if not parent_equal:raise RuntimeError('Canonical s0 changed parent')
    return torch.cat(outputs),torch.cat(codes),torch.cat(logits)


def diagnostic_losses(model,x,h,y0,left,right,labels,length):
    """C reconnects only here, without changing stop_display or .grad."""
    z=model.latent(x,h)
    if isinstance(model,components.BottleneckResidual):y,_=model.decode(y0,z,scale=1)
    else:y,_,_=model(x,h,y0,scale=1)
    display,_=components.pair_loss(y,left,right,labels,length=1.)
    latent,_=components.pair_loss(z,left,right,labels,length=length)
    return display,latent


def detached_gradients(loss,named,*,retain_graph=False):
    gradients=torch.autograd.grad(loss,[p for _,p in named],allow_unused=True,retain_graph=retain_graph)
    out={}
    for (name,p),value in zip(named,gradients):
        if value is None:array=np.zeros(tuple(p.shape),np.float64)
        else:array=value.detach().to(device='cpu',dtype=torch.float64).numpy().copy()
        if not np.isfinite(array).all():raise FloatingPointError('Nonfinite diagnostic gradient '+name)
        out[name]=array
    return out


def gradient_record(display,latent):
    result={}
    for name,gd in display.items():
        gl=latent[name];dd=flat_dot(gd,gd);ll=flat_dot(gl,gl);dot=flat_dot(gd,gl)
        result[name]=dict(display_norm=math.sqrt(dd),latent_norm=math.sqrt(ll),dot=dot,
            cosine=None if dd==0 or ll==0 else dot/math.sqrt(dd*ll),
            weighted_norm_ratio=None if dd==0 or ll==0 else .1*math.sqrt(ll/dd),
            competition_proxy=dd+.1*dot,zero_display_norm=dd==0,zero_latent_norm=ll==0)
    return result


def actual_delta_record(display_gradient,delta):
    return dict(display_gradient_dot_actual_delta=flat_dot(display_gradient,delta),
        actual_delta_norm=math.sqrt(flat_dot(delta,delta)))


def parent_equality(coordinates,overview):
    coordinates=np.asarray(coordinates);overview=np.asarray(overview)
    if coordinates.shape!=overview.shape or coordinates.ndim!=2 or coordinates.shape[1]!=3:
        raise ValueError('Matching native3D coordinate matrices required')
    equal=coordinates==overview
    return dict(state1_parent_equal_rows=fraction(np.all(equal,axis=1).sum(),len(coordinates)),
        state1_parent_equal_components=fraction(equal.sum(),equal.size))


def inversion_record(xq,xn,xb,yq,yn,yb,radius,number):
    if not math.isfinite(radius) or radius<=0:raise ValueError('Positive finite fixed radius required')
    yq=np.asarray(yq,dtype=np.float64);yn=np.asarray(yn,dtype=np.float64);yb=np.asarray(yb,dtype=np.float64)
    if yq.ndim!=2 or yq.shape[1]!=3 or len(xq)!=len(yq):raise ValueError('Matched canonical source/native3D rows required')
    qn=ordered_squared(xq,xn);qb=ordered_squared(xq,xb)
    pqn=np.sqrt(ordered_squared(yq,yn));pqb=np.sqrt(ordered_squared(yq,yb))
    desired=qn<qb;inverted=desired&(pqn>pqb);half=radius/math.sqrt(3)
    lower=np.maximum(np.abs(yq-yn)-2*half,0);upper=np.abs(yq-yb)+2*half
    lower=np.sqrt(ordered_squared(lower,np.zeros_like(lower)));upper=np.sqrt(ordered_squared(upper,np.zeros_like(upper)))
    ball=pqn-pqb>4*radius;box=lower>upper
    return dict(pack=number,total=len(qn),source_verified=int(desired.sum()),
        source_ties=int((qn==qb).sum()),other_source_order=int((qn>qb).sum()),
        parent_inversions=int(inverted.sum()),ball_certified=fraction((inverted&ball).sum(),inverted.sum()),
        box_certified=fraction((inverted&box).sum(),inverted.sum()),
        either_certified=fraction((inverted&(ball|box)).sum(),inverted.sum()),
        source_qn=torch.from_numpy(qn),source_qb=torch.from_numpy(qb),
        parent_gap=torch.from_numpy(pqn-pqb),box_gap=torch.from_numpy(lower-upper),
        inversion_mask=torch.from_numpy(inverted))


def collisions(source,values):
    _,source_group=np.unique(np.asarray(source),axis=0,return_inverse=True)
    _,group,counts=np.unique(np.asarray(values),axis=0,return_inverse=True,return_counts=True)
    distinct=np.unique(np.column_stack((group,source_group)),axis=0)
    input_counts=np.bincount(distinct[:,0],minlength=len(counts))
    return dict(rows=len(group),distinct_values=len(counts),colliding_groups=int((counts>1).sum()),
        distinct_input_collision_groups=int((input_counts>1).sum()),
        max_group_size=int(counts.max()),multiplicities=torch.from_numpy(counts),
        distinct_inputs_per_group=torch.from_numpy(input_counts))


class Observer:
    def __init__(self,fixed_packs,identity):
        if len(fixed_packs)!=16:raise ValueError('All16 frozen training diagnostic packs required')
        self.packs=cpu_copy(fixed_packs);self.identity=copy.deepcopy(identity)
        self.pack_sha256=tree_digest(self.packs)
        self.data=None;self.pending=None;self.bound=False

    def bind(self,fit):
        if self.bound:raise RuntimeError('Each P4 observer binds one fresh attempt')
        for number,pack in enumerate(self.packs):
            if pack['number']!=number:raise ValueError('Diagnostic pack order differs')
            digest=pack['order_sha256'];payload={k:v for k,v in pack.items() if k!='order_sha256'}
            if tree_digest(payload)!=digest:raise ValueError('Frozen diagnostic order identity differs')
            for name in ('left','right'):
                indices=pack[name]
                if indices.dtype!=torch.int64 or indices.shape!=(16384,) or bool(((indices<0)|(indices>=fit.stream.n)).any()):
                    raise ValueError('Diagnostic event endpoints invalid')
                if not torch.equal(fit.stream.ids[indices.to(fit.device)].cpu(),pack[name+'_ids']):
                    raise ValueError('Diagnostic canonical IDs differ')
            if not torch.equal(pack['labels'],torch.cat((torch.ones(1638),torch.zeros(14746)))):
                raise ValueError('Fixed positive/negative label multiplicities differ')
            edge=pack['original_csr_edge_rows'].to(fit.device);left=pack['left'][:1638].to(fit.device)
            if (edge.dtype!=torch.int64 or edge.shape!=(1638,) or bool(((edge<0)|(edge>=len(fit.stream.targets))).any())
                or bool(((edge<fit.stream.offsets[left])|(edge>=fit.stream.offsets[left+1])).any())
                or not torch.equal(fit.stream.targets[edge].cpu(),pack['right'][:1638])):
                raise ValueError('Fixed diagnostic positive edges differ from original CSR')
            if (not torch.equal(pack['left'][1638:],pack['left'][:1638][torch.arange(14746)%1638])
                or bool((pack['left']==pack['right']).any())):
                raise ValueError('Fixed diagnostic cyclic anchors or nonself law differs')
        self.arm_names=tuple(fit.models)
        self.encoder_names={k:tuple(n for n,_ in encoder_parameters(m)) for k,m in fit.models.items()}
        self.rows=min(16384,fit.stream.n)
        self.data=dict(schema='p4-training-observer-v2',identity=self.identity,stage=fit.stage,
            selected_endpoint=fit.selected_endpoint,successful_updates=0,windows=[],gradient_norms=[],
            fixed_packs_sha256=self.pack_sha256,arms=list(self.arm_names),encoder_names=self.encoder_names,
            actual_steps=[],checkpoints={},static_inversions=None,
            active_window=dict(start=0,attempted_start=0,learning_rates=[],losses={k:[] for k in fit.models}))
        self.bound=True

    def check_packs(self):
        if tree_digest(self.packs)!=self.pack_sha256:raise RuntimeError('Frozen diagnostic packs were mutated')

    def before_step(self,fit,batch):
        u=fit.stream.successful_updates
        observed=fit.stage=='residual' and (u<16 or 79984<=u<80000 or 161535<=u<161551)
        if self.pending is not None:raise RuntimeError('Uncommitted observation exists')
        if not observed:return
        before=witness(fit);records={}
        for name,model in fit.models.items():
            named=encoder_parameters(model)
            display,_=diagnostic_losses(model,batch['x'],batch['h'],batch['y0'],batch['left'],
                batch['right'],batch['pack'].labels,fit.lengths[name])
            gradients=detached_gradients(display,named)
            records[name]=dict(gradients=gradients,parameters={k:p.detach().cpu().to(torch.float64).numpy().copy() for k,p in named})
        after=witness(fit)
        if before!=after:raise RuntimeError('Actual-pack display observation contaminated training state')
        self.pending=dict(index=u,arms=records,invariance_sha256=before)

    def gradient(self,fit,name):
        u=fit.stream.successful_updates
        if (u+1)%1024 and u!=fit.selected_endpoint-1:return
        records={}
        for key,parameter in encoder_parameters(fit.models[name]):
            if parameter.grad is None:raise RuntimeError('Required encoder gradient absent')
            value=parameter.grad.detach().cpu().to(torch.float64).numpy()
            records[key]=math.sqrt(flat_dot(value,value))
        self.data['gradient_norms'].append(dict(index=u,arm=name,blocks=records))

    def after_step(self,fit,batch):
        if self.pending is None:return
        if self.pending['index']!=fit.stream.successful_updates:raise RuntimeError('Observation step changed')
        result={}
        for name,model in fit.models.items():
            records={};old=self.pending['arms'][name]
            for key,parameter in encoder_parameters(model):
                delta=parameter.detach().cpu().to(torch.float64).numpy()-old['parameters'][key]
                records[key]=actual_delta_record(old['gradients'][key],delta)
            result[name]=records
        self.pending=dict(index=fit.stream.successful_updates,measured=result,
            invariance_sha256=self.pending['invariance_sha256'])

    def accepted(self,fit,record):
        u=record['successful_updates']
        if self.data['successful_updates']!=u-1:raise RuntimeError('Observer successful cursor differs')
        if self.pending is not None:
            if self.pending['index']!=u-1 or 'measured' not in self.pending:raise RuntimeError('Actual-step observation incomplete')
            self.data['actual_steps'].append(self.pending);self.pending=None
        window=self.data['active_window'];window['learning_rates'].append(record['learning_rate'])
        for name,values in record['losses'].items():window['losses'][name].append(values)
        if u%1024==0 or u==fit.selected_endpoint:
            lr=window['learning_rates'];count=len(lr)
            self.data['windows'].append(dict(start=window['start'],end=u,count=count,successful_count=count,
                attempted_count=fit.attempted_updates-window['attempted_start'],
                final_partial=count<1024,lr_first=lr[0],lr_last=lr[-1],lr_min=min(lr),lr_max=max(lr),
                losses={name:{key:math.fsum(v[key] for v in values)/count for key in ('loss','display','latent')}
                    for name,values in window['losses'].items()}))
            self.data['active_window']=dict(start=u,attempted_start=fit.attempted_updates,learning_rates=[],losses={k:[] for k in fit.models})
        self.data['successful_updates']=u

    def batch(self,fit,pack):
        left=pack['left'].to(fit.device);right=pack['right'].to(fit.device)
        endpoints,inverse=torch.unique(torch.cat((left,right)),sorted=True,return_inverse=True)
        x=fit.source[endpoints];y0,h=fit.parent(x)
        return dict(x=x,h=h,y0=y0,left=inverse[:16384],right=inverse[16384:],labels=pack['labels'].to(fit.device))

    def inversions(self,fit):
        radius=float(next(iter(fit.models.values())).display.radius);records=[]
        for pack in self.packs:
            q=pack['left'][1638:].to(fit.device);n=pack['right'][:1638][torch.arange(14746)%1638].to(fit.device)
            b=pack['right'][1638:].to(fit.device)
            xq=fit.source[q];xn=fit.source[n];xb=fit.source[b]
            yq,_=canonical_parent(fit,xq);yn,_=canonical_parent(fit,xn);yb,_=canonical_parent(fit,xb)
            records.append(inversion_record(xq.cpu().numpy(),xn.cpu().numpy(),xb.cpu().numpy(),
                yq.cpu().numpy(),yn.cpu().numpy(),yb.cpu().numpy(),radius,pack['number']))
        return records

    def jacobians(self,model,x,h,y0):
        records=[]
        for row in range(min(16,len(x))):
            hx=torch.cat((h[row],x[row])).detach().clone().requires_grad_(True)
            z=model.latent(hx[768:].unsqueeze(0),hx[:768].unsqueeze(0))[0]
            code=torch.stack([torch.autograd.grad(z[k],hx,retain_graph=k<31)[0] for k in range(32)]).detach().cpu().double().numpy()
            if isinstance(model,components.BottleneckResidual):
                interface=z.detach().clone().requires_grad_(True)
                display,_=model.decode(y0[row:row+1],interface.unsqueeze(0),scale=1)
                description='3x32 dY/dZ with Y0 fixed; C reconnected only for this diagnostic'
            else:
                interface=model.features(x[row:row+1],h[row:row+1])[0].detach().clone().requires_grad_(True)
                display,_=model.display(y0[row:row+1],interface.unsqueeze(0),scale=1)
                description='3x179 dY/dV with Y0 fixed; auxiliary Z path structurally absent'
            decoder=torch.stack([torch.autograd.grad(display[0,k],interface,retain_graph=k<2)[0] for k in range(3)]).detach().cpu().double().numpy()
            if not np.isfinite(code).all() or not np.isfinite(decoder).all():raise FloatingPointError('Nonfinite exact interface Jacobian')
            records.append(dict(row=row,code_shape=list(code.shape),display_shape=list(decoder.shape),
                code_frobenius=math.sqrt(flat_dot(code,code)),display_frobenius=math.sqrt(flat_dot(decoder,decoder)),
                code_singular_values=torch.from_numpy(np.linalg.svd(code,compute_uv=False)),
                display_singular_values=torch.from_numpy(np.linalg.svd(decoder,compute_uv=False)),display_interface=description))
        return records

    def at_checkpoint(self,fit,u):
        self.check_packs()
        if self.pending is not None or self.data['successful_updates']!=u:raise RuntimeError('Diagnostic checkpoint is not committed')
        if fit.stage=='warm':return
        if str(u) in self.data['checkpoints']:raise RuntimeError('Checkpoint diagnostic cannot be repeated')
        before=witness(fit)
        if self.data['static_inversions'] is None:self.data['static_inversions']=self.inversions(fit)
        rows=min(16384,fit.stream.n);x=fit.source[:rows];y0,h=canonical_parent(fit,x)
        source=x.cpu().numpy();overview=y0.cpu().numpy().astype(np.float64);arms={}
        for name,model in fit.models.items():
            with torch.no_grad():
                y,z,raw=canonical_residual(fit,model,x)
                coordinates=y.cpu().numpy();code=z.cpu().numpy();logits=raw.cpu().numpy()
            movement=coordinates.astype(np.float64)-overview;radius=float(model.display.radius)
            component=np.abs(movement)/(radius/math.sqrt(3));norm=np.sqrt(ordered_squared(movement,np.zeros_like(movement)))/radius
            pair_records=[];negative_proxies=0;blocks=0;undefined_cosines=0
            for pack in self.packs:
                batch=self.batch(fit,pack);named=encoder_parameters(model)
                display,latent=diagnostic_losses(model,**batch,length=fit.lengths[name])
                gd=detached_gradients(display,named,retain_graph=True);gl=detached_gradients(latent,named)
                gradients=gradient_record(gd,gl)
                negative_proxies+=sum(v['competition_proxy']<0 for v in gradients.values());blocks+=len(gradients)
                undefined_cosines+=sum(v['cosine'] is None for v in gradients.values())
                with torch.no_grad():
                    yy,zz,_=model(batch['x'],batch['h'],batch['y0'],scale=1)
                    raw_values={}
                    for kind,values,length in [('display',yy,1.),('latent',zz,fit.lengths[name])]:
                        _,qq=components.radial_probability(values[batch['left']],values[batch['right']],length=length)
                        raw_values[kind]=dict(raw_probability=qq.cpu().clone(),populations={})
                        for population,selected in [('positive',qq[:1638]),('negative',qq[1638:])]:
                            raw_values[kind]['populations'][population]=dict(upper=fraction((selected>=1-1e-7).sum(),len(selected)),lower=fraction((selected<=1e-7).sum(),len(selected)))
                pair_records.append(dict(pack=pack['number'],encoder_gradients=gradients,probabilities=raw_values))
            arms[name]=dict(rows=rows,coordinates=torch.from_numpy(coordinates),code=torch.from_numpy(code),
                component_utilization=torch.from_numpy(component),norm_utilization=torch.from_numpy(norm),raw_T=torch.from_numpy(logits),
                component_summary=distribution(component),norm_summary=distribution(norm),raw_abs_T_summary=distribution(np.abs(logits)),
                near_cap_components=fraction((component>.95).sum(),component.size),near_cap_norm=fraction((norm>.95).sum(),len(norm)),
                abs_T_gt3=fraction((np.abs(logits)>3).sum(),logits.size),exact_parent_s0=True,
                **parent_equality(coordinates,overview),
                source_collisions=collisions(source,source),code_collisions=collisions(source,code),output_collisions=collisions(source,coordinates),
                jacobians=self.jacobians(model,x,h,y0),pairs=pair_records,
                negative_competition=fraction(negative_proxies,blocks),undefined_gradient_cosines=undefined_cosines,undefined_weighted_norm_ratios=undefined_cosines,
                undefined_policy='Both ratio and cosine are undefined when either gradient norm is zero; their counts therefore coincide.')
        after=witness(fit)
        if before!=after:raise RuntimeError('Checkpoint observer contaminated model/optimizer/event/gradient/RNG state')
        inversion_count=sum(v['parent_inversions'] for v in self.data['static_inversions'])
        certified_count=sum(v['either_certified']['count'] for v in self.data['static_inversions'])
        reachability=fraction(certified_count,inversion_count)
        flags={}
        for name,result in arms.items():
            neg_count=sum(v['probabilities']['display']['populations']['negative']['upper']['count'] for v in result['pairs'])
            negatives=sum(v['probabilities']['display']['populations']['negative']['upper']['denominator'] for v in result['pairs'])
            flags[name]=dict(unreachable_inversions=None if not inversion_count else certified_count/inversion_count>.1,
                negative_upper_q_clamp=neg_count/negatives>.1,
                near_cap_components=result['near_cap_components']['fraction']>.1,
                abs_T_gt3=result['abs_T_gt3']['fraction']>.1,
                negative_competition=result['negative_competition']['fraction']>.25)
        self.data['checkpoints'][str(u)]=dict(successful_updates=u,arms=arms,flags=flags,
            cap_certified_inversions=reachability,
            state_invariance_sha256=before,source_population='Registered training-support diagnostic/calibration only')

    def state_dict(self):
        if not self.bound or self.pending is not None:raise RuntimeError('Only a bound committed observer can serialize')
        self.check_packs()
        return cpu_copy(self.data)

    def load_state_dict(self,state,*,successful_updates):
        self.check_packs()
        expected={k:self.data[k] for k in ('schema','identity','stage','selected_endpoint','fixed_packs_sha256','arms','encoder_names')}
        if (state is None or type(successful_updates) is not int or not 0<=successful_updates<=self.data['selected_endpoint']
            or any(state[k]!=v for k,v in expected.items()) or state['successful_updates']!=successful_updates):
            raise ValueError('P4 observer resume identity/cursor/packs differ')
        u=successful_updates;endpoint=self.data['selected_endpoint'];stage=self.data['stage'];last=0
        def finite(value):return isinstance(value,(float,int)) and math.isfinite(value)
        for window in state['windows']:
            end=min(last+1024,endpoint)
            if (window['start']!=last or window['end']!=end or end>u
                or window['count']!=end-last or window['successful_count']!=end-last
                or window['attempted_count']!=end-last or window['final_partial']!=(end-last<1024)
                or tuple(window['losses'])!=self.arm_names):
                raise ValueError('Observer windows are not the complete contiguous accepted cadence')
            lr0=.001 if stage=='warm' else components.residual_learning_rate(last,warmup_steps=0)
            lr1=.001 if stage=='warm' else components.residual_learning_rate(end-1,warmup_steps=0)
            if any(window[k]!=v for k,v in dict(lr_first=lr0,lr_last=lr1,lr_min=lr1,lr_max=lr0).items()):
                raise ValueError('Observer LR windows differ from successful schedule')
            for values in window['losses'].values():
                if set(values)!={'loss','display','latent'} or not all(finite(v) for v in values.values()):
                    raise ValueError('Invalid complete observer loss means')
            last=end
        expected_last=u if u==endpoint else 1024*(u//1024)
        window=state['active_window'];n=u-last
        if (last!=expected_last or window['start']!=last or window['attempted_start']!=last or not 0<=n<1024
            or len(window['learning_rates'])!=n or tuple(window['losses'])!=self.arm_names
            or any(len(values)!=n for values in window['losses'].values())):
            raise ValueError('Observer active window/cursor omits or duplicates updates')
        expected_rates=[.001 if stage=='warm' else components.residual_learning_rate(i,warmup_steps=0) for i in range(last,u)]
        if window['learning_rates']!=expected_rates:raise ValueError('Active-window applied learning rates differ from schedule')
        for values in window['losses'].values():
            for value in values:
                if set(value)!={'loss','display','latent'} or not all(finite(v) for v in value.values()):
                    raise ValueError('Active-window loss schema/finiteness differs')
        expected_gradient=[(i,name) for i in range(1023,u,1024) for name in self.arm_names]
        if u==endpoint and endpoint%1024:expected_gradient.extend((endpoint-1,name) for name in self.arm_names)
        if [(v['index'],v['arm']) for v in state['gradient_norms']]!=expected_gradient:
            raise ValueError('Required encoder-gradient observations omitted or duplicated')
        for value in state['gradient_norms']:
            if tuple(value['blocks'])!=self.encoder_names[value['arm']] or any(not finite(v) or v<0 for v in value['blocks'].values()):
                raise ValueError('Incomplete encoder-block gradient norms')
        indices=[] if stage=='warm' else [i for begin,end in [(0,16),(79984,80000),(161535,161551)] for i in range(begin,min(end,u))]
        if [v['index'] for v in state['actual_steps']]!=indices:
            raise ValueError('Required actual-step observations omitted or duplicated')
        for value in state['actual_steps']:
            if tuple(value['measured'])!=self.arm_names or not isinstance(value['invariance_sha256'],str) or len(value['invariance_sha256'])!=64:
                raise ValueError('Incomplete actual-step arm/invariance evidence')
            for name,blocks in value['measured'].items():
                if tuple(blocks)!=self.encoder_names[name]:raise ValueError('Actual-step encoder-block roster differs')
                for block in blocks.values():
                    if set(block)!={'display_gradient_dot_actual_delta','actual_delta_norm'} or not all(finite(v) for v in block.values()):
                        raise ValueError('Incomplete actual-step block arithmetic')
        checkpoints=[] if stage=='warm' else [0]+([80000] if u>=80000 else [])+([endpoint] if u==endpoint and endpoint!=80000 else [])
        if set(state['checkpoints'])!={str(i) for i in checkpoints}:
            raise ValueError('Required complete checkpoint diagnostics omitted or duplicated')
        if stage=='warm':
            if state['static_inversions'] is not None:raise ValueError('Unexpected residual diagnostics on warm stage')
        else:
            inversions=state['static_inversions']
            if not isinstance(inversions,list) or [v['pack'] for v in inversions]!=list(range(16)):
                raise ValueError('Required source-verified inversion packs missing')
            for value in inversions:
                if value['total']!=14746 or value['source_verified']+value['source_ties']+value['other_source_order']!=14746:
                    raise ValueError('Inversion diagnostic denominators differ')
                for key in ('source_qn','source_qb','parent_gap','box_gap','inversion_mask'):
                    tensor=value[key]
                    if tensor.shape!=(14746,) or tensor.dtype!=(torch.bool if key=='inversion_mask' else torch.float64):
                        raise ValueError('Incomplete inversion diagnostic arrays')
                if int(value['inversion_mask'].sum())!=value['parent_inversions']:raise ValueError('Inversion mask/denominator differs')
                for key in ('ball_certified','box_certified','either_certified'):
                    item=value[key]
                    if item!=fraction(item['count'],value['parent_inversions']) or not 0<=item['count']<=value['parent_inversions']:
                        raise ValueError('Invalid complete or empty certificate denominator')
        required={'component_utilization','norm_utilization','raw_T','state1_parent_equal_rows','state1_parent_equal_components',
            'near_cap_components','near_cap_norm','abs_T_gt3','exact_parent_s0','code_collisions','source_collisions','output_collisions',
            'jacobians','pairs','negative_competition','undefined_gradient_cosines','coordinates','code'}
        for key,checkpoint in state['checkpoints'].items():
            if checkpoint['successful_updates']!=int(key) or tuple(checkpoint['arms'])!=self.arm_names or tuple(checkpoint['flags'])!=self.arm_names:
                raise ValueError('Checkpoint diagnostic arm/cursor roster differs')
            for name,value in checkpoint['arms'].items():
                if not required<=set(value) or not value['exact_parent_s0'] or value['rows']!=self.rows:
                    raise ValueError('Required fixed-row diagnostic omitted')
                if [j['row'] for j in value['jacobians']]!=list(range(min(16,self.rows))):raise ValueError('Exact Jacobian panel omitted')
                if [v['pack'] for v in value['pairs']]!=list(range(16)):raise ValueError('Fixed gradient/probability pack omitted')
                for pair in value['pairs']:
                    if tuple(pair['encoder_gradients'])!=self.encoder_names[name] or set(pair['probabilities'])!={'display','latent'}:
                        raise ValueError('Complete diagnostic gradient/probability roster differs')
                    for values in pair['probabilities'].values():
                        if values['raw_probability'].shape!=(16384,) or set(values['populations'])!={'positive','negative'}:
                            raise ValueError('Complete diagnostic probability evidence missing')
        self.data=cpu_copy(state);self.pending=None
