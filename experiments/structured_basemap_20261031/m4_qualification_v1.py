"""UNADMITTED M4 bundle, diversification, fork and selector fixtures.

Synthetic optimizer state uses two actual updates and a labeled fictitious
global cursor solely to exercise the fork interface. It is not an8192-update
fit or corpus exposure evidence. No source or utility labels are loaded.
"""
from __future__ import annotations

import copy
import math
import struct

import torch

from . import m4_components_v1 as model


def require(value,message):
    if not bool(value):raise AssertionError(message)


def close(actual,expected,message,*,rtol=3e-5,atol=3e-7):
    require(torch.isfinite(actual).all() and torch.isfinite(expected).all(),message+' nonfinite')
    require(torch.allclose(actual,expected,rtol=rtol,atol=atol),message)


def rejects(function,message):
    try:function()
    except (ValueError,FloatingPointError):return
    raise AssertionError(message)


def same_state(left,right,*,disjoint=False):
    if isinstance(left,torch.Tensor):
        require(isinstance(right,torch.Tensor) and torch.equal(left,right),'State tensor differs')
        if disjoint and left.numel():require(left.data_ptr()!=right.data_ptr(),'Fork state tensor aliases')
    elif isinstance(left,dict):
        require(left.keys()==right.keys(),'State keys differ')
        for key in left:same_state(left[key],right[key],disjoint=disjoint)
    elif isinstance(left,(list,tuple)):
        require(type(left)==type(right) and len(left)==len(right),'State sequence differs')
        for a,b in zip(left,right):same_state(a,b,disjoint=disjoint)
    else:require(left==right,'State scalar differs')


def check_fork_and_counts(device):
    bank=model.CoordinateBank('bank');wide=model.CoordinateBank('wide');selectors=model.paired_selectors()
    counts=dict(bank=sum(p.numel() for p in bank.parameters()),wide=sum(p.numel() for p in wide.parameters()),
                linear=sum(p.numel() for p in selectors['I_linear'].parameters()),mlp=sum(p.numel() for p in selectors['I_mlp'].parameters()))
    require(counts==dict(bank=417936,wide=417840,linear=243,mlp=5379),'M4 active parameter counts changed')
    for suffix in ('linear','mlp'):same_state(selectors['I_'+suffix].state_dict(),selectors['D_'+suffix].state_dict(),disjoint=True)
    bank.to(device);opt=model.optimizer(bank,'geometry')
    features=torch.sin(torch.arange(32*64,device=device,dtype=torch.float32)*.071).reshape(32,64)
    owners=torch.arange(32,device=device)%16
    for selected in (torch.arange(32,device=device),torch.tensor([0,1,16,17],device=device)):
        opt.zero_grad(set_to_none=True);loss=bank(features[selected],owners[selected]).square().mean();loss.backward()
        torch.nn.utils.clip_grad_norm_(bank.parameters(),10.,error_if_nonfinite=True);opt.step()
    steps=sorted({int(value['step']) for value in opt.state.values()})
    require(steps==[1,2],'Unequal per-owner optimizer-step witness is uninformative')
    schedule=dict(horizon=32768,committed_updates=8192,nested=dict(marker=[1,2]))
    events=dict(next_update=8192,cursor=dict(cycle=[3,4]))
    branches=model.fork_banks(bank,opt,committed_updates=8192,schedule=schedule,event_state=events,numerical=model.numerical_configuration())
    for name,branch in branches.items():
        same_state(bank.state_dict(),branch['model'].state_dict(),disjoint=True)
        same_state(opt.state_dict(),branch['optimizer'].state_dict(),disjoint=True)
        same_state(schedule,branch['schedule']);same_state(events,branch['event_state'])
        same_state(model.numerical_configuration(),branch['numerical'])
        require([id(p) for group in branch['optimizer'].param_groups for p in group['params']]==[id(p) for p in branch['model'].parameters()],'Fork optimizer is not attached to its own ordered model parameters')
        require(branch['inherited_updates']==8192 and branch['new_required_updates']==24576,'Fork horizon changed')
    same_state(branches['I']['model'].state_dict(),branches['D']['model'].state_dict(),disjoint=True)
    same_state(branches['I']['optimizer'].state_dict(),branches['D']['optimizer'].state_dict(),disjoint=True)
    branches['I']['event_state']['cursor']['cycle'][0]=-1
    require(events['cursor']['cycle'][0]==3 and branches['D']['event_state']['cursor']['cycle'][0]==3,'Fork event state aliases')
    branches['I']['schedule']['nested']['marker'][0]=-1
    require(schedule['nested']['marker'][0]==1 and branches['D']['schedule']['nested']['marker'][0]==1,'Fork schedule aliases')
    branches['I']['numerical']['amp']=True
    require(not model.numerical_configuration()['amp'] and not branches['D']['numerical']['amp'],'Fork numerical configuration aliases')
    bad=model.numerical_configuration();bad['amp']=True
    rejects(lambda:model.fork_banks(bank,opt,committed_updates=8192,schedule=schedule,event_state=events,numerical=bad),'Changed numerical policy accepted')
    rejects(lambda:model.fork_banks(bank,opt,committed_updates=8191,schedule=schedule,event_state=events,numerical=model.numerical_configuration()),'Wrong fork horizon accepted')
    fresh=model.optimizer(wide,'refinement');require(not fresh.state,'Refinement optimizer is not fresh')
    with torch.no_grad():
        whole=bank(features,owners)
        for view in range(3):
            selected=bank.selected(features,owners,torch.full_like(owners,view))
            require(torch.equal(selected,whole[:,view]),'Selected view changed its whole-scene coordinate function')
    require(model.learning_rate(0,'features')==1e-4/512 and model.learning_rate(0,'geometry')==1e-3/512,'Warmup changed')
    require(model.learning_rate(8192,'geometry')<model.learning_rate(512,'geometry'),'Fork schedule silently restarts')
    return dict(parameters=counts,actual_optimizer_updates=2,synthetic_global_fork_cursor=8192,
                copied_per_parameter_steps=steps,models_moments_schedule_events_copied=True,whole_named_view_parity=True,
                scope='Synthetic state-copy test only; actual8192 common fit/exposure and atomic durable fork remain external obligations.')


def f32(value):return struct.unpack('<f',struct.pack('<f',value))[0]


def bundle(refinement):
    left=[];right=[];target=[];slots=[];kind=[];counts=[]
    for slot in range(32):
        count=15 if refinement else 1+slot%15;counts.append(count)
        for j in range(count):
            left.append(slot);right.append((slot*13+j*7+1)%97);target.append(1. if refinement else f32((j%5)/4));slots.append(slot);kind.append(True)
        for j in range(3*count):
            left.append(slot);right.append((slot*11+j*17+5)%97);target.append(0.);slots.append(slot);kind.append(False)
    return left,right,target,slots,kind,counts


def scalar_bundle(coordinates,events):
    left,right,target,slots,kind,counts=events;views=len(coordinates[0]);loss=[[0.]*views for _ in range(32)];derivatives=[]
    lower=f32(1e-7);upper=f32(1-1e-7)
    for a,b,y,slot in zip(left,right,target,slots):
        derivative=[]
        for view in range(views):
            delta=[coordinates[a][view][j]-coordinates[b][view][j] for j in range(3)]
            squared=math.fsum(v*v for v in delta);raw=1/(1+squared);q=min(upper,max(lower,raw))
            loss[slot][view]+=(-y*math.log(q)-(1-y)*math.log1p(-q))/(4*counts[slot])
            if raw<=lower or raw>=upper:derivative.append([0.]*3)
            else:
                scale=(1/(1+squared)-(1-y)/squared)/(4*counts[slot])
                derivative.append([2*v*scale for v in delta])
        derivatives.append(derivative)
    return loss,derivatives


def check_bundle_objective(device,refinement):
    value=torch.tensor([[[math.sin(row*.73+view*.61+dim*1.3)*1.2 for dim in range(3)] for view in range(3)] for row in range(97)],dtype=torch.float32)
    tape=bundle(refinement);left,right,target,slots,kind,counts=tape
    oracle,derivatives=scalar_bundle(value.tolist(),tape)
    native=[torch.tensor(v,dtype=dtype,device=device) for v,dtype in zip(tape,(torch.int64,torch.int64,torch.float32,torch.int64,torch.bool,torch.int64))]
    results=[]
    for diversified in (False,True):
        coordinates=value.to(device).clone().requires_grad_()
        per_anchor=model.anchor_losses(coordinates,*native,refinement=refinement)
        close(per_anchor,torch.tensor(oracle,device=device),'Independent per-anchor multiplicity/soft-label BCE',rtol=5e-5,atol=5e-6)
        actual,weights=model.bank_objective(per_anchor,diversified=diversified)
        expected=0.;oracle_weights=[]
        for row in oracle:
            if diversified:
                minimum=min(row);exp=[math.exp(-(v-minimum)/.1) for v in row];total=math.fsum(exp)
                softmin=minimum-.1*math.log(total/3)
                expected+=(.8*softmin+.2*math.fsum(row)/3)/32
                oracle_weights.append([.8*v/total+.2/3 for v in exp])
            else:expected+=math.fsum(row)/96;oracle_weights.append([1/3]*3)
        grad=[[[0.]*3 for _ in range(3)] for _ in range(97)]
        for a,b,slot,derivative in zip(left,right,slots,derivatives):
            for view in range(3):
                for dim in range(3):
                    contribution=derivative[view][dim]*oracle_weights[slot][view]/32
                    grad[a][view][dim]+=contribution;grad[b][view][dim]-=contribution
        got=torch.autograd.grad(actual,coordinates)[0];expected_grad=torch.tensor(grad,dtype=torch.float32,device=device)
        close(weights,torch.tensor(oracle_weights,device=device),'Diversification objective derivative weights',rtol=8e-5,atol=5e-6)
        require(bool((weights>=.2/3-1e-7).all()),'A view has lost the nonzero mean-loss gradient floor')
        require(abs(float(actual)-expected)<8e-6,'Bundle-level mean/softmin scalar objective differs')
        close(got,expected_grad,'Bundle/view/occurrence gradient differs',rtol=8e-4,atol=6e-5)
        results.append(dict(diversified=diversified,loss_absolute_error=abs(float(actual)-expected),gradient_maximum_absolute_error=float((got-expected_grad).abs().max())))
    incorrect=native[5].clone();incorrect[0]=2 if not refinement else 14
    rejects(lambda:model.anchor_losses(value.to(device),*native[:5],incorrect,refinement=refinement),'Changed per-anchor dose accepted')
    return dict(refinement=refinement,events=len(left),positive_counts=counts,comparisons=results,
                gradient_relative_tolerance=8e-4,gradient_absolute_tolerance=6e-5,scalar_absolute_tolerance=8e-6)


def check_wide_refinement(device):
    wide=model.CoordinateBank('wide').to(device)
    features=torch.sin(torch.arange(97*64,dtype=torch.float32,device=device)*.071).reshape(97,64)
    owners=torch.arange(97,device=device)%16
    bank=wide(features,owners)
    require(bank.shape==(97,1,3),'Wide control is not one full3D view per owner')
    coordinates=bank[:,0];tape=bundle(True);left,right,target,slots,kind,counts=tape
    native=[torch.tensor(v,dtype=dtype,device=device) for v,dtype in zip(tape,(torch.int64,torch.int64,torch.float32,torch.int64,torch.bool,torch.int64))]
    per_anchor=model.anchor_losses(coordinates,*native,refinement=True)
    require(per_anchor.shape==(32,1),'Wide refinement accidentally includes three bank views')
    actual=per_anchor.mean()
    require(bool(torch.isfinite(actual)),'Actual wide refinement loss is nonfinite')
    got=torch.autograd.grad(actual,coordinates,retain_graph=True)[0]
    require(bool(torch.isfinite(got).all()) and bool((got!=0).any()),'Actual wide coordinate gradient is inactive or nonfinite')
    actual.backward()
    for owner,heads in enumerate(wide.owners):
        for name,layer in heads[0].named_modules():
            if isinstance(layer,torch.nn.Linear):
                parameters=list(layer.parameters())
                require(all(p.grad is not None and bool(torch.isfinite(p.grad).all()) for p in parameters) and any(bool((p.grad!=0).any()) for p in parameters),'Wide control path is inactive: '+str(owner)+'/'+name)
    # Independent real-arithmetic checks use controlled separated coordinates.
    # At arbitrary initialized W distances, FP32 q rounding makes 1-q suffer
    # relative O(u/s) error. That is not an invalid native backward, so those
    # outputs above test actual model activity, not an unjustified tight oracle.
    controlled=torch.tensor([[math.sin(row*.73+dim*1.3)*1.2 for dim in range(3)] for row in range(97)],dtype=torch.float32,device=device,requires_grad=True)
    oracle,derivatives=scalar_bundle(controlled.detach().cpu()[:,None,:].tolist(),tape)
    controlled_losses=model.anchor_losses(controlled,*native,refinement=True)
    controlled_mean=controlled_losses.mean();expected=math.fsum(row[0] for row in oracle)/32
    gradient=[[0.]*3 for _ in range(97)]
    for a,b,slot,derivative in zip(left,right,slots,derivatives):
        for dim in range(3):
            value=derivative[0][dim]/32;gradient[a][dim]+=value;gradient[b][dim]-=value
    controlled_gradient=torch.autograd.grad(controlled_mean,controlled)[0];want=torch.tensor(gradient,dtype=torch.float32,device=device)
    close(controlled_losses,torch.tensor(oracle,device=device),'Controlled single-view per-anchor refinement loss',rtol=5e-5,atol=5e-6)
    require(abs(float(controlled_mean)-expected)<8e-6,'Controlled one-view refinement scalar mean differs')
    close(controlled_gradient,want,'Controlled one-view refinement coordinate gradient',rtol=8e-4,atol=6e-5)
    return dict(views=1,positive_slots_per_anchor=15,negative_slots_per_anchor=45,anchor_count=32,
                all_owner_affine_groups_active=True,actual_model_loss=float(actual),
                controlled_scalar_absolute_error=abs(float(controlled_mean)-expected),
                controlled_coordinate_gradient_maximum_absolute_error=float((controlled_gradient-want).abs().max()),
                scalar_absolute_tolerance=8e-6,gradient_relative_tolerance=8e-4,gradient_absolute_tolerance=6e-5,
                scope='Actual W forward/backward activity plus independent one-view arithmetic on separated synthetic coordinates.')


def check_diversification_boundary(device):
    losses=torch.full((32,3),100.,device=device,requires_grad=True)
    independent,_=model.bank_objective(losses,diversified=False);diverse,weights=model.bank_objective(losses,diversified=True)
    close(diverse,independent,'Equal-view softmin normalization',rtol=0.,atol=1e-5)
    gradient=torch.autograd.grad(diverse,losses)[0]
    # At logits-1000, FP32 logsumexp spacing is about6.1e-5. The
    # exp(logit-logsumexp) reverse can inherit that relative rounding error.
    close(gradient,torch.full_like(losses,1/96),'Large equal-view derivative weights',rtol=5e-5,atol=3e-7)
    small=torch.zeros((32,3),device=device,requires_grad=True)
    small_value,_=model.bank_objective(small,diversified=True)
    small_gradient=torch.autograd.grad(small_value,small)[0]
    close(small_gradient,torch.full_like(small,1/96),'Small equal-view derivative weights',rtol=1e-6,atol=1e-8)
    shifted=losses.detach()+37.;shifted_value,_=model.bank_objective(shifted,diversified=True)
    close(shifted_value-diverse.detach(),torch.tensor(37.,device=device),'Loss offset invariance',rtol=0,atol=2e-5)
    return dict(large_equal_losses=True,normalized_softmin_offset=True,mean_gradient_floor=True,
                large_loss_gradient_tolerance=dict(relative=5e-5,absolute=3e-7),
                small_loss_gradient_tolerance=dict(relative=1e-6,absolute=1e-8))


def check_selectors(device):
    owners=torch.tensor([0,0,0,3,3,15],device=device)
    predictions=torch.tensor([[0.,.01,.005],[0.,.01,.005],[.2,.6,.6],[.4,.6,.5],[.4,.5,.6],[.8,.9,.2]],device=device)
    predictions[1,1]=torch.nextafter(predictions[1,1],predictions.new_tensor(float('inf')))
    defaults=torch.zeros(16,dtype=torch.int64,device=device);defaults[3]=2;defaults[15]=2
    counts=torch.ones(16,dtype=torch.int64,device=device);counts[15]=0
    selected,detail=model.select_view(predictions,owners,defaults,counts)
    require(torch.equal(selected,torch.tensor([0,1,1,1,2,0],device=device)),'Strict.01 threshold, tie/default or empty-fit behavior changed')
    utility=torch.tensor([[.3,.4,.4],[.5,.4,.4],[.2,.6,.1]],dtype=torch.float64,device=device)
    fit_owners=torch.tensor([0,0,3],device=device)
    choice,fit_count,means=model.fixed_choices(utility,fit_owners,kind='selector_fit')
    require(int(choice[0])==0 and int(choice[3])==1 and int(choice[15])==0,'Fit-only mean utility tie/default changed')
    require(int(fit_count[15])==0,'Empty-fit owner flag lost')
    wide_choice,wide_count,_=model.fixed_choices(utility[:,:2],fit_owners,kind='wide_calibration')
    require(int(wide_count[15])==0 and int(wide_choice[15])==0,'Empty wide-calibration owner flag lost')
    rejects(lambda:model.fixed_choices(utility,fit_owners,kind='wide_calibration'),'Three-view selector labels accepted as wide-calibration comparison')
    proposed=torch.linspace(.02,.98,384,device=device).reshape(128,3).requires_grad_();labels=torch.flip(proposed.detach(),dims=(0,))
    loss=model.selector_loss(proposed,labels);gradient=torch.autograd.grad(loss,proposed)[0]
    close(gradient,2*(proposed.detach()-labels)/384,'Selector all-query/all-view mean gradient',rtol=1e-6,atol=1e-9)
    for kind in ('linear','mlp'):
        selector=model.UtilitySelector(kind).to(device);features=torch.ones((128,64),device=device)*.1;owner_ids=torch.arange(128,device=device)%16
        outputs=selector(features,owner_ids);model.selector_loss(outputs,labels).backward()
        require(all(p.grad is not None and bool(torch.isfinite(p.grad).all()) for p in selector.parameters()),'Selector path lacks finite gradients')
        require(any(bool((p.grad!=0).any()) for p in selector.parameters()),'Selector has no activity')
        with torch.no_grad():selector.layers[0].weight[0,0]=float('inf')
        rejects(lambda:selector(features,owner_ids),'Sigmoid concealed nonfinite selector affine state')
    return dict(strict_threshold_and_nextafter=True,lowest_index_ties=True,missing_fit_forces_zero=True,
                fit_and_wide_calibration_roles_distinct=True,selector_mse_gradient=True,pre_sigmoid_nonfinite_rejected=True)


def qualify(device):
    device=torch.device(device)
    return dict(status='passed',backend=str(device),fork=check_fork_and_counts(device),
                geometry_bundle=check_bundle_objective(device,False),refinement_bundle=check_bundle_objective(device,True),
                wide_refinement=check_wide_refinement(device),diversified_boundary=check_diversification_boundary(device),selectors=check_selectors(device),
                actual_optimizer_updates=2,conservative_optimizer_update_equivalents=16,
                scope='Synthetic primitive qualification only. Charge16 update equivalents per invocation inside the card first-probe200-update aggregate (CPU plus CUDA consumes32); failures/repeats and all setup/teardown also count. No source/truth/selector-role producer, full-scene scoring wrapper, actual common fit/fork, complete continuation or full-card cost is qualified.')
