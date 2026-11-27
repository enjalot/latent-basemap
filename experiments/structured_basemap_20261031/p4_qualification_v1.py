"""UNADMITTED synthetic P4 numerical qualification; no data discovery/CLI.

This cannot substitute for the exact inherited parent, training calibration,
counter-event replay, full-shaped pilots or complete three-arm cost admission.
"""
from __future__ import annotations

import copy
import math
from types import SimpleNamespace

import torch

from basemap.pumap.parametric_umap.core import ParametricUMAP
from basemap.pumap.parametric_umap.models.mlp import ResidualBottleneckMLP
from . import p4_components_v1 as components


def require(condition,message):
    if not bool(condition):raise AssertionError(message)


def close(actual,expected,message,*,atol=2e-7,rtol=2e-5):
    require(torch.isfinite(actual).all() and torch.isfinite(expected).all(),message+' nonfinite')
    require(torch.allclose(actual,expected,atol=atol,rtol=rtol),message)


def must_fail(function,label):
    try:function()
    except (ValueError,TypeError,FloatingPointError):return label
    raise AssertionError('Invalid P4 input accepted: '+label)


def pair_fixture(device):
    generator=torch.Generator(device='cpu').manual_seed(142857)
    x=torch.randn((17,768),generator=generator).to(device)*.1
    h=torch.randn((17,768),generator=generator).to(device)*.1
    y0=torch.randn((17,3),generator=generator).to(device)*.2
    left=torch.tensor([0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15],device=device)
    right=torch.tensor([1,2,3,4,5,6,7,8,16,15,14,13,12,11,10,9],device=device)
    labels=torch.tensor([1.]*4+[0.]*12,device=device)
    return x,h,y0,left,right,labels


def check_gradient_intervention(device):
    x,h,y0,left,right,labels=pair_fixture(device)
    warm=components.BottleneckResidual(1.).to(device);joint,control=components.clone_joint_and_control(warm)
    jloss,j=components.objective(joint,x,h,y0,left,right,labels,latent_length=1.,stage='residual')
    closs,c=components.objective(control,x,h,y0,left,right,labels,latent_length=1.,stage='residual')
    require(torch.equal(j['coordinates'],c['coordinates']) and torch.equal(j['code'],c['code']),'J/C forward functions differ at common start')
    require(torch.equal(jloss,closs),'J/C scalar objectives differ at common start')
    enc_named=list(joint.encoder.named_parameters());enc=[v for _,v in enc_named]
    display_gradient=torch.autograd.grad(j['display_loss'],enc,retain_graph=True)
    latent_gradient=torch.autograd.grad(j['latent_loss'],enc,retain_graph=True)
    control_display_gradient=torch.autograd.grad(c['display_loss'],list(control.encoder.parameters()),allow_unused=True,retain_graph=True)
    require(all(g is None for g in control_display_gradient),'C display loss retains an encoder path')
    jnamed=list(joint.named_parameters());cnamed=list(control.named_parameters())
    jgrad=dict(zip([k for k,_ in jnamed],torch.autograd.grad(jloss,[p for _,p in jnamed])))
    cgrad=dict(zip([k for k,_ in cnamed],torch.autograd.grad(closs,[p for _,p in cnamed])))
    require(sum(float(g.square().sum()) for g in display_gradient)>1e-16,'Synthetic display gradient did not reach J encoder')
    require(sum(float(g.square().sum()) for g in latent_gradient)>1e-16,'Synthetic latent gradient is uninformative')
    for (name,_),display,latent in zip(enc_named,display_gradient,latent_gradient):
        close(cgrad['encoder.'+name],.1*latent,'C encoder differs from weighted continuing latent gradient')
        close(jgrad['encoder.'+name],display+.1*latent,'J encoder lacks additive display path')
    for name in jgrad:
        if not name.startswith('encoder.'):
            close(jgrad[name],cgrad[name],'J/C display decoder gradients differ')
    # R's auxiliary head must receive no display gradient; its input layer does.
    direct=components.DirectResidual(1.).to(device)
    _,r=components.objective(direct,x,h,y0,left,right,labels,latent_length=1.,stage='residual')
    auxiliary=torch.autograd.grad(r['display_loss'],list(direct.auxiliary.parameters()),allow_unused=True,retain_graph=True)
    require(all(g is None for g in auxiliary),'R display unexpectedly traverses its auxiliary bottleneck')
    input_grad=torch.autograd.grad(r['display_loss'],list(direct.input.parameters()))
    require(sum(float(g.square().sum()) for g in input_grad)>1e-16,'R display bypassed shared input features')
    for model in (joint,control,direct):
        overview,code,raw=model(x,h,y0,scale=0)
        require(overview is y0 and code is None and raw is None,'s=0 does not return parent directly')
        y,_,_=model(x,h,y0)
        require(bool(((y-y0).abs()<=1/math.sqrt(3)+1e-7).all()),'Component movement cap violated')
    previous_code=control.latent(x,h).detach().clone()
    previous_encoder={k:v.detach().clone() for k,v in control.encoder.state_dict().items()}
    optimizer=components.fresh_optimizer(control,'residual');optimizer.zero_grad(set_to_none=True)
    update_loss,_=components.objective(control,x,h,y0,left,right,labels,latent_length=1.,stage='residual')
    update_loss.backward();optimizer.step()
    with torch.no_grad():
        _,updated_code,_=control(x,h,y0);recomputed_code=control.latent(x,h)
    require(torch.equal(updated_code,recomputed_code),'C does not recompute its current code after a residual update')
    require(not torch.equal(previous_code,updated_code),'C residual latent update did not change its code')
    require(any(not torch.equal(value,previous_encoder[key]) for key,value in control.encoder.state_dict().items()),'C encoder stayed frozen after nonzero latent gradient')
    return dict(joint_count=sum(p.numel() for p in joint.parameters()),
                direct_count=sum(p.numel() for p in direct.parameters()),
                identical_start=True,display_only_stop=True,continuing_control_latent_gradient=True,
                direct_display_bypasses_auxiliary=True,overview_exact=True,control_code_changed_and_recomputed=True)


def check_warm_and_reset(device):
    x,h,y0,left,right,labels=pair_fixture(device);result={}
    for name,model in [('joint',components.BottleneckResidual(1.)),('direct',components.DirectResidual(1.))]:
        model=model.to(device);original={k:v.detach().clone() for k,v in model.state_dict().items()}
        latent_ids={id(p) for p in model.latent_parameters()};latent_names={k for k,p in model.named_parameters() if id(p) in latent_ids}
        optimizer=components.fresh_optimizer(model,'warm')
        optimizer_ids={id(p) for group in optimizer.param_groups for p in group['params']}
        require(optimizer_ids==latent_ids,'Warm optimizer includes display parameters or omits latent parameters')
        loss,_=components.objective(model,x,h,y0,left,right,labels,latent_length=1.,stage='warm')
        loss.backward();optimizer.step()
        after=model.state_dict()
        require(any(not torch.equal(after[k],original[k]) for k in latent_names),'Warm fixture did not update representation')
        for key in original:
            if key not in latent_names:require(torch.equal(after[key],original[key]),'Warm start changed a display block or state')
        if name=='joint':
            joint,control=components.clone_joint_and_control(model)
            for key,value in joint.state_dict().items():require(torch.equal(value,control.state_dict()[key]),'Post-warm J/C clone differs')
            reset_models=(joint,control)
        else:reset_models=(model,)
        for reset in reset_models:
            fresh=components.fresh_optimizer(reset,'residual')
            require(not fresh.state_dict()['state'],'Warm optimizer moments carried into residual stage')
            require({id(p) for g in fresh.param_groups for p in g['params']}=={id(p) for p in reset.parameters()},'Residual optimizer omits trainable weights')
        result[name]=dict(display_unchanged=True,representation_updated=True,all_residual_states_fresh=True)
    return result


def check_parent_and_initialization(device):
    native=ResidualBottleneckMLP(768,1024,3,num_layers=3).to(device).eval()
    wrapped=components.FrozenParent(native);wrapped.train(True)
    x=pair_fixture(device)[0]
    native_neck=[]
    hook=native.up.register_forward_pre_hook(lambda module,args:native_neck.append(args[0].detach().clone()))
    try:
        with torch.no_grad():expected=native(x)
    finally:hook.remove()
    # No external no-grad wrapper: the module itself must detach both outputs.
    differentiable_input=x.detach().clone().requires_grad_()
    actual,neck=wrapped(differentiable_input)
    require(torch.equal(expected,actual),'Extracting native neck changed parent coordinates')
    require(len(native_neck)==1 and torch.equal(neck,native_neck[0]),'P4 H differs from the actual native pre-up activation')
    require(neck.shape==(17,768) and not neck.requires_grad and not actual.requires_grad,'Frozen parent exposes backward graph')
    require(not wrapped.training and not native.training and all(not p.requires_grad for p in native.parameters()),'Parent ceased being frozen/eval')
    result={}
    for name,model,count in [('joint',components.BottleneckResidual(1.),338339),('direct',components.DirectResidual(1.),337297)]:
        require(sum(p.numel() for p in model.parameters())==count,'P4 active parameter count differs')
        require(torch.count_nonzero(model.display.state_last.weight)==0 and torch.count_nonzero(model.display.state_last.bias)==0,'Initial FiLM differs from identity')
        require(torch.count_nonzero(model.display.output.weight)>0 and torch.count_nonzero(model.display.output.bias)==0,'Display readout initialization changed')
        for module in model.modules():
            if isinstance(module,torch.nn.Linear) and module.bias is not None:require(torch.count_nonzero(module.bias)==0,'Nonzero declared initial bias')
        result[name]=dict(parameters=count,initial_film_identity=True,nonzero_readout=True)
    rejected=[]
    for label,kwargs in [('wrong-output',dict(output_dim=2)),('wrong-width',dict(hidden_dim=512)),
                         ('wrong-blocks',dict(num_layers=2)),('wrong-neck',dict(neck_fraction=.5)),
                         ('wrong-input',dict(input_dim=767))]:
        config=dict(input_dim=768,hidden_dim=1024,output_dim=3,num_layers=3);config.update(kwargs)
        rejected.append(must_fail(lambda:components.FrozenParent(ResidualBottleneckMLP(**config)),label))
    rejected.append(must_fail(lambda:components.FrozenParent(torch.nn.Linear(768,3)),'wrong-class'))
    result['synthetic_parent']=dict(exact_output=True,exact_native_pre_up_activation=True,neck_width=768,
                                    rejected=rejected,parent_parameters=sum(p.numel() for p in native.parameters()),
                                    scope='Synthetic parent architecture only; no inherited checkpoint was loaded.')
    return result


def check_event_mean(device):
    coordinates=torch.tensor([[.1,.2,.3],[.7,-.1,.4],[-.4,1.,.2],[.2,.5,-.9]],device=device,requires_grad=True)
    left=torch.tensor([0,0,0,1,2,3,2],device=device)
    right=torch.tensor([1,1,1,3,0,1,3],device=device)
    labels=torch.tensor([1.,1.,0.,0.,0.,0.,0.],device=device)
    length=1.7
    actual,_=components.pair_loss(coordinates,left,right,labels,length=length)
    squared=(coordinates[left]-coordinates[right]).square().sum(dim=1)
    length_tensor=torch.tensor(length,dtype=torch.float32,device=device)
    probability=(1/(1+1.9328*(squared/(length_tensor*length_tensor)).pow(.7905))).clamp(1e-7,1-1e-7)
    per_event=-(labels*torch.log(probability)+(1-labels)*torch.log1p(-probability))
    expected=per_event.sum()/7
    gradient=torch.autograd.grad(actual,coordinates,retain_graph=True)[0]
    expected_gradient=torch.autograd.grad(expected,coordinates)[0]
    close(actual,expected,'P4 loss is not the literal ordinary event mean')
    close(gradient,expected_gradient,'P4 event-mean gradient changed multiplicity or class weighting')
    balanced=.5*(per_event[:2].mean()+per_event[2:].mean())
    deduplicated=per_event[torch.tensor([0,2,3,4,5,6],device=device)].mean()
    require(abs(float(expected-balanced))>1e-5 and abs(float(expected-deduplicated))>1e-5,'Event-mean witness fails to distinguish altered reductions')
    return dict(events=7,positives=2,repeated_identical_labeled_pair=True,
                ordinary_mean_and_gradient=True,distinguishes_balancing_and_deduplication=True)


def check_kernel_and_clamp(device):
    ctx=SimpleNamespace(_kernel_exp=1.,a=1.9328,b=.7905,low_dim_kernel='umap',kernel_alpha=1.)
    left=torch.tensor([[0.,0.,0.],[1e-6,0.,0.],[.01,.03,.2],[1.,2.,3.]],device=device,requires_grad=True)
    right=torch.zeros_like(left);labels=torch.zeros(4,device=device)
    q,raw=components.radial_probability(left,right,length=1.)
    expected_raw,_=ParametricUMAP._low_dim_qs(ctx,left,right)
    expected=expected_raw.clamp(min=1e-7,max=1-1e-7)
    require(torch.equal(raw,expected_raw) and torch.equal(q,expected),'FP32 UMAP operation order differs from inspected runtime')
    loss=torch.nn.functional.binary_cross_entropy(q,labels);gradient=torch.autograd.grad(loss,left,retain_graph=True)[0]
    expected_loss=torch.nn.functional.binary_cross_entropy(expected,labels)
    expected_gradient=torch.autograd.grad(expected_loss,left)[0]
    require(torch.equal(gradient,expected_gradient),'Actual FP32 kernel gradient differs from runtime')
    require(torch.isfinite(gradient).all() and torch.count_nonzero(gradient[:2])==0,'Exact zero/tiny upper-clamp plateau is not finite and stationary')
    decoder=components.BottleneckResidual(1.).to(device)
    with torch.no_grad():
        for parameter in decoder.parameters():parameter.zero_()
        decoder.decoder_input.weight[0,0]=1.;decoder.display.output.weight[0,0]=.01
    diagnostics=[]
    for separation,expect_zero in ((.001,True),(1.,False)):
        z=torch.zeros((2,32),device=device);z[1,0]=separation;z.requires_grad_()
        y,_=decoder.decode(torch.zeros((2,3),device=device),z)
        probability,_=components.radial_probability(y[:1],y[1:],length=1.)
        loss=torch.nn.functional.binary_cross_entropy(probability,torch.zeros(1,device=device))
        gradient=torch.autograd.grad(loss,z)[0]
        require(torch.isfinite(gradient).all(),'Actual decoder clamp witness has nonfinite gradient')
        require(bool(torch.count_nonzero(gradient)==0)==expect_zero,'Actual decoder clamp/escape witness changed')
        diagnostics.append(dict(code_separation=separation,display_distance=float(torch.linalg.vector_norm(y[0]-y[1])),
                                negative_loss=float(loss),gradient_norm=float(torch.linalg.vector_norm(gradient))))
    valid=torch.zeros((2,3),device=device);positions=torch.tensor([0],device=device);label=torch.zeros(1,device=device)
    rejected=[]
    for length in (1e20,1e-30,float('nan'),0.):
        rejected.append(must_fail(lambda:components.radial_probability(valid[:1],valid[1:],length=length),'invalid-length-'+str(length)))
    rejected.append(must_fail(lambda:components.radial_probability(valid[:1]+1e20,valid[1:],length=1.),'squared-distance-overflow'))
    for indices in (torch.tensor([-1],device=device),torch.tensor([2],device=device),torch.tensor([.5],device=device)):
        rejected.append(must_fail(lambda:components.pair_loss(valid,indices,positions,label,length=1.),'invalid-endpoint-'+str(indices.dtype)))
    rejected.append(must_fail(lambda:components.pair_loss(valid,positions[:0],positions[:0],label[:0],length=1.),'empty-events'))
    for label_name,parameter in [('state-logits',decoder.display.state_last.bias),('display-logits',decoder.display.output.bias)]:
        saved=parameter.detach().clone()
        with torch.no_grad():parameter.fill_(float('inf'))
        rejected.append(must_fail(lambda:decoder.decode(valid,torch.zeros((2,32),device=device)),label_name))
        with torch.no_grad():parameter.copy_(saved)
    return dict(exact_runtime_kernel_and_gradient=True,module_clamp_and_escape=diagnostics,rejected=rejected)


def run_fixture_suite(device):
    if torch.get_num_threads()!=1:raise ValueError('One numerical library thread required')
    if torch.backends.cuda.matmul.allow_tf32 or torch.backends.cudnn.allow_tf32:raise ValueError('Disable TF32 for FP32 qualification')
    device=torch.device(device)
    return dict(status='passed',initialization=check_parent_and_initialization(device),
                gradient_intervention=check_gradient_intervention(device),warm_and_reset=check_warm_and_reset(device),
                kernel_and_clamp=check_kernel_and_clamp(device),event_mean=check_event_mean(device),
                scope='Synthetic primitive checks only; exact inherited parent, corpus diagnostics, events, serving and full-path costs remain unqualified.')
