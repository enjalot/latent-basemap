"""UNADMITTED native M1 geometry, finite-adjoint and model-path fixtures.

No corpus or source graph is loaded. The old scalar reference is a separate
extracted source artifact; its functions execute only inside an admitted run.
These checks do not establish learned curvature, route quality or useful maps.
"""
from __future__ import annotations

import io
import math

import torch

from . import m1_components_v1 as model
from . import m1_geometry_v1 as geometry
from . import m1_reference_v1 as reference


def require(value,message):
    if not bool(value):raise AssertionError(message)


def close(actual,expected,message,*,rtol=2e-7,atol=2e-9):
    require(torch.isfinite(actual).all() and torch.isfinite(expected).all(),message+' nonfinite')
    require(torch.allclose(actual,expected,rtol=rtol,atol=atol),message)


def rejects(function,message):
    try:function()
    except (ValueError,FloatingPointError):return
    raise AssertionError(message)


def cases():
    result=[]
    for c in (0.,.01,.25,1.):
        result.extend([(c,[0.,0.],[0.,0.]),(c,[0.,0.],[.1,-.2]),(c,[.2,-.1],[0.,0.]),
                       (c,[3.9,0.],[-3.9,0.]),(c,[3.999999,0.],[0.,3.999999]),(c,[.3,.4],[.3,.4])])
        for r in (.0001,.5,3.9):
            for epsilon in (1e-3,1e-7,1e-11,1e-15,1e-17):
                result.extend([(c,[r,0.],[r,epsilon]),(c,[r,0.],[r+epsilon,0.])])
    result.append((.25,[.2]*16,[-.15]*16))
    require(len(result)==145,'Frozen geometry case count changed')
    return result


def native_outputs(p,v,c):
    squared,tangent=geometry.stable_geometry(p,v,c)
    a=tangent.new_tensor(.3)
    for index in range(len(tangent)):a=a+(index+1)*.17*tangent[index]
    toy=a/(1+torch.exp(-a))
    return torch.cat((squared[None],tangent,toy[None]))


def check_native_geometry(device):
    errors=dict(distance_relative=0.,chart_relative=0.,norm_relative=0.,gradient_normalized=0.)
    counts=dict(cases=0,exact_input_coincidences=0,positive_distance_collapses=0,false_distance_nonzero=0,
                fp32_tangent_input_collapses=0,fp32_chart_cast_collapses=0,native_backward_outputs=0)
    for curvature,prototype,value in cases():
        p=torch.tensor(prototype,dtype=torch.float64,device=device,requires_grad=True)
        v=torch.tensor(value,dtype=torch.float64,device=device,requires_grad=True)
        c=torch.tensor(curvature,dtype=torch.float64,device=device,requires_grad=True)
        output=native_outputs(p,v,c);distance,tangent=reference.dec_reference(prototype,value,curvature)
        dual=reference.jacobian(prototype,value,curvature)
        actual=output.detach().cpu().tolist();dimension=len(prototype)
        require(all(math.isfinite(x) for x in actual),'Nonfinite geometry output')
        errors['distance_relative']=max(errors['distance_relative'],abs(actual[0]-distance)/max(distance,1e-300))
        errors['chart_relative']=max(errors['chart_relative'],math.sqrt(math.fsum((a-b)**2 for a,b in zip(actual[1:1+dimension],tangent)))/max(math.sqrt(distance),1e-150))
        errors['norm_relative']=max(errors['norm_relative'],abs(math.fsum(x*x for x in actual[1:1+dimension])-actual[0])/max(actual[0],1e-300))
        for index,expected in enumerate(dual):
            derivatives=torch.autograd.grad(output[index],(p,v,c),retain_graph=index+1<len(dual))
            gradient=torch.cat((derivatives[0],derivatives[1],derivatives[2][None])).detach().cpu().tolist()
            require(all(math.isfinite(x) for x in gradient),'Nonfinite native geometry adjoint')
            errors['gradient_normalized']=max(errors['gradient_normalized'],max(abs(a-b)/max(1.,abs(a),abs(b)) for a,b in zip(gradient,expected.g)))
            counts['native_backward_outputs']+=1
        coincident=prototype==value
        counts['cases']+=1;counts['exact_input_coincidences']+=int(coincident)
        counts['positive_distance_collapses']+=int(not coincident and actual[0]==0)
        counts['false_distance_nonzero']+=int(coincident and actual[0]!=0)
        counts['fp32_tangent_input_collapses']+=int(not coincident and list(map(reference.f32,prototype))==list(map(reference.f32,value)))
        counts['fp32_chart_cast_collapses']+=int(not coincident and all(reference.f32(x)==0 for x in actual[1:1+dimension]))
    limits=dict(distance_relative=2e-11,chart_relative=2e-11,norm_relative=2e-11,gradient_normalized=2e-7)
    for key,limit in limits.items():require(errors[key]<limit,'Native M1 '+key+' exceeds frozen tolerance')
    require(counts['exact_input_coincidences']==16 and counts['fp32_tangent_input_collapses']==28,'Represented-input case roster changed')
    require(counts['positive_distance_collapses']==counts['false_distance_nonzero']==counts['fp32_chart_cast_collapses']==0,'Native distance/chart collapse')
    return dict(counts=counts,maximum_errors=errors,limits=limits,reference='Independent90-digit ambient Decimal forward and frozen scalar forward-dual derivative; native reverse includes nonlinear toy decoder.')


def check_cap_and_boundaries(device):
    raw=torch.tensor([[0.,0.],[.2,-.3],[4.,1.],[100.,-50.]],dtype=torch.float64,device=device,requires_grad=True)
    capped=geometry.cap(raw);maximum=0.
    for row,values in enumerate(raw.detach().cpu().tolist()):
        radius=math.sqrt(math.fsum(x*x for x in values))
        factor=1. if radius==0 else 4*math.tanh(radius/4)/radius
        close(capped[row],raw.new_tensor([factor*x for x in values]),'Independent cap forward',rtol=2e-14,atol=2e-14)
        radial=0. if radius==0 else ((1-math.tanh(radius/4)**2)*radius-4*math.tanh(radius/4))/(radius**3)
        for dim in range(2):
            got=torch.autograd.grad(capped[row,dim],raw,retain_graph=True)[0]
            want=torch.zeros_like(raw)
            for j in range(2):want[row,j]=factor*float(j==dim)+radial*values[dim]*values[j]
            close(got,want,'Cap radial/zero Jacobian',rtol=2e-12,atol=2e-14)
            maximum=max(maximum,float((got-want).abs().max()))
    require(torch.equal(capped[0],torch.zeros_like(capped[0])),'Zero cap output is not exact')
    require(capped.dtype==torch.float64 and bool((geometry.dot(capped,capped)<=16.+64*math.ulp(16.)).all()),'Cap dtype/domain changed')
    cap_observations=[]
    for dimension in (2,16):
        for label,values in (
            ('zero',[0.]*dimension),
            ('near_boundary',[40.]+[0.]*(dimension-1)),
            ('saturated_axial',[1000.]+[0.]*(dimension-1)),
            ('saturated_oblique',[(-1.)**i*1000. for i in range(dimension)])):
            original=torch.tensor(values,dtype=torch.float64,device=device)
            result=geometry.cap(original);squared=float(geometry.dot(result,result))
            radius=math.sqrt(math.fsum(x*x for x in values));factor=1. if radius==0 else 4*math.tanh(radius/4)/radius
            close(result,result.new_tensor([factor*x for x in values]),'Independent bounded/saturated cap forward',rtol=2e-14,atol=2e-14)
            geometry.validate_tangents(result,result,result.new_tensor(1.))
            cap_observations.append(dict(dimension=dimension,case=label,squared_radius=squared,
                                         positive_excess=max(0.,squared-16.),excess_ulps=max(0.,squared-16.)/math.ulp(16.)))
    canonical=torch.tensor([[3.9,1e-7],[0.,0.]],dtype=torch.float32,device=device)
    require(torch.equal(geometry.cap(canonical),geometry.cap(canonical.double())),'FP64 promotion does not precede cap')
    zero=torch.zeros(2,dtype=torch.float64,device=device);one=torch.tensor(1.,dtype=torch.float64,device=device)
    at_guard=zero.clone();at_guard[0]=4.+32*math.ulp(4.)
    above_guard=zero.clone();above_guard[0]=4.+33*math.ulp(4.)
    guard=16.+64*math.ulp(16.)
    require(float(geometry.dot(at_guard,at_guard))==guard,'Guard-boundary witness is not exactly64ULPs')
    require(float(geometry.dot(above_guard,above_guard))>guard,'Above-guard witness is uninformative')
    geometry.validate_tangents(at_guard,at_guard,one)
    rejects(lambda:geometry.validate_tangents(above_guard,above_guard,one),'Above64-ULP radius guard accepted')
    rejects(lambda:geometry.stable_geometry(zero,zero,one.float()),'FP32 curvature accepted')
    rejects(lambda:geometry.stable_geometry(zero,zero,one+1e-5),'Out-of-domain curvature accepted')
    rejects(lambda:geometry.stable_geometry(zero,torch.tensor([4.01,0.],dtype=torch.float64,device=device),one),'Uncapped tangent accepted')
    rejects(lambda:geometry.stable_fq(torch.tensor(-1e-30,dtype=torch.float64,device=device)),'Negative core was clamped')
    for value in (float('nan'),float('inf'),-float('inf')):
        rejects(lambda value=value:geometry.cap(torch.tensor([value,0.],dtype=torch.float64,device=device)),'Nonfinite cap input accepted')
    rejects(lambda:geometry.cap(torch.tensor([1e308,1e308],dtype=torch.float64,device=device)),'Finite raw squared-norm overflow returned a false cap')
    q=torch.tensor([0.,1e-30,1e-4],dtype=torch.float64,device=device)
    q=torch.cat((q,torch.nextafter(q[2:3],q.new_tensor([0.])),torch.nextafter(q[2:3],q.new_tensor([1.])))).requires_grad_()
    f,b=geometry.stable_fq(q)
    derivative=torch.autograd.grad((q*f).sum(),q)[0]
    close(derivative,b,'F/B branch-boundary derivative identity',rtol=2e-12,atol=2e-14)
    p=torch.tensor([.3,.4],dtype=torch.float64,device=device);v=torch.tensor([-.2,.1],dtype=torch.float64,device=device)
    c=torch.tensor(0.,dtype=torch.float64,device=device,requires_grad=True)
    squared,_=geometry.stable_geometry(p,v,c);got=torch.autograd.grad(squared,c)[0]
    expected=(geometry.dot(p,p)*geometry.dot(v,v)-geometry.dot(p,v)**2)/3
    close(got,expected,'Flat curvature area derivative',rtol=2e-12,atol=2e-14)
    return dict(cap_maximum_jacobian_error=maximum,zero_cap_identity=True,promotion_before_cap=True,
                negative_core_rejected=True,small_ordinary_branch_boundary=True,flat_curvature_area_derivative=True,
                cap_radius_observations=cap_observations,guard_squared_radius=guard,guard_boundary_ulps=64,
                above_guard_squared_radius=float(geometry.dot(above_guard,above_guard)),nonfinite_and_overflow_rejected=True,
                guard_scope='Synthetic representation-domain witnesses only. They do not authorize uncapped model tangents or establish a generic error bound; actual cap provenance remains required.')


def same_tensors(left,right):
    a=left.state_dict();b=right.state_dict();require(a.keys()==b.keys(),'Common initialization keys differ')
    for key in a:require(torch.equal(a[key],b[key]) and a[key].data_ptr()!=b[key].data_ptr(),'Common initialization differs or aliases: '+key)


def check_models(device):
    encoders=model.encoder_roster();heads=model.head_roster()
    require([sum(p.numel() for p in item.parameters()) for item in encoders]==[3580708]*3,'M1 encoder count changed')
    require([sum(p.numel() for p in item.parameters()) for item in heads.values()]==[5763]*4,'M1 chart count changed')
    for item in encoders[1:]:same_tensors(encoders[0].body,item.body);same_tensors(encoders[0].root,item.root)
    for item in list(heads.values())[1:]:same_tensors(heads['E_scale'],item)
    x=torch.sin(torch.arange(8*768,dtype=torch.float32,device=device)*.07).reshape(8,768)
    encoder=encoders[2].to(device);captured=[];post_types=[]
    handle=encoder.body.proj_in.register_forward_hook(lambda _,args,out:captured.append(out.dtype))
    handles=[encoder.body.proj_out.register_forward_hook(lambda _,args,out:post_types.append(out.dtype))]
    handles.extend(layer.register_forward_hook(lambda _,args,out:post_types.append(out.dtype)) for layer in encoder.root if isinstance(layer,torch.nn.Linear))
    overview,e,v,c,raw=encoder(x,body_amp=device.type=='cuda');handle.remove()
    for hook in handles:hook.remove()
    require(overview.dtype==raw.dtype==torch.float32 and e.dtype==v.dtype==c.dtype==torch.float64,'M1 precision boundary changed')
    require(captured==[torch.float16 if device.type=='cuda' else torch.float32],'Native body arithmetic path changed')
    require(post_types==[torch.float32]*3,'Latent/root affine computations crossed the FP32 precision boundary')
    loss=overview.square().mean()+e.square().mean()+v.square().mean()+c
    loss.backward()
    for name,layer in encoder.named_modules():
        if isinstance(layer,torch.nn.Linear):
            params=list(layer.parameters());require(all(p.grad is not None and bool(torch.isfinite(p.grad).all()) for p in params) and any(bool((p.grad!=0).any()) for p in params),'Inactive encoder affine path: '+name)
    require(encoder.raw_scalar.grad is not None and bool(torch.isfinite(encoder.raw_scalar.grad)) and bool(encoder.raw_scalar.grad!=0),'Inactive curvature parameter')
    with torch.no_grad():
        canonical=encoder(x,body_amp=False)
        with torch.autocast(device_type=device.type,dtype=torch.float16,enabled=device.type=='cuda'):
            ambient=encoder(x,body_amp=False)
        for a,b in zip(canonical,ambient):require(torch.equal(a,b),'Ambient autocast changed canonical M1 inference')
        buffer=io.BytesIO();torch.save(encoder.state_dict(),buffer);buffer.seek(0)
        restored=model.CurvedRoot('E16xH16').to(device);restored.load_state_dict(torch.load(buffer,map_location=device,weights_only=True))
        for a,b in zip(canonical,restored(x,body_amp=False)):require(torch.equal(a,b),'Exact synthetic M1 reload changed outputs')
    for name,head in heads.items():
        head.to(device);features=torch.sin(torch.arange(16*32,dtype=torch.float32,device=device)*.13).reshape(16,32).requires_grad_()
        chart_types=[];handles=[layer.register_forward_hook(lambda _,args,out:chart_types.append(out.dtype)) for layer in head.layers if isinstance(layer,torch.nn.Linear)]
        outputs=head(features,torch.arange(16,device=device))
        with torch.autocast(device_type=device.type,dtype=torch.float16,enabled=device.type=='cuda'):
            ambient=head(features,torch.arange(16,device=device))
        for hook in handles:hook.remove()
        require(torch.equal(outputs,ambient) and chart_types==[torch.float32]*4,'Ambient AMP changed chart affine arithmetic/output')
        outputs.square().mean().backward()
        require(bool(torch.isfinite(features.grad).all()) and bool((features.grad!=0).any()),'Chart lost input derivative')
        require(all(p.grad is not None and bool(torch.isfinite(p.grad).all()) for p in head.parameters()),'Chart lacks finite gradients')
        require(bool((head.tokens.weight.grad.abs().sum(dim=1)>0).all()),'A named chart token is inactive')
        for layer in head.layers:
            if isinstance(layer,torch.nn.Linear):require(any(p.grad is not None and bool((p.grad!=0).any()) for p in layer.parameters()),'A chart affine group is inactive')
    require(model.learning_rate(0,'global')==.001 and abs(model.learning_rate(161551,'global')-.0005)<1e-15,'M1 half-horizon schedule changed')
    require(model.learning_rate(16383,'chart')==.001,'M1 fixed chart step size changed')
    rejects(lambda:model.learning_rate(323102,'global'),'Global terminal cursor accepted')
    rejects(lambda:model.learning_rate(16384,'chart'),'Chart terminal cursor accepted')
    return dict(encoder_parameters=3580708,chart_parameters=5763,common_tensor_copies_nonaliasing=True,
                body_amp=device.type=='cuda',post_body_precision='FP32 latent/root; FP64 cap/geometry',
                all_named_chart_tokens_active=True,exact_synthetic_reload=True,
                scope='Actual model paths on synthetic rows. Canonical4096-batch export, singleton/permutation serving, frozen prototypes, source roles and full fit remain external.')


def qualify(device):
    device=torch.device(device)
    return dict(status='passed',backend=str(device),geometry=check_native_geometry(device),
                boundaries=check_cap_and_boundaries(device),models=check_models(device),
                scope='Synthetic native geometry and model qualification only. No source events, exposure, corpus routes, full objective wrapper, training/restart or complete-card cost is qualified.')
