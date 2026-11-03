"""UNADMITTED synthetic M3 finite-adjoint and matched-control qualification.

The reference differentiates the stated scalar energy with ordinary autograd;
it does not reuse the production update, incidence reduction or finite reverse.
This is not corpus, event, continuation, serving or complete-cost qualification.
"""
from __future__ import annotations

import hashlib
import math
import struct

import torch

from . import m3_components_v1 as model


def require(value,message):
    if not bool(value):raise AssertionError(message)


def close(actual,expected,message,*,rtol,atol):
    require(torch.isfinite(actual).all() and torch.isfinite(expected).all(),message+' nonfinite')
    require(torch.allclose(actual,expected,rtol=rtol,atol=atol),message)


def rejects(function,message):
    try:function()
    except (ValueError,FloatingPointError):return
    raise AssertionError(message)


def energy(z,forcing,g):
    # Independent upper-triangle indexing and energy, no production topology.
    i,j=torch.triu_indices(32,32,offset=1,device=z.device)
    squared=(z[:,i]-z[:,j]).square().sum(dim=-1)
    return .5*(z-forcing).square().sum(dim=(1,2))+(2./32.)*(g*4.*(torch.sqrt(1.+squared/4.)-1.)).sum(dim=1)


def energy_reference(forcing,g,steps):
    z=forcing+0.;states=[z]
    for _ in range(steps):
        derivative=torch.autograd.grad(energy(z,forcing,g).sum(),z,create_graph=True)[0]
        z=z-derivative/3.;states.append(z)
    return z,states


def field_fixture():
    generator=torch.Generator(device='cpu').manual_seed(271031)
    forcing=torch.rand((3,32,16),generator=generator,dtype=torch.float64)*1.8-.9
    g=torch.rand((3,496),generator=generator,dtype=torch.float64)*.9+.05
    incoming=torch.randn((3,32,16),generator=generator,dtype=torch.float64)
    return forcing,g,incoming


def check_finite_adjoint(device):
    forcing,g,incoming=field_fixture();left,right,incidence=model.topology()
    references={};results=[]
    for steps in (0,1,2,6):
        f=forcing.clone().requires_grad_();gate=g.clone().requires_grad_()
        expected,states=energy_reference(f,gate,steps)
        gf,gg=torch.autograd.grad((expected*incoming).sum(),(f,gate),allow_unused=True)
        if gg is None:gg=torch.zeros_like(gate)
        references[steps]=(expected.detach(),gf.detach(),gg.detach())
        previous=energy(states[0],f,gate).detach()
        for state in states:
            current=energy(state,f,gate).detach()
            require(bool((current<=previous+2e-12).all()),'Independent energy does not descend')
            close(state.mean(dim=1),f.mean(dim=1),'Private-slot mean changed',rtol=1e-12,atol=2e-13)
            require(bool((state>=f.amin(dim=1,keepdim=True)-2e-13).all()) and bool((state<=f.amax(dim=1,keepdim=True)+2e-13).all()),'Convex-hull range bound failed')
            previous=current
        for dtype in (torch.float64,torch.float32):
            native_f=forcing.to(device=device,dtype=dtype).requires_grad_()
            native_g=g.to(device=device,dtype=dtype).requires_grad_()
            output=model.FiniteOperator.apply(native_f,native_g,left.to(device),right.to(device),incidence.to(device=device,dtype=dtype),steps)
            got_f,got_g=torch.autograd.grad((output*incoming.to(device=device,dtype=dtype)).sum(),(native_f,native_g))
            relative,absolute=(2e-11,2e-12) if dtype==torch.float64 else (3e-5,3e-7)
            errors={}
            for label,actual,oracle in zip(('forward','forcing_vjp','gate_vjp'),(output,got_f,got_g),references[steps]):
                oracle=oracle.to(device=device,dtype=dtype)
                close(actual,oracle,'Energy-autograd '+label+f' at {steps} steps/{dtype}',rtol=relative,atol=absolute)
                errors[label]=float((actual-oracle).abs().max())
            results.append(dict(steps=steps,dtype=str(dtype),maximum_absolute_errors=errors,rtol=relative,atol=absolute))
    # A one-channel output must still depend on other forcing channels through
    # the vector radial norm; a scalar/channelwise reverse loses this path.
    f=forcing[:1].clone().requires_grad_();gate=g[:1].clone().requires_grad_()
    out,_=energy_reference(f,gate,6)
    cross=torch.autograd.grad(out[0,0,0],f)[0][:,:,1:]
    require(float(cross.abs().max())>1e-5,'Cross-channel derivative witness is uninformative')
    native_f=f.detach().to(device).requires_grad_();native_g=gate.detach().to(device).requires_grad_()
    native=model.FiniteOperator.apply(native_f,native_g,left.to(device),right.to(device),incidence.double().to(device),6)
    native_cross=torch.autograd.grad(native[0,0,0],native_f)[0][:,:,1:]
    close(native_cross,cross.to(device),'Cross-channel finite reverse lost norm coupling',rtol=2e-11,atol=2e-12)
    # Central differences independently validate selected reference VJP entries.
    fd_errors={};epsilon=1e-5
    for name,index,reference in (('forcing',(1,7,3),references[6][1]),('gates',(1,17),references[6][2])):
        values=[]
        for sign in (-1.,1.):
            f=forcing.clone();gate=g.clone();target=f if name=='forcing' else gate
            target[index]+=sign*epsilon;f.requires_grad_();gate.requires_grad_()
            out,_=energy_reference(f,gate,6);values.append(float((out*incoming).sum().detach()))
        difference=(values[1]-values[0])/(2*epsilon)
        error=abs(difference-float(reference[index]));require(error<2e-8,'Energy reference failed central difference '+name)
        fd_errors[name]=error
    return dict(comparisons=results,cross_channel_maximum=float(cross.abs().max()),central_difference_errors=fd_errors,
                energy_descent_mean_and_range_checked=True,reference='Independent scalar energy differentiated through each explicit step, including Z0=F.')


def check_chunking_and_rejections(device):
    forcing,g,incoming=field_fixture();left,right,incidence=model.topology()
    left=left.to(device);right=right.to(device);incidence=incidence.to(device)
    f=forcing.float().to(device).requires_grad_();gate=g.float().to(device).requires_grad_()
    result=model.FiniteOperator.apply(f,gate,left,right,incidence,6)
    derivative=torch.autograd.grad((result*incoming.float().to(device)).sum(),(f,gate))
    #257 spans the internal256-row scratch boundary; duplicates and order are
    # explicit endpoint occurrences, and each row has its own leaf gradients.
    order=(torch.arange(257,device=device)*2+1)%3
    repeated_f=f.detach()[order].clone().requires_grad_();repeated_g=gate.detach()[order].clone().requires_grad_()
    repeated=model.FiniteOperator.apply(repeated_f,repeated_g,left,right,incidence,6)
    gradients=torch.autograd.grad((repeated*incoming.float().to(device)[order]).sum(),(repeated_f,repeated_g))
    for label,actual,expected in [('forward',repeated,result.detach()[order]),('forcing',gradients[0],derivative[0][order]),('gates',gradients[1],derivative[1][order])]:
        close(actual,expected,'Chunk/duplicate/order invariance '+label,rtol=3e-5,atol=3e-7)
    invalid=f.detach().clone();invalid[0,0,0]=float('nan')
    rejects(lambda:model.FiniteOperator.apply(invalid,gate,left,right,incidence,6),'Nonfinite forcing accepted')
    invalid_g=gate.detach().clone();invalid_g[0,0]=1.1
    rejects(lambda:model.FiniteOperator.apply(f,invalid_g,left,right,incidence,6),'Out-of-range conductance accepted')
    rejects(lambda:model.FiniteOperator.apply(f,gate,left,right,incidence,65),'Unbounded diagnostic iteration accepted')
    return dict(rows=257,scratch_chunk_rows=256,duplicates_reordered=True,nonfinite_range_and_iteration_rejections=True)


def check_matched_architectures(device):
    models=model.matched_models();counts={name:sum(p.numel() for p in item.parameters()) for name,item in models.items()}
    require(counts==dict(O6=4229971,A2=4236531,M256=4619859),'Mandatory architecture parameter counts changed')
    common_hashes={}
    for name,value in models['O6'].common.state_dict().items():
        common_hashes[name]=hashlib.sha256(value.contiguous().numpy().tobytes()).hexdigest()
        for kind in ('A2','M256'):
            other=models[kind].common.state_dict()[name]
            require(torch.equal(value,other) and value.data_ptr()!=other.data_ptr(),'Common initialization differs or aliases: '+name)
    require(models['A2'].mixer.blocks[0].ln1.weight.data_ptr()!=models['A2'].mixer.blocks[1].ln1.weight.data_ptr(),'Attention block normalization is tied')
    x=torch.linspace(-.15,.2,3*768).reshape(3,768).to(device)
    findings={};amp_observations={}
    def check_gradients(item,label):
        groups={name:list(getattr(item.common,name).parameters()) for name in ('trunk','forcing','query','skip','decoder')}
        groups.update(raw_keys=[item.common.raw_keys],raw_edges=[item.common.raw_edges])
        if item.kind=='A2':
            for index,block in enumerate(item.mixer.blocks):
                for name in ('ln1','ln2','q','k','v','out','ffn_in','ffn_out'):
                    groups[f'mixer.{index}.{name}']=list(getattr(block,name).parameters())
        elif item.kind=='M256':
            for name in ('input','output'):groups['mixer.'+name]=list(getattr(item.mixer,name).parameters())
        for group,parameters in groups.items():
            require(all(p.grad is not None and bool(torch.isfinite(p.grad).all()) for p in parameters),'Declared path lacks finite gradients: '+label+'/'+group)
            # A key bias can cancel exactly under row softmax. Require activity
            # in each declared affine/normalization group, not every element.
            require(any(bool((p.grad!=0).any()) for p in parameters),'Declared path has no activity: '+label+'/'+group)
        return sorted(groups)
    for name,item in models.items():
        item.to(device);observed=[]
        hook=item.common.trunk.register_forward_pre_hook(lambda module,args:observed.append(args[0].detach().clone()))
        try:coordinates,internal=item(x,return_internal=True)
        finally:hook.remove()
        require(len(observed)==1 and torch.equal(observed[0],x.half().float()),'Canonical neural-boundary FP16 roundtrip differs')
        require(coordinates.shape==(3,3) and coordinates.dtype==torch.float32,'Model does not expose global FP32 3D coordinates')
        require(all(v.dtype==torch.float32 for v in internal.values()),'Post-trunk arithmetic changed dtype')
        require(bool(((internal['gates']>=.05)&(internal['gates']<=1.)).all()),'Conductance bound failed')
        # The same forcing, query and raw bypass are presented to every mixer.
        findings[name]={k:internal[k].detach().cpu() for k in ('forcing','query','bypass','gates')}
        coordinates.square().sum().backward()
        groups=check_gradients(item,name+'/full32')
        if device.type=='cuda':
            with torch.no_grad(),torch.autocast(device_type='cuda',dtype=torch.float16):ambient=item(x,trunk_amp=False)
            close(ambient,coordinates.detach(),'Ambient autocast changed full-precision serving '+name,rtol=0.,atol=0.)
            item.zero_grad(set_to_none=True);dtypes=[]
            affine_hook=item.common.trunk.proj_in.register_forward_hook(lambda module,args,value:dtypes.append(('first_affine',str(value.dtype))))
            trunk_hook=item.common.trunk.register_forward_hook(lambda module,args,value:dtypes.append(('trunk_output',str(value.dtype))))
            try:amp,amp_internal=item(x,trunk_amp=True,return_internal=True)
            finally:affine_hook.remove();trunk_hook.remove()
            require(dtypes==[('first_affine','torch.float16'),('trunk_output','torch.float16')],'Training AMP was ignored or changed scope')
            require(amp.dtype==torch.float32 and all(v.dtype==torch.float32 for v in amp_internal.values()),'Trunk AMP leaked into post-trunk arithmetic')
            amp.square().sum().backward();check_gradients(item,name+'/trunkAMP')
            amp_observations[name]=dict(observed_dtypes=dtypes,finite_active_backward_groups=groups)
        opt=model.optimizer(item)
        require({id(p) for group in opt.param_groups for p in group['params']}=={id(p) for p in item.parameters()},'Optimizer omits active parameters')
        require(all(g['weight_decay']==.01 and g['lr']==.001 and g['betas']==(.9,.999) for g in opt.param_groups),'Optimizer differs from the fixed recipe')
        item.zero_grad(set_to_none=True)
    for name in ('A2','M256'):
        for field in findings['O6']:close(findings[name][field],findings['O6'][field],'Same-information controls differ before their mixers: '+field,rtol=0.,atol=0.)
    require(model.learning_rate(0)==.001,'Successful-update clock has a warmup')
    require(abs(model.learning_rate(325437)-.0005)<1e-15,'Half-horizon cosine differs')
    require(model.learning_rate(100000)>model.learning_rate(323102)>model.learning_rate(650873)>0,'Screen endpoint resets/stretches the horizon')
    return dict(parameters=counts,common_initial_tensor_sha256=common_hashes,common_inputs_match=True,
                every_declared_parameter_group_has_finite_active_gradient=True,canonical_roundtrip=True,
                ambient_and_trunk_only_amp_executed=device.type=='cuda',amp_observations=amp_observations,schedule_horizon=650874)


def f32(value):return struct.unpack('<f',struct.pack('<f',value))[0]


def check_objective(device,positives):
    points=torch.tensor([[math.sin(i*.8)*(.1+i/10),math.cos(i*.6)*(.2+i/15),(i-8)*.07] for i in range(17)],dtype=torch.float32)
    count=positives+14746;positions=list(range(count))
    li=[(i*7+i//17)%17 for i in positions];ri=[(i*11+3+i//29)%17 for i in positions]
    values=points.tolist();occurrences=[values[i] for i in li+ri]
    center=[math.fsum(v[d] for v in occurrences)/len(occurrences) for d in range(3)]
    radii=sorted(math.sqrt(math.fsum((v[d]-center[d])**2 for d in range(3))) for v in occurrences)
    at=.9*(len(radii)-1);low=int(math.floor(at));radius=radii[low]+(at-low)*(radii[min(low+1,len(radii)-1)]-radii[low])
    numerator=[];denominator=[];grad=[[0.,0.,0.] for _ in range(17)];fog_count=0
    qmin=f32(1e-7);qmax=f32(1-1e-7)
    for ordinal,(l,r) in enumerate(zip(li,ri)):
        positive=ordinal<positives;delta=[values[l][d]-values[r][d] for d in range(3)]
        squared=math.fsum(v*v for v in delta);distance=math.sqrt(squared)
        fog=not positive and .1*radius<=distance<=.4*radius
        if not positive:require(min(abs(distance-.1*radius),abs(distance-.4*radius))>1e-5,'Fog fixture is too close to a numerical threshold')
        fog_count+=int(fog);weight=1. if positive else .5**.75+float(fog)
        rawq=1/(1+1.9328*squared**.7905);q=min(qmax,max(qmin,rawq))
        rawloss=-math.log(q) if positive else -math.log1p(-q)
        loss=rawloss if positive else 4*math.tanh(rawloss/4)
        numerator.append(weight*loss);denominator.append(weight)
        if squared==0 or rawq<=qmin or rawq>=qmax:continue
        dloss=-1/q if positive else (1-math.tanh(rawloss/4)**2)/(1-q)
        dq=-1.9328*.7905*squared**(-.2095)/(1+1.9328*squared**.7905)**2
        for d in range(3):
            value=weight*dloss*dq*2*delta[d];grad[l][d]+=value;grad[r][d]-=value
    total=math.fsum(denominator);expected=math.fsum(numerator)/total
    expected_grad=torch.tensor([[v/total for v in row] for row in grad],dtype=torch.float32,device=device)
    source=points.to(device).requires_grad_();left=torch.tensor(li,device=device);right=torch.tensor(ri,device=device)
    labels=torch.arange(count,device=device)<positives
    actual,detail=model.objective(source[left],source[right],labels);got=torch.autograd.grad(actual,source)[0]
    require(abs(float(actual)-expected)<=3e-6,'Weighted capped/fog scalar objective differs')
    close(got,expected_grad,'Occurrence-accumulated capped/fog gradient differs',rtol=5e-4,atol=3e-5)
    require(fog_count>0 and int(detail['fog_negative_count'])==fog_count,'Inclusive detached fog mask differs')
    require(abs(float(detail['radius'])-radius)<2e-6,'Occurrence p90 radius differs from independent sorted interpolation')
    require(detail['positive_count']==positives and detail['negative_count']==14746,'Graph-pass tail multiplicity changed')
    return dict(positive_occurrences=positives,negative_occurrences=14746,unique_source_rows=17,fog_negative_count=fog_count,
                loss_absolute_error=abs(float(actual)-expected),gradient_maximum_absolute_error=float((got-expected_grad).abs().max()),
                objective_absolute_tolerance=3e-6,gradient_relative_tolerance=5e-4,gradient_absolute_tolerance=3e-5)


def qualify(device):
    device=torch.device(device)
    return dict(status='passed',backend=str(device),finite_adjoint=check_finite_adjoint(device),
                chunks=check_chunking_and_rejections(device),architectures=check_matched_architectures(device),
                objective_full=check_objective(device,1638),objective_graph_tail=check_objective(device,3),
                scope='Synthetic qualification only. No corpus events, role exposure, rank refresh, scaler skip/resume transaction, frozen serving export or full six-fit measured admission.')
