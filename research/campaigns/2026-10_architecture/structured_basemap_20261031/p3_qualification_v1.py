"""UNADMITTED P3 energy, ordered-arithmetic and counter-event fixtures.

Independent scalar Philox and differentiated-energy references test actual
mechanisms. No corpus/prototype selection, serving release or fit is performed.
"""
from __future__ import annotations

import copy
import io
import math
import struct

import torch

from . import p3_components_v1 as model
from . import philox_events_v1 as events


def require(value,message):
    if not bool(value):raise AssertionError(message)


def close(actual,expected,message,*,rtol=3e-5,atol=3e-7):
    require(torch.isfinite(actual).all() and torch.isfinite(expected).all(),message+' nonfinite')
    require(torch.allclose(actual,expected,rtol=rtol,atol=atol),message)


def f32(value):return struct.unpack('<f',struct.pack('<f',value))[0]


def scalar_philox(counter,key):
    mask=(1<<32)-1;c0,c1,c2,c3=counter;k0,k1=key
    for _ in range(10):
        a=c0*0xD2511F53;b=c2*0xCD9E8D57
        c0,c1,c2,c3=((b>>32)^c1^k0,b&mask,(a>>32)^c3^k1,a&mask)
        k0=(k0+0x9E3779B9)&mask;k1=(k1+0xBB67AE85)&mask
    return c0,c1,c2,c3


def scalar_draw(bound,update,event,stream,dataset):
    limit=(1<<32)-((1<<32)%bound)
    for retry in range(10000):
        word=scalar_philox((update,event,stream,retry),(271030,dataset))[0]
        if word<limit:return word%bound,retry+1
    raise AssertionError('Independent rejection guard exhausted')


def check_event_law(device):
    counters=[(0,0,0,0),(1,2,3,4),((1<<32)-1,)*4,(12345,1637,3,9)]
    for key in ((0,0),(271030,0),(271030,1),((1<<32)-1,)*2):
        actual=events.philox4x32(torch.tensor(counters,dtype=torch.int64,device=device),key)
        expected=torch.tensor([scalar_philox(v,key) for v in counters],dtype=torch.int64,device=device)
        require(torch.equal(actual,expected),'32-bit limb implementation differs from unbounded-integer reference')
    # Strict boundary, including a bound whose rejection probability is near1/2.
    for bound in (1,3,13,(1<<31)+1,1<<32):
        limit=(1<<32)-((1<<32)%bound)
        words=torch.tensor([max(0,limit-1),limit],dtype=torch.int64,device=device)
        require(torch.equal(events.rejection_accepts(words,bound),torch.tensor([True,False],device=device)),'Rejection equality accepted')
        counters=events.p3_counters(77,31,2,device)
        actual,attempts=events.uniform_index(bound,counters,(271030,0))
        reference=[scalar_draw(bound,77,i,2,0) for i in range(31)]
        require(torch.equal(actual,torch.tensor([v[0] for v in reference],device=device)),'Integer draw/rejection stream differs')
        require(torch.equal(attempts,torch.tensor([v[1] for v in reference],device=device)),'Attempt counts hide rejected draws')
    left=[0,1,2,3,4,5,6,7,8,9,10,0,3];right=[0,2,3,4,5,6,7,8,9,10,0,5,3]
    weights=[0.,.25,.5,.75,1.,.1,.2,.3,.4,.5,.6,.7,.8]
    original_left=torch.tensor(left,dtype=torch.int64,device=device);original_right=torch.tensor(right,dtype=torch.int64,device=device)
    original_weights=torch.tensor(weights,dtype=torch.float32,device=device)
    identities=[]
    for dataset in (0,1):
        stream=events.P3Events(original_left,original_right,original_weights,rows=11,dataset_id=dataset,identity=dict(fixture=True,dataset=dataset))
        for update in (0,12345):
            pack=stream.events(update);edge_rows=[scalar_draw(13,update,i,0,dataset) for i in range(1638)]
            sides=[scalar_draw(2,update,i,1,dataset) for i in range(14746)]
            partners=[scalar_draw(10,update,i,2,dataset) for i in range(14746)]
            expected_left=[left[v[0]] for v in edge_rows];expected_right=[right[v[0]] for v in edge_rows]
            for i,(side,partner) in enumerate(zip(sides,partners)):
                row=edge_rows[i%1638][0];anchor=left[row] if side[0]==0 else right[row]
                expected_left.append(anchor);expected_right.append(partner[0]+int(partner[0]>=anchor))
            expected_targets=[f32(weights[v[0]]) for v in edge_rows]+[0.]*14746
            for name,expected in [('left',expected_left),('right',expected_right),('targets',expected_targets),
                                  ('positive_edge_rows',[v[0] for v in edge_rows]),('negative_anchor_sides',[v[0] for v in sides])]:
                actual=getattr(pack,name);require(torch.equal(actual,torch.tensor(expected,dtype=actual.dtype,device=device)),'Actual ordered P3 events differ: '+name)
            for key,rows in [('positive_edge',edge_rows),('negative_side',sides),('negative_partner',partners)]:
                require(torch.equal(pack.attempts[key],torch.tensor([v[1] for v in rows],device=device)),'Event rejection accounting differs: '+key)
            require(bool((pack.left[1638:]!=pack.right[1638:]).all()),'Negative identical row was not excluded')
            require(bool((pack.targets[:1638]==0).any()) and bool((pack.left[:1638]==pack.right[:1638]).any()),'Fixture failed to retain zero-target/self positive records')
            ordered_ids=torch.arange(11,dtype=torch.int64,device=device)*17+100
            digest=pack.digest(ordered_ids);require(digest==stream.events(update).digest(ordered_ids),'Counter replay changes event identity')
            require(digest!=pack.digest(ordered_ids+1),'Event digest omits actual immutable IDs')
            identities.append(dict(dataset=dataset,update=update,digest=digest))
        detached=stream.identity;detached['dataset']=999
        require(stream.identity['dataset']==dataset,'Mutable identity copy escaped')
    original_weights[0]=.1
    try:stream.events(1)
    except RuntimeError:pass
    else:raise AssertionError('Mutated bound graph accepted')
    return dict(exact_packs=identities,positive_occurrences=1638,negative_occurrences=14746,
                scalar_counter_reference=True,strict_rejection=True,retained_self_and_zero_positive_records=True)


def check_ordered_conversions(device):
    raw=torch.zeros((4,35),dtype=torch.float64,device=device);raw[1,0]=8.;raw[2,0]=9.;raw[3,:2]=torch.tensor([3.,4.],device=device)
    raw.requires_grad_();incoming=torch.linspace(-.4,.7,140,dtype=torch.float64,device=device).reshape(4,35)
    for radius in (3.9,8.):
        value=model.radial_conversion(raw,radius);norm2=raw.detach().square().sum(dim=1);den=torch.sqrt(norm2+radius**2)
        oracle=radius*raw.detach()/den[:,None]
        derivative=radius*(incoming/den[:,None]-raw.detach()*(raw.detach()*incoming).sum(dim=1)[:,None]/den.pow(3)[:,None])
        actual=torch.autograd.grad((value*incoming).sum(),raw)[0]
        close(value,oracle,'Radial conversion',rtol=2e-13,atol=2e-13);close(actual,derivative,'Radial conversion derivative',rtol=2e-12,atol=2e-13)
    output=model.ball8(raw);gradient=torch.autograd.grad((output*incoming).sum(),raw)[0]
    require(torch.equal(output[:2],raw[:2]),'Interior/boundary identity changed')
    require(torch.equal(gradient[1],incoming[1]),'Exact ball boundary lost declared identity derivative')
    expected=incoming[2]*8/9;expected[0]=0.
    close(gradient[2],expected,'Exterior tangent derivative',rtol=2e-13,atol=2e-13)
    dots=torch.tensor([-1.1,-1.,-.5,0.,.5,1.,1.1],device=device,requires_grad=True)
    gradient=torch.autograd.grad(model.clip_source_dot(dots).sum(),dots)[0]
    require(torch.equal(gradient,torch.tensor([0.,0.,1.,1.,1.,0.,0.],device=device)),'Clipped-dot endpoint convention changed')
    # Arithmetic-only witness, deliberately not presented as normalized data.
    x=torch.zeros((3,768),device=device);prototypes=torch.zeros((128,768),device=device)
    x[0,:3]=torch.tensor([1.,2**-24,-1.],device=device);x[1,0]=-1.;x[2,0]=1.
    prototypes[:,:3]=1.
    expected=[]
    for row in x.cpu().tolist():
        total=0.
        for a,b in zip(row,prototypes[0].cpu().tolist()):total=f32(total+f32(a*b))
        expected.append(f32(2.-2.*max(-1.,min(1.,total))))
    distances=model.source_distances(x,prototypes)
    require(torch.equal(distances,torch.tensor(expected,device=device)[:,None].expand(3,128)),'Source dots lost ordered FP32 arithmetic')
    require(expected[0]==2. and 2.-2.*math.fsum([1.,2**-24,-1.])!=2.,'Ordered-dot witness is uninformative')
    return dict(radial_derivative_checked=True,ball_boundary_identity_derivative=True,clipped_dot_endpoint_derivative_zero=True,ordered_source_dot_witness=expected)


def independent_energy(z,warm,locations,delta,weights):
    m=weights.shape[1];radius=torch.sqrt((z[:,None,:]-locations[None,:m,:]).square().sum(dim=-1)+.05**2)
    return .5*(z-warm).square().sum(dim=1)+.5*(weights*(radius-delta[:,:m]).square()).sum(dim=1)


def energy_path(warm,locations,delta,weights,steps,*,intervention='ordinary',create_graph=True):
    z=warm+0.;path={0:z};energy=[]
    total=64 if intervention=='continued' else 6
    for index in range(total):
        if intervention=='clamp':z=torch.cat((warm[:,:32],z[:,32:]),dim=1)
        level=min(index//2,2);step=index if index<6 else 4+(index-6)%2
        w=weights[level];before=independent_energy(z,warm,locations,delta,w)
        gradient=torch.autograd.grad(before.sum(),z,create_graph=create_graph)[0]
        z=z-steps[step]*gradient/2.
        if intervention=='clamp':z=torch.cat((warm[:,:32],z[:,32:]),dim=1)
        after=independent_energy(z,warm,locations,delta,w);energy.append((before,after))
        if index in (1,3,5,63):path[index+1]=z
    return z,path,energy


def check_field_gradient(device):
    generator=torch.Generator(device='cpu').manual_seed(271032)
    warm=torch.randn((2,35),dtype=torch.float64,generator=generator)*.2
    locations=torch.randn((128,35),dtype=torch.float64,generator=generator)*.1
    delta=torch.linspace(.2,2.5,256,dtype=torch.float64).reshape(2,128)
    weights=[.95*torch.softmax(torch.randn((2,m),dtype=torch.float64,generator=generator),dim=1)+.05/m for m in (16,64,128)]
    steps=torch.linspace(.55,.95,6,dtype=torch.float64);incoming=torch.randn((2,35),dtype=torch.float64,generator=generator)
    oracle_inputs=[v.clone().requires_grad_() for v in (warm,locations,delta,*weights,steps)]
    expected,path,energies=energy_path(*oracle_inputs[:3],oracle_inputs[3:6],oracle_inputs[6])
    oracle_grad=torch.autograd.grad((expected*incoming).sum(),oracle_inputs)
    for before,after in energies:require(bool((after<=before+1e-12).all()),'Independent same-level energy did not descend')
    errors=[]
    for dtype in (torch.float64,torch.float32):
        inputs=[v.detach().to(device=device,dtype=dtype).requires_grad_() for v in (warm,locations,delta,*weights,steps)]
        actual,observed,_=model.field_path(*inputs[:3],inputs[3:6],inputs[6],energies=False)
        gradient=torch.autograd.grad((actual*incoming.to(device=device,dtype=dtype)).sum(),inputs)
        rtol,atol=(5e-11,3e-12) if dtype==torch.float64 else (1e-4,2e-6)
        for key,reference in path.items():close(observed[key],reference.detach().to(device=device,dtype=dtype),'Finite field path '+str(key),rtol=rtol,atol=atol)
        # Weight derivatives of z-eta/2*grad(E) assume the energy's coefficient
        # of z is sum(w), while the registered map has a normalized weight
        # simplex. Compare tangent directions (subtract each row's mean), not
        # off-simplex gradients that define different extensions.
        for index,(got,want) in enumerate(zip(gradient,oracle_grad)):
            want=want.to(device=device,dtype=dtype)
            if 3<=index<=5:got=got-got.mean(dim=1,keepdim=True);want=want-want.mean(dim=1,keepdim=True)
            close(got,want,'Finite field VJP '+str(index),rtol=rtol,atol=atol)
        errors.append(dict(dtype=str(dtype),forward_maximum_absolute_error=float((actual-expected.detach().to(device=device,dtype=dtype)).abs().max()),rtol=rtol,atol=atol))
    args=[v.to(device=device,dtype=torch.float32) for v in (warm,locations,delta,*weights,steps)]
    with torch.no_grad():
        clamped,clamp_path,clamp_energy=model.field_path(*args[:3],args[3:6],args[6],intervention='clamp',energies=True)
        continued,continued_path,continued_energy=model.field_path(*args[:3],args[3:6],args[6],intervention='continued',energies=True)
    for intervention,observed in [('clamp',clamp_path),('continued',continued_path)]:
        independent=[v.clone().requires_grad_() for v in (warm,locations,delta,*weights,steps)]
        _,reference,_=energy_path(*independent[:3],independent[3:6],independent[6],intervention=intervention,create_graph=False)
        for key in reference:close(observed[key],reference[key].detach().to(device=device,dtype=torch.float32),'Independent '+intervention+' path '+str(key),rtol=5e-5,atol=3e-6)
        if intervention=='continued':require(float((reference[64]-reference[6]).abs().max())>1e-6,'Continuation fixture cannot detect an omitted58-step computation')
        else:require(float((reference[6][:,32:]-warm[:,32:]).abs().max())>1e-6,'Clamp fixture cannot detect omitted display updates')
    require(torch.equal(clamped[:,:32],args[0][:,:32]),'Clamp intervention did not retain the warm hidden code')
    require(64 in continued_path and torch.equal(continued,continued_path[64]),'Finite continuation endpoint missing')
    require(all(bool((e['after']<=e['before']+1e-5).all()) for e in continued_energy),'Native same-level energy failed to descend within tolerance')
    require(all(e['scope']=='off-manifold clamp' for e in clamp_energy),'Clamp energy is mislabeled as ordinary dynamics')
    return dict(comparisons=errors,weight_gradient_scope='Simplex tangent directions only; upstream normalized softmax is qualified separately.',
                finite_endpoints=[0,2,4,6,64],clamp_hidden_identity=True,energy_scope='Each within-level objective; no across-level descent claim.')


def check_source_feature_gradients(device):
    generator=torch.Generator(device='cpu').manual_seed(271033)
    raw=torch.randn((3,768),generator=generator,dtype=torch.float64)
    prototypes=torch.randn((128,768),generator=generator,dtype=torch.float64)
    prototypes=prototypes/torch.linalg.vector_norm(prototypes,dim=1,keepdim=True)
    temperatures=torch.tensor([.3,.7,1.2],dtype=torch.float64);results=[]
    for dtype in (torch.float64,torch.float32):
        xraw=raw.to(device=device,dtype=dtype).requires_grad_();beta_raw=torch.tensor(-.6,device=device,dtype=dtype,requires_grad=True)
        p=prototypes.to(device=device,dtype=dtype);t=temperatures.to(device=device,dtype=dtype)
        x=xraw/torch.linalg.vector_norm(xraw,dim=1,keepdim=True)
        distances=model.source_distances(x,p);delta,weights=model.source_features(distances,model.effective_beta(beta_raw),t)
        reference_xraw=xraw.detach().cpu().double().requires_grad_();reference_beta=beta_raw.detach().cpu().double().requires_grad_()
        reference_x=reference_xraw/torch.sqrt(reference_xraw.square().sum(dim=1,keepdim=True))
        dot=reference_x@p.detach().cpu().double().T
        require(float(dot.abs().max())<.3,'Source derivative fixture approaches a clipping boundary')
        reference_distance=2.-2.*dot;beta=.5+1.5*torch.sigmoid(reference_beta)
        reference_delta=torch.sqrt(beta.square()*reference_distance+.05**2)
        reference_weights=[.95*torch.softmax(-reference_distance[:,:m]/float(t[index]),dim=1)+.05/m for index,m in enumerate((16,64,128))]
        rtol,atol=(2e-9,2e-10) if dtype==torch.float64 else (3e-4,2e-6)
        details=[]
        for index,(actual,expected) in enumerate(zip([delta,*weights],[reference_delta,*reference_weights])):
            incoming=torch.sin(torch.arange(expected.numel(),dtype=torch.float64)*.73).reshape_as(expected)
            native_grad=torch.autograd.grad((actual*incoming.to(device=device,dtype=dtype)).sum(),(xraw,beta_raw),allow_unused=True,retain_graph=True)
            oracle_grad=torch.autograd.grad((expected*incoming).sum(),(reference_xraw,reference_beta),allow_unused=True,retain_graph=True)
            close(actual,expected.detach().to(device=device,dtype=dtype),'Source feature forward '+str(index),rtol=rtol,atol=atol)
            require(native_grad[0] is not None and float(native_grad[0].abs().max())>1e-8,'Normalized source tangent derivative is missing')
            for got,want in zip(native_grad,oracle_grad):
                if want is None:require(got is None or not bool((got!=0).any()),'Affinity acquired an unregistered beta path')
                else:
                    require(got is not None,'Declared source-feature gradient was detached')
                    close(got,want.to(device=device,dtype=dtype),'Independent source-feature VJP '+str(index),rtol=rtol,atol=atol)
            if index==0:require(native_grad[1] is not None and abs(float(native_grad[1]))>1e-6,'Source range beta gradient is uninformative')
            details.append(dict(feature='delta' if index==0 else 'weights'+str((16,64,128)[index-1]),source_gradient_maximum=float(native_grad[0].abs().max())))
        results.append(dict(dtype=str(dtype),rtol=rtol,atol=atol,features=details))
    return dict(comparisons=results,scope='Smooth normalized-source tangent and raw-beta paths; clipped-dot endpoints have separate convention tests.')


def check_model_controls_and_exports(device):
    prototypes=torch.zeros((128,768),dtype=torch.float32);prototypes[torch.arange(128),torch.arange(128)]=1.
    temperatures=torch.tensor([.3,.7,1.2],dtype=torch.float32)
    field,static=model.initial_pair(prototypes,temperatures)
    counts=dict(common=sum(p.numel() for p in field.common.parameters()),field=sum(p.numel() for p in field.parameters()),static=sum(p.numel() for p in static.parameters()))
    require(counts==dict(common=3579171,field=3583658,static=3605255),'P3 parameter controls changed')
    for name,value in field.common.state_dict().items():
        other=static.common.state_dict()[name]
        require(torch.equal(value,other) and value.data_ptr()!=other.data_ptr(),'Matched common initialization differs or aliases: '+name)
    x=torch.zeros((3,768),dtype=torch.float32);x[0,0]=1.;x[1,7]=1.;x[2,64]=1.;x=x.to(device)
    field.to(device);static.to(device)
    f,detail=field(x);s,sd=static(x)
    require(torch.equal(s,sd['warm']),'Zero static correction does not start at common warm function')
    for name in ('warm','delta'):require(torch.equal(detail[name],sd[name]),'Same-information input differs: '+name)
    for a,b in zip(detail['weights'],sd['weights']):require(torch.equal(a,b),'Same-information source affinities differ')
    for level,(weight,m) in enumerate(zip(detail['weights'],(16,64,128))):
        require(bool((weight>=.05/m-1e-8).all()),'Mixture floor missing')
        close(weight.sum(dim=1),torch.ones(len(x),device=device),'Source affinities not normalized',rtol=0,atol=3e-6)
    incoming=torch.linspace(-.7,.9,105,device=device).reshape(3,35)
    (f*incoming).sum().backward()
    for name in ('raw_locations','raw_beta','raw_steps'):
        gradient=getattr(field,name).grad
        require(gradient is not None and bool(torch.isfinite(gradient).all()) and bool((gradient!=0).any()),'Finite learned field has no parameter activity: '+name)
    # The zero static readout deliberately blocks first-layer/beta gradients at
    # initialization. Expose those paths with a declared diagnostic readout.
    with torch.no_grad():static.output.weight.fill_(.003)
    (static(x)[0]*incoming).sum().backward()
    for name,group in [('first',list(static.first.parameters())),('output',list(static.output.parameters())),('beta',[static.raw_beta])]:
        require(all(p.grad is not None and bool(torch.isfinite(p.grad).all()) for p in group) and any(bool((p.grad!=0).any()) for p in group),'Static full-information path is inactive: '+name)
    for arm,item in [('field',field),('static',static)]:
        for name,module in item.common.trunk.named_modules():
            if isinstance(module,torch.nn.Linear):
                parameters=list(module.parameters())
                require(all(p.grad is not None and bool(torch.isfinite(p.grad).all()) for p in parameters) and any(bool((p.grad!=0).any()) for p in parameters),'Common trunk path is inactive: '+arm+'/'+name)
    exports={}
    for name,raw in [('field',field),('static',static)]:
        release=raw.export_effective().to(device)
        with torch.no_grad():expected=raw(x)[0];actual=release(x)[0]
        require(torch.equal(expected,actual),'Effective export changed the registered forward graph: '+name)
        require(all(not p.requires_grad for p in release.parameters()),'Effective release exposes training parameters')
        stream=io.BytesIO();torch.save(release.state_dict(),stream);stream.seek(0)
        reloaded=copy.deepcopy(release);reloaded.load_state_dict(torch.load(stream,map_location=device,weights_only=True))
        with torch.no_grad():observed=reloaded(x)[0]
        require(torch.equal(observed,actual),'Effective-state serialization changed coordinates: '+name)
        exports[name]=dict(exact_synthetic_reload=True,serialized_bytes=stream.getbuffer().nbytes)
    return dict(parameters=counts,matched_information=True,active_field_and_static_paths=True,effective_exports=exports,
                scope='Synthetic input at the qualified shape/backend only; full canonical release, query/reference roster, padded batch and corpus new-point equivalence remain required.')


def check_soft_objective(device):
    values=[[math.sin(i*.9+j*.2)*.4 for j in range(35)] for i in range(17)]
    source=torch.tensor(values,dtype=torch.float32);values=source.tolist()
    left=[(i*7+i//17)%17 for i in range(16384)];right=[(i*11+3+i//29)%17 for i in range(16384)]
    targets=[f32((i%5)/4) if i<1638 else 0. for i in range(16384)];epsilon=f32(1e-6)
    expected=0.;gradient=[[0.]*35 for _ in range(17)]
    for i,(a,b,y) in enumerate(zip(left,right,targets)):
        for dimensions,scale in [(range(32,35),1.),(range(32),.1)]:
            delta=[values[a][j]-values[b][j] for j in dimensions];s=math.fsum(d*d for d in delta)
            weight=scale*(1/1638 if i<1638 else .5**.75/14746)
            expected+=weight*(math.log1p(s)-y*math.log1p(-epsilon)-(1-y)*math.log(s+epsilon))
            derivative=weight*(1/(1+s)-(1-y)/(s+epsilon))
            for j,d in zip(dimensions,delta):gradient[a][j]+=2*d*derivative;gradient[b][j]-=2*d*derivative
    source=source.to(device).requires_grad_()
    actual=model.pair_loss(source,torch.tensor(left,device=device),torch.tensor(right,device=device),torch.tensor(targets,device=device))
    got=torch.autograd.grad(actual,source)[0];oracle=torch.tensor(gradient,dtype=torch.float32,device=device)
    require(abs(float(actual)-expected)<4e-6,'Soft-target class-normalized objective differs')
    close(got,oracle,'Original soft-target occurrence gradient differs',rtol=5e-4,atol=2e-5)
    return dict(original_events=16384,positive_records=1638,zero_soft_positives=True,unique_rows=17,
                scalar_absolute_error=abs(float(actual)-expected),gradient_maximum_absolute_error=float((got-oracle).abs().max()),
                scalar_absolute_tolerance=4e-6,gradient_relative_tolerance=5e-4,gradient_absolute_tolerance=2e-5)


def qualify(device):
    device=torch.device(device)
    return dict(status='passed',backend=str(device),events=check_event_law(device),ordered_arithmetic=check_ordered_conversions(device),
                field=check_field_gradient(device),source_feature_gradients=check_source_feature_gradients(device),
                controls=check_model_controls_and_exports(device),objective=check_soft_objective(device),
                scope='Synthetic finite-field/event/loss/export qualification only. Corpus assets, roles, exposure, complete optimizer/event continuation, canonical serving/references and measured four-fit/scoring admission remain unqualified.')
