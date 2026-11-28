"""UNADMITTED P2 full-information bank, mixer and local-access fixtures.

Synthetic implementation evidence only. Source roles, event replay/retry,
canonical serving, geometry profiles and complete-card costs remain separate.
"""
from __future__ import annotations

import io
import math
import struct

import torch

from . import p2_components_v1 as model


def require(value,message):
    if not bool(value):raise AssertionError(message)


def close(actual,expected,message,*,rtol=3e-5,atol=3e-6):
    require(torch.isfinite(actual).all() and torch.isfinite(expected).all(),message+' nonfinite')
    require(torch.allclose(actual,expected,rtol=rtol,atol=atol),message)


def copied(left,right):
    a=left.state_dict();b=right.state_dict();require(a.keys()==b.keys(),'Common state keys differ')
    for key in a:require(torch.equal(a[key],b[key]) and a[key].data_ptr()!=b[key].data_ptr(),'Common tensor differs or aliases: '+key)


def optimizer_contract(optimizer,module,mask,*,stepped=False):
    parameters=dict(module.named_parameters());by_id={id(p):name for name,p in parameters.items()}
    actual=[p for group in optimizer.param_groups for p in group['params']]
    require(len(actual)==len(parameters) and len({id(p) for p in actual})==len(actual) and {id(p) for p in actual}==set(by_id),'Optimizer parameter attachment has duplicates, omissions or foreign objects')
    require(isinstance(optimizer,torch.optim.AdamW),'Registered optimizer is not AdamW')
    for group in optimizer.param_groups:
        require(group['lr']==.001 and group['betas']==(.9,.999) and group['eps']==1e-8 and group['foreach'] is False and group['fused'] is False,'AdamW numerical defaults changed')
        require(not any(group.get(key,False) for key in ('amsgrad','maximize','capturable','differentiable')),'AdamW optional mode changed')
        for parameter in group['params']:
            require(group['weight_decay']==mask[by_id[id(parameter)]],'Actual optimizer decay group disagrees with frozen mask')
            if stepped:
                state=optimizer.state[parameter]
                require(int(state['step'])==1 and state['step'].dtype==torch.float32,'Synthetic AdamW step state changed')
                for key in ('exp_avg','exp_avg_sq'):
                    value=state[key];require(value.dtype==parameter.dtype==torch.float32 and value.shape==parameter.shape and bool(torch.isfinite(value).all()),'AdamW moment precision/shape/finiteness changed')


def check_bank(device):
    bank=model.FullInputBank().to(device)
    require(bank.packed_signs.dtype==torch.uint8 and bank.permutation.dtype==torch.uint16,'Compact bank descriptor dtype changed')
    require(sum(v.numel()*v.element_size() for v in bank.buffers())==2176,'Compact bank descriptor size changed')
    bits=bank.packed_signs.cpu().tolist();signs=[1-2*((bits[i//8]>>(i%8))&1) for i in range(1024)]
    permutation=bank.permutation.cpu().tolist();require(sorted(permutation)==list(range(1024)),'Bank permutation is not bijective')
    # The independent dense-matrix definition uses parity of integer i&j.
    # Sparse basis rows avoid constructing an unnecessary1024-square matrix.
    indices=(0,1,31,32,127,255,767,768,1023)
    basis=torch.zeros((len(indices),1024),dtype=torch.float32,device=device)
    for row,index in enumerate(indices):basis[row,index]=1.
    got=model.hadamard1024(basis)
    want=torch.tensor([[(-1. if (index&column).bit_count()%2 else 1.)/32 for column in range(1024)] for index in indices],dtype=torch.float32,device=device)
    require(torch.equal(got,want),'Walsh-Hadamard butterfly ordering differs from independent parity definition')
    x=torch.tensor([[math.sin(row*.31+j*.021) for j in range(768)] for row in range(3)],dtype=torch.float32,device=device,requires_grad=True)
    raw=bank(x);selected=(0,1,17,31,63,127,255,511,767,1023)
    expected=[]
    values=x.detach().cpu().tolist();offset=bank.offset.detach().cpu().flatten().tolist()
    for row in values:
        expected.append([math.fsum(row[j]*signs[j]*(-1. if (j&permutation[k]).bit_count()%2 else 1.)/32 for j in range(768))+offset[k] for k in selected])
    close(raw.flatten(1)[:,list(selected)],torch.tensor(expected,dtype=torch.float32,device=device),'Independent signed/permuted bank values',rtol=3e-6,atol=2e-6)
    weights=[(-1.)**j*(j+1)/10 for j in range(len(selected))]
    loss=(raw[0].flatten()[list(selected)]*x.new_tensor(weights)).sum()
    gradient=torch.autograd.grad(loss,x,retain_graph=True)[0]
    expected_gradient=[math.fsum(w*signs[j]*(-1. if (j&permutation[k]).bit_count()%2 else 1.)/32 for w,k in zip(weights,selected)) for j in range(768)]
    close(gradient[0],x.new_tensor(expected_gradient),'Independent bank input adjoint',rtol=3e-6,atol=2e-7)
    require(bool((gradient[1:]==0).all()),'Bank mixes different records')
    close(bank.inverse_input(raw),x,'Raw bank inverse at zero learned augmentation',rtol=2e-5,atol=2e-6)
    with torch.no_grad():bank.extra.weight.copy_(torch.sin(torch.arange(256*768,dtype=torch.float32,device=device)*.03).reshape(256,768)*.002)
    changed=bank(x.detach());close(bank.inverse_input(changed),x.detach(),'Raw bank inverse at nonzero learned augmentation',rtol=2e-5,atol=2e-6)
    difference=x.detach()[0]-x.detach()[1];extra=bank.extra(difference)
    actual=(changed[0]-changed[1]).double().square().sum();expected= difference.double().square().sum()+extra.double().square().sum()
    close(actual,expected,'Full-information bank distance identity',rtol=3e-6,atol=2e-6)
    return dict(descriptor_bytes=2176,basis_rows=len(indices),independent_parity_definition=True,
                raw_input_inverse_zero_and_nonzero_augmentation=True,record_isolation=True)


def scalar_attention(query,key,value,cotangent):
    batch=len(query);nquery=len(query[0]);nkey=len(key[0]);out=[]
    dq=[[[0.]*64 for _ in range(nquery)] for _ in range(batch)]
    dk=[[[0.]*64 for _ in range(nkey)] for _ in range(batch)]
    dv=[[[0.]*64 for _ in range(nkey)] for _ in range(batch)]
    for row in range(batch):
        output=[]
        for qi in range(nquery):
            result=[]
            for head in range(2):
                channels=range(head*32,(head+1)*32)
                logits=[math.fsum(query[row][qi][d]*key[row][ki][d] for d in channels)/math.sqrt(32.) for ki in range(nkey)]
                maximum=max(logits);mass=[math.exp(x-maximum) for x in logits];total=math.fsum(mass);weight=[x/total for x in mass]
                values=[math.fsum(weight[ki]*value[row][ki][d] for ki in range(nkey)) for d in channels]
                result.extend(values)
                for ki in range(nkey):
                    derivative=weight[ki]*math.fsum(cotangent[row][qi][d]*(value[row][ki][d]-values[d-head*32]) for d in channels)
                    for d in channels:
                        dq[row][qi][d]+=derivative*key[row][ki][d]/math.sqrt(32.)
                        dk[row][ki][d]+=derivative*query[row][qi][d]/math.sqrt(32.)
                        dv[row][ki][d]+=weight[ki]*cotangent[row][qi][d]
            output.append(result)
        out.append(output)
    return out,(dq,dk,dv)


def check_attention(device):
    results=[]
    for dtype in (torch.float64,torch.float32):
        def values(rows,scale,offset):
            return torch.tensor([[[math.sin(i*.31+j*.29+k*scale+offset) for k in range(64)] for j in range(rows)] for i in range(3)],dtype=dtype,device=device)
        q=values(2,.031,.2).requires_grad_();k=values(3,.027,.7).requires_grad_();v=values(3,.043,-.4).requires_grad_();cotangent=values(2,.071,.1)
        expected,derivatives=scalar_attention(q.detach().cpu().tolist(),k.detach().cpu().tolist(),v.detach().cpu().tolist(),cotangent.cpu().tolist())
        output=model.attention(q,k,v);gradient=torch.autograd.grad((output*cotangent).sum(),(q,k,v))
        rtol,atol=(2e-11,2e-12) if dtype==torch.float64 else (4e-5,3e-6)
        close(output,torch.tensor(expected,dtype=dtype,device=device),'Independent two-head attention',rtol=rtol,atol=atol)
        maximum=0.
        for actual,want in zip(gradient,derivatives):
            target=torch.tensor(want,dtype=dtype,device=device);close(actual,target,'Independent attention query/key/value adjoint',rtol=rtol,atol=atol)
            maximum=max(maximum,float((actual-target).abs().max()))
        # Adding/changing a record cannot affect another record's attention.
        changed=v.detach().clone();changed[1]+=9
        again=model.attention(q.detach(),k.detach(),changed)
        require(torch.equal(again[0],output.detach()[0]) and torch.equal(again[2],output.detach()[2]),'Feature attention crossed record axis')
        results.append(dict(dtype=str(dtype),maximum_adjoint_absolute_error=maximum,relative_tolerance=rtol,absolute_tolerance=atol))
    return dict(comparisons=results,independent_softmax_and_vjp=True,record_isolation=True)


def affine_activity(module,label):
    require(all(p.grad is not None and bool(torch.isfinite(p.grad).all()) for p in module.parameters() if p.requires_grad),label+' missing/nonfinite trainable gradient')
    for name,layer in module.named_modules():
        if isinstance(layer,(torch.nn.Linear,torch.nn.LayerNorm)):
            values=list(layer.parameters())
            require(any(bool((p.grad!=0).any()) for p in values),label+' inactive affine/normalization group '+name)
    for name,parameter in module.named_parameters():
        if name.endswith('offset'):require(bool((parameter.grad!=0).any()),label+' inactive learned offset '+name)


def check_roots(device):
    attention,gated=model.root_pair()
    require([sum(p.numel() for p in item.parameters()) for item in (attention,gated)]==[368931,368611],'Root parameter count changed')
    for name in ('bank','code','overview'):copied(getattr(attention,name),getattr(gated,name))
    attention.to(device);gated.to(device)
    x=torch.sin(torch.arange(8*768,dtype=torch.float32,device=device)*.031).reshape(8,768)
    first=attention(x);second=gated(x)
    for a,b in zip(first,second):require(torch.equal(a,b),'Zero-outer roots do not start at one common function')
    require(torch.equal(first[2],first[3]),'Initial residual mixer is not identity')
    masks={}
    for root in (attention,gated):
        optimizer,mask=model.optimizer(root);masks[root.kind]=mask
        expected={id(layer.weight) for layer in root.modules() if isinstance(layer,torch.nn.Linear)}
        for name,parameter in root.named_parameters():require(mask[name]==(1e-4 if id(parameter) in expected else 0.),'Affine-only decay mask changed')
        optimizer_contract(optimizer,root,mask)
        y,p,_,_=root(x);loss=y.square().mean()+.25*p.square().mean();loss.backward()
        for block in root.blocks:
            interiors=(block.query,block.key,block.value,block.ffn_first) if root.kind=='A' else (block.expansion,block.spatial)
            outers=(block.output,block.ffn_last) if root.kind=='A' else (block.output,)
            for layer in interiors:require(all(p.grad is not None and bool((p.grad==0).all()) for p in layer.parameters()),'Zero outer failed to suppress initial interior gradient')
            for layer in outers:require(any(p.grad is not None and bool((p.grad!=0).any()) for p in layer.parameters()),'Zero outer cannot open its branch')
        torch.nn.utils.clip_grad_norm_(root.parameters(),1.,error_if_nonfinite=True);optimizer.step()
        optimizer_contract(optimizer,root,mask,stepped=True);optimizer.zero_grad(set_to_none=True)
        y,p,_,_=root(x);(y.square().mean()+.25*p.square().mean()).backward();affine_activity(root,root.kind+' after outer update')
        buffer=io.BytesIO();torch.save(root.state_dict(),buffer);buffer.seek(0)
        restored=model.FullInputRoot(root.kind).to(device);restored.load_state_dict(torch.load(buffer,map_location=device,weights_only=True))
        with torch.no_grad():
            for a,b in zip(root(x),restored(x)):require(torch.equal(a,b),'Exact synthetic root reload changed outputs')
    for stage,warmup,horizon,prefix in (('root',4096,650874,81920),('local',1024,65536,32768)):
        for update in (0,warmup-1,warmup,warmup+1,prefix,(warmup+horizon)//2,horizon-1):
            expected=.001*(update+1)/warmup if update<warmup else 1e-5+.00099*(1+math.cos(math.pi*(update-warmup)/(horizon-warmup)))/2
            require(abs(model.learning_rate(update,stage)-expected)<1e-15,'Fixed warmup/cosine horizon changed')
        try:model.learning_rate(horizon,stage)
        except ValueError:pass
        else:raise AssertionError('Terminal schedule cursor accepted')
    return dict(parameters=dict(A=368931,G=368611),common_function_and_nonalias_copies=True,
                zero_outer_gradient_opening=True,actual_optimizer_updates=2,affine_only_decay=True,
                exact_synthetic_reload=True,decay_mask_entries={k:len(v) for k,v in masks.items()})


def check_local_access(device):
    full,bottleneck,gated=model.local_roster();copied(full,bottleneck);copied(full.charts,gated.charts)
    require([sum(p.numel() for p in item.parameters()) for item in (full,bottleneck,gated)]==[47555,47555,48393],'Local roster parameter counts changed')
    results=[]
    for name,head in (('full',full),('p_only',bottleneck),('gated',gated)):
        head.to(device)
        code=torch.sin(torch.arange(16*32,dtype=torch.float32,device=device)*.07).reshape(16,32).requires_grad_()
        raw=torch.sin(torch.arange(16*16*64,dtype=torch.float32,device=device)*.013).reshape(16,16,64).requires_grad_()
        mixed=torch.cos(torch.arange(16*16*64,dtype=torch.float32,device=device)*.021).reshape(16,16,64).requires_grad_()
        charts=torch.arange(16,device=device);output=head(code,raw,mixed,charts)
        derivative=torch.autograd.grad(output.square().sum(),(code,raw,mixed),retain_graph=True)
        require(bool(torch.isfinite(derivative[0]).all()) and bool((derivative[0]!=0).any()),'Local head lost code access')
        for value in derivative[1:]:
            require(bool(torch.isfinite(value).all()),'Nonfinite source-feature access derivative')
            require(bool((value==0).all()) if name=='p_only' else bool((value!=0).any()),'Local full/p-only value access changed')
        changed=head(code,raw+3,mixed-2,charts)
        if name=='p_only':require(torch.equal(output,changed),'p-only output depends on forbidden values')
        else:require(not torch.equal(output,changed),'Full-value head ignores available features')
        if name=='gated':
            with torch.no_grad():
                baseline=head.value_output(torch.cat((raw,mixed),dim=-1).flatten(1))+head.code_skip(code)
                require(torch.equal(output,baseline),'Initial gated decoder is not an unconstrained2048-value bypass')
            optimizer,mask=model.optimizer(head)
            require(mask['charts.weight']==0.,'Gated chart embedding acquired weight decay')
            expected={id(layer.weight) for layer in head.modules() if isinstance(layer,torch.nn.Linear)}
            for parameter_name,parameter in head.named_parameters():require(mask[parameter_name]==(1e-4 if id(parameter) in expected else 0.),'Gated affine-only decay mask changed')
            optimizer_contract(optimizer,head,mask);output.square().mean().backward()
            require(all(p.grad is not None and bool((p.grad==0).all()) for p in head.controller.parameters()),'Zero gate output did not suppress initial controller gradient')
            require(any(p.grad is not None and bool((p.grad!=0).any()) for p in head.gate_output.parameters()),'Gate outer layer cannot open controller')
            optimizer.step();optimizer_contract(optimizer,head,mask,stepped=True);optimizer.zero_grad(set_to_none=True)
            head(code.detach(),raw.detach(),mixed.detach(),charts).square().mean().backward();affine_activity(head,'Gated local after outer update')
        else:output.square().mean().backward();affine_activity(head,name+' local')
        require(head.charts.weight.grad is not None and bool((head.charts.weight.grad.abs().sum(dim=1)>0).all()),'A named local chart has no activity')
        results.append(dict(head=name,raw_and_mixed_access=name!='p_only',code_access=True))
    return dict(heads=results,full_and_p_only_same_initial_tensors=True,shared_chart_embeddings_copied=True,
                gated_value_dimension=2048,gated_controller_dimension=19,actual_optimizer_updates=1,
                scope='Fixed-chart access and gradient activity, not useful discarded information or eligible-chart serving.')


def f32(value):return struct.unpack('<f',struct.pack('<f',value))[0]


def scalar_bce(coordinates,left,right,labels):
    gradient=[[0.]*len(coordinates[0]) for _ in coordinates];total=0.
    for a,b,y in zip(left,right,labels):
        delta=[x-z for x,z in zip(coordinates[a],coordinates[b])];s=math.fsum(x*x for x in delta)
        raw=1/(1+s);q=min(f32(1-1e-7),max(f32(1e-7),raw));total+=-y*math.log(q)-(1-y)*math.log1p(-q)
        if f32(1e-7)<raw<f32(1-1e-7):
            scale=2*(1/(1+s)-(1-y)/s)/16384
            for d,value in enumerate(delta):gradient[a][d]+=scale*value;gradient[b][d]-=scale*value
    return total/16384,gradient


def check_objective(device):
    overview=torch.tensor([[row*.23,(-1.)**row*.5,row*.19] for row in range(17)],dtype=torch.float32,device=device,requires_grad=True)
    code=torch.tensor([[math.sin(row*.37+dim*.19) for dim in range(32)] for row in range(17)],dtype=torch.float32,device=device,requires_grad=True)
    left=[i%17 for i in range(16384)];right=[(i*3+1)%17 for i in range(16384)];labels=[1.]*1638+[0.]*14746
    indices=[torch.tensor(x,dtype=torch.int64,device=device) for x in (left,right)];target=torch.tensor(labels,dtype=torch.float32,device=device)
    scalar_y,grad_y=scalar_bce(overview.detach().cpu().tolist(),left,right,labels)
    scalar_p,grad_p=scalar_bce(code.detach().cpu().tolist(),left,right,labels)
    losses=model.event_losses(overview,code,*indices,target,'root');loss=losses.sum()/16384
    got_y,got_p=torch.autograd.grad(loss,(overview,code),retain_graph=True)
    require(abs(float(loss)-(scalar_y+.25*scalar_p))<1e-5,'Independent full event objective differs')
    close(got_y,overview.new_tensor(grad_y),'Full multiplicity display gradient',rtol=8e-5,atol=6e-6)
    close(got_p,.25*code.new_tensor(grad_p),'Full multiplicity code gradient',rtol=8e-5,atol=6e-6)
    total=overview.new_tensor(0.)
    for start,end in ((0,317),(317,8192),(8192,16384)):
        total=total+model.event_losses(overview,code,indices[0][start:end],indices[1][start:end],target[start:end],'root').sum()/16384
    slices=torch.autograd.grad(total,(overview,code))
    close(total,loss.detach(),'Unequal slices changed event normalization',rtol=2e-6,atol=2e-6)
    for a,b in zip(slices,(got_y,got_p)):close(a,b,'Unequal slice accumulation changed event mean',rtol=8e-5,atol=6e-6)
    local=model.event_losses(overview,code,*indices,target,'local').mean();require(abs(float(local)-scalar_y)<1e-5,'Local objective retained hidden-code loss')
    return dict(events=16384,positive_events=1638,negative_events=14746,original_occurrences=True,
                root_code_weight=.25,local_code_weight=0.,unequal_accumulation_slices=[317,7875,8192],
                scope='Independent controlled-coordinate radial BCE and occurrence mean; actual sampler/retry/accumulation wrapper remains unqualified.')


def qualify(device):
    device=torch.device(device)
    require(not torch.is_autocast_enabled(device.type),'P2 fixtures require the registered no-AMP arithmetic')
    return dict(status='passed',backend=str(device),bank=check_bank(device),attention=check_attention(device),
                roots=check_roots(device),local=check_local_access(device),objective=check_objective(device),
                actual_optimizer_updates_per_invocation=3,
                scope='Synthetic primitive qualification only. No corpus events, complete cost, root/local role bindings, frozen encoder/routing, canonical4096-serving or scientific profiles are qualified.')
