"""Small dense coordinate optimizer; unchanged native sampling and pair loss."""
import copy
import os
from pathlib import Path
import numpy as np
import torch
import native

def make(initial,device):
    coordinates=torch.nn.Parameter(torch.as_tensor(initial,dtype=torch.float32,device=device).clone())
    optimizer=torch.optim.AdamW([coordinates],lr=.01,betas=(.9,.999),eps=1e-8,weight_decay=0,foreach=False,fused=False)
    return coordinates,optimizer

def labels_for(device):
    return torch.cat([torch.ones(native.POSITIVES,device=device),torch.zeros(native.BATCH-native.POSITIVES,device=device)])

def update(coordinates,optimizer,neighbors,generator,labels):
    source,target=native.sample(neighbors,generator)
    optimizer.zero_grad(set_to_none=True)
    loss=native.loss_function(coordinates[source],coordinates[target],labels)
    if not bool(torch.isfinite(loss)):raise ArithmeticError('Nonfinite coordinate loss')
    loss.backward()
    norm=torch.nn.utils.clip_grad_norm_([coordinates],1.,error_if_nonfinite=True)
    optimizer.step()
    return loss.detach(),norm.detach()

def cpu(value):
    if isinstance(value,torch.Tensor):return value.detach().cpu().clone()
    if isinstance(value,dict):return {k:cpu(v) for k,v in value.items()}
    if isinstance(value,list):return [cpu(v) for v in value]
    if isinstance(value,tuple):return tuple(cpu(v) for v in value)
    return copy.deepcopy(value)

def capture(coordinates,optimizer,generator,updates,binding):
    return {'coordinates':cpu(coordinates),'optimizer':cpu(optimizer.state_dict()),
        'generator':generator.get_state().cpu().clone(),'completed_updates':int(updates),'binding':copy.deepcopy(binding)}

def restore(state,device):
    coordinates,optimizer=make(state['coordinates'],device)
    optimizer.load_state_dict(copy.deepcopy(state['optimizer']))
    generator=torch.Generator(device=device);generator.set_state(state['generator'])
    return coordinates,optimizer,generator

def save(path,state):
    path=Path(path);temporary=path.with_name(path.name+'.tmp')
    with temporary.open('wb') as f:
        torch.save(state,f);f.flush();os.fsync(f.fileno())
    os.replace(temporary,path)

def same(left,right):
    if isinstance(left,torch.Tensor):return isinstance(right,torch.Tensor) and left.dtype==right.dtype and torch.equal(left.cpu(),right.cpu())
    if isinstance(left,dict):return left.keys()==right.keys() and all(same(left[k],right[k]) for k in left)
    if isinstance(left,(list,tuple)):return type(left)==type(right) and len(left)==len(right) and all(same(a,b) for a,b in zip(left,right))
    return left==right

def independent_pair_oracle(source,target,labels):
    """FP64 closed-form loss/gradient, treating the geometry weights as fixed."""
    source=np.asarray(source,dtype=np.float64);target=np.asarray(target,dtype=np.float64);labels=np.asarray(labels,dtype=np.float64)
    delta=source-target;r2=np.sum(delta*delta,axis=1)
    lower,upper=float(np.float32(1e-7)),float(np.float32(1-1e-7))
    raw=1/(1+1.9328*r2**.7905);q=np.clip(raw,lower,upper)
    bce=-labels*np.log(q)-(1-labels)*np.log1p(-q)
    negative=labels<.5
    endpoints=np.concatenate([source,target]);radius=np.quantile(np.linalg.norm(endpoints-endpoints.mean(axis=0),axis=1),.9)
    separation=np.sqrt(r2);weights=1+(negative&(separation>=.1*radius)&(separation<=.4*radius)).astype(float)
    losses=np.where(negative,4*np.tanh(bce/4),bce)
    dq=np.zeros_like(q);active=(r2>0)&(raw>lower)&(raw<upper)
    dq[active]=-1.9328*.7905*r2[active]**(-.2095)/(1+1.9328*r2[active]**.7905)**2
    cap=np.where(negative,1-np.tanh(bce/4)**2,1)
    slope=weights/weights.sum()*cap*(q-labels)/(q*(1-q))*dq
    return float(np.dot(weights,losses)/weights.sum()),2*delta*slope[:,None],weights
