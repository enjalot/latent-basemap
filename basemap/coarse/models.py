"""Learned routing and checkpoint adapters without data lookups."""
import numpy as np
import torch
from torch import nn
from .architectures import ResidualBottleneckMLP,MLP

def learned_router(state=None,device='cpu'):
    m=nn.Sequential(nn.Linear(768,256),nn.GELU(),nn.Linear(256,256),nn.GELU(),nn.Linear(256,64)).to(device)
    if state is not None:m.load_state_dict(state)
    return m.eval()

@torch.no_grad()
def parent_routes(router,x):
    """Stable top-two parent scores and the declared inclusive blend boundary."""
    scores=router(x).reshape(-1,16,4).amax(2)
    indices=torch.argsort(scores,dim=1,descending=True,stable=True)[:,:2]
    values=scores.gather(1,indices)
    boundary=(values[:,0]-values[:,1])<=np.log(3.0)
    return indices,values,boundary

def global_checkpoint(path,device='cpu'):
    p=torch.load(path,map_location='cpu',weights_only=False)
    state=next((p[k] for k in ['model_state_dict','model','state_dict'] if k in p and isinstance(p[k],dict)),None)
    if state is None and all(torch.is_tensor(x) for x in p.values()):state=p
    if state is None:raise ValueError('Unrecognized global checkpoint keys: '+str(list(p)))
    if 'proj_in.weight' in state:
        width,indim=state['proj_in.weight'].shape;outdim=state['proj_out.weight'].shape[0]
        depth=len({k.split('.')[1] for k in state if k.startswith('blocks.')})+1
        neck=state['down.0.weight'].shape[0]/width
        model=ResidualBottleneckMLP(indim,width,outdim,num_layers=depth,neck_fraction=neck)
    elif 'model.0.weight' in state:
        linear=[(int(k.split('.')[1]),v) for k,v in state.items() if k.startswith('model.') and k.endswith('.weight') and v.ndim==2]
        linear.sort();width,indim=linear[0][1].shape;outdim=linear[-1][1].shape[0]
        model=MLP(indim,width,outdim,num_layers=len(linear)-1)
    else:raise ValueError('Unsupported global state: '+str(list(state)[:10]))
    model.load_state_dict(state);return model.to(device).eval(),dict(input_dim=indim,width=width,dimension=outdim,parameters=sum(v.numel() for v in model.parameters()))

@torch.no_grad()
def forward_global(model,x,batch=4096,input_policy='canonical_float32'):
    x=np.asarray(x,np.float32);device=next(model.parameters()).device
    outdim=next(v.shape[0] for k,v in reversed(list(model.state_dict().items())) if k.endswith('weight') and v.ndim==2)
    result=np.empty((len(x),outdim),np.float32)
    for start in range(0,len(x),batch):
        a=np.array(x[start:start+batch],copy=True)
        if input_policy=='canonical_float16_roundtrip':a=a.astype(np.float16).astype(np.float32)
        elif input_policy!='canonical_float32':raise ValueError(input_policy)
        buf=torch.zeros((batch,x.shape[1]),device=device,dtype=torch.float32);buf[:len(a)]=torch.as_tensor(a,device=device)
        result[start:start+len(a)]=model(buf)[:len(a)].cpu().numpy()
    return result

class ResidualFeatures(nn.Module):
    """Checkpoint-compatible three-layer residual bottleneck feature body."""
    def __init__(self,width):
        super().__init__();neck=width*3//4
        self.proj_in=nn.Linear(768,width)
        self.down=nn.Sequential(nn.Linear(width,neck),nn.ReLU())
        self.blocks=nn.ModuleList([nn.Sequential(nn.Linear(neck,neck),nn.ReLU()) for _ in range(2)])
        self.up=nn.Sequential(nn.Linear(neck,width),nn.ReLU())
    def forward(self,x):
        x=self.down(torch.relu(self.proj_in(x)))
        for block in self.blocks:x=x+block(x)
        return self.up(x)

class CoarseStudent(nn.Module):
    """One coarse coordinate head, optionally selected by a frozen parent router.

    A gated model shares its body across 16 parent outputs. It never produces
    fine-window coordinates. Blending changes inference, not fitted weights.
    """
    def __init__(self,width,dimension,mode='global',router_state=None,device='cpu',architecture='shallow'):
        super().__init__();self.width=width;self.dimension=dimension;self.mode=mode
        if mode not in ['global','gated']:raise ValueError(mode)
        if architecture=='shallow':self.body=nn.Sequential(nn.Linear(768,width),nn.GELU(),nn.Linear(width,width),nn.GELU())
        elif architecture=='residual':self.body=ResidualFeatures(width)
        else:raise ValueError(architecture)
        self.head=nn.Linear(width,dimension*(16 if mode=='gated' else 1))
        self.router=learned_router(router_state,device='cpu') if mode=='gated' else None
        if self.router is not None:
            for p in self.router.parameters():p.requires_grad_(False)
        self.to(device)
    def forward(self,x,routing='hard'):
        z=self.head(self.body(x))
        if self.mode=='global':return z
        z=z.reshape(-1,16,self.dimension)
        indices,values,boundary=parent_routes(self.router,x)
        rows=torch.arange(len(x),device=x.device)
        primary=z[rows,indices[:,0]]
        if routing=='hard':return primary
        if routing!='blend':raise ValueError(routing)
        weights=torch.softmax(values,dim=1)
        blend=weights[:,0,None]*primary+weights[:,1,None]*z[rows,indices[:,1]]
        return torch.where(boundary[:,None],blend,primary)

def parameter_count(width,dimension,mode='global',architecture='shallow'):
    outputs=dimension*(16 if mode=='gated' else 1)
    router=279104 if mode=='gated' else 0
    if architecture=='shallow':return width*width+(770+outputs)*width+outputs+router
    if architecture=='residual':
        neck=width*3//4
        return (770+outputs)*width+2*neck*width+2*neck*neck+3*neck+outputs+router
    raise ValueError(architecture)
