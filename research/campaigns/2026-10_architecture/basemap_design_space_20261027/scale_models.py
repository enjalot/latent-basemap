"""Explicit static, independent and shared residual functions at two learned levels."""
from .common import *
import copy
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

ARMS=['static','independent','shared','width','independent_matched']


def mlp(width,input_dim=768):
    net=nn.Sequential(nn.Linear(input_dim,width),nn.SiLU(),nn.Linear(width,width),nn.SiLU(),nn.Linear(width,2))
    nn.init.zeros_(net[-1].weight);nn.init.zeros_(net[-1].bias)
    return net


class ResidualLevels(nn.Module):
    def __init__(self,arm,bound):
        super().__init__();self.arm=arm;self.bound=float(bound)
        torch.manual_seed(2026102771)
        base=mlp(512)
        if arm=='static':self.heads=nn.ModuleList([base])
        elif arm=='independent':self.heads=nn.ModuleList([base,copy.deepcopy(base)])
        elif arm=='shared':
            self.embedding=nn.Embedding(2,32);nn.init.zeros_(self.embedding.weight)
            head=mlp(512,800)
            with torch.no_grad():
                head[0].weight[:,:768].copy_(base[0].weight);head[0].bias.copy_(base[0].bias)
                head[2].load_state_dict(base[2].state_dict());head[4].load_state_dict(base[4].state_dict())
            self.heads=nn.ModuleList([head])
        elif arm=='width':
            torch.manual_seed(2026102771);self.heads=nn.ModuleList([mlp(521)])
        elif arm=='independent_matched':
            torch.manual_seed(2026102771);head=mlp(311);self.heads=nn.ModuleList([head,copy.deepcopy(head)])
        else:raise ValueError(arm)

    def forward(self,x,level):
        if level==0:return torch.zeros((len(x),2),device=x.device,dtype=x.dtype)
        if level not in (1,2):raise ValueError(level)
        if self.arm=='shared':
            emb=self.embedding.weight[level-1].expand(len(x),-1)
            y=self.heads[0](torch.cat((x,emb),dim=1))
        else:y=self.heads[level-1 if len(self.heads)==2 else 0](x)
        return self.bound*torch.tanh(y)


def setup():
    from basemap.run_controller import require_active_lease
    require_active_lease();torch.set_num_threads(4);torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    torch.cuda.set_per_process_memory_fraction(.8)


def load_data(report,device='cuda'):
    result={}
    for name in ['standard_features','parent_coordinates','pairs','target_distances','anchor_draws']:
        a=np.load(checked(report['artifacts'][name]))
        if np.issubdtype(a.dtype,np.integer):a=a.astype(np.int64)
        result[name]=torch.from_numpy(a).to(device)
    result['scales']={int(k):v for k,v in report['training_scales']['parent'].items()}
    result['horizon']=16384
    return result


def optimizer(model):
    return torch.optim.AdamW(model.parameters(),lr=3e-4,weight_decay=.01,foreach=False)


def update(model,opt,data,step):
    level=1 if step%2==0 else 2;size=256 if level==1 else 32
    pairs=data['pairs'][step];anchors=data['anchor_draws'][step]
    rows=torch.cat((pairs.reshape(-1),anchors));delta=model(data['standard_features'][rows],level)
    count=pairs.numel();z=data['parent_coordinates'][pairs]+delta[:count].reshape(-1,2,2)
    dist=torch.linalg.vector_norm(z[:,0]-z[:,1],dim=1)/data['scales'][size]
    relation=F.huber_loss(dist,data['target_distances'][step],delta=.1)
    anchor=(delta[count:]/model.bound).square().mean();loss=relation+.001*anchor
    if not torch.isfinite(loss):raise FloatingPointError('Nonfinite student loss')
    lr=3e-4*.5*(1+math.cos(math.pi*step/data['horizon']))
    for group in opt.param_groups:group['lr']=lr
    opt.zero_grad(set_to_none=True);loss.backward()
    norm=torch.nn.utils.clip_grad_norm_(model.parameters(),float('inf'),error_if_nonfinite=True)
    opt.step()
    return torch.stack((relation.detach(),anchor.detach(),norm.detach()))


def save_checkpoint(path,model,opt,next_step,extra=None):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_suffix('.tmp')
    torch.save(dict(model=model.state_dict(),optimizer=opt.state_dict(),next_step=next_step,
        cpu_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state_all(),extra=extra),temp)
    os.replace(temp,path)


def restore(path,model,opt):
    state=torch.load(path,map_location='cuda',weights_only=False)
    model.load_state_dict(state['model']);opt.load_state_dict(state['optimizer'])
    torch.set_rng_state(state['cpu_rng'].cpu());torch.cuda.set_rng_state_all([s.cpu() for s in state['cuda_rng']])
    return state['next_step']


def forward_fixed(model,standard,level,batch=8192):
    model.eval();out=np.empty((len(standard),2),np.float32)
    device=next(model.parameters()).device
    with torch.inference_mode():
        for start in range(0,len(standard),batch):
            part=np.asarray(standard[start:start+batch],np.float32)
            pad=part[np.minimum(np.arange(batch),len(part)-1)]
            out[start:start+len(part)]=model(torch.from_numpy(pad).to(device),level).cpu().numpy()[:len(part)]
    return out


def state_equal(a,b):
    return all(torch.equal(v,b.state_dict()[k]) for k,v in a.state_dict().items())
