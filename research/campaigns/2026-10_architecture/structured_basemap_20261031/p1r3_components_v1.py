"""Original P1 Round3 finite encoder, canonical binary gates and Hadd consumer."""
import hashlib,math
import torch
from torch import nn
from torch.nn import functional as F


def generator(name):
    seed=int.from_bytes(hashlib.sha256((1729).to_bytes(8,'little')+name.encode()).digest()[:8],'little')&((1<<63)-1)
    return torch.Generator(device='cpu').manual_seed(seed)


def initialize(weight,name):
    nn.init.uniform_(weight,-math.sqrt(3/weight.shape[-1]),math.sqrt(3/weight.shape[-1]),generator=generator(name))


def ordered_dot(a,b):
    result=a[...,0]*b[...,0]
    for c in range(1,a.shape[-1]):result=result+a[...,c]*b[...,c]
    return result


class Encoder(nn.Module):
    def __init__(self):
        super().__init__();self.first=nn.Linear(64,128);self.last=nn.Linear(128,32)
        with torch.no_grad():initialize(self.first.weight,'encoder/W1');initialize(self.last.weight,'encoder/W2');self.first.bias.zero_();self.last.bias.zero_()
    def forward(self,t):
        g=self.last(F.silu(self.first(t)));return g/torch.sqrt(torch.sum(g*g,dim=-1,keepdim=True)+g.new_tensor(1e-8))


class Router(nn.Module):
    def __init__(self):
        super().__init__();self.weight=nn.Parameter(torch.zeros(15,32));self.bias=nn.Parameter(torch.zeros(15))
    def logits(self,z):
        value=z[:,0,None]*self.weight[None,:,0]
        for col in range(1,32):value=value+z[:,col,None]*self.weight[None,:,col]
        return value+self.bias
    def forward(self,z):
        logits=self.logits(z);right=torch.sigmoid(logits);nodes=[torch.ones(len(z),dtype=z.dtype,device=z.device)]
        for node in range(15):nodes.extend((nodes[node]*(1-right[:,node]),nodes[node]*right[:,node]))
        leaves=torch.stack(nodes[15:31],dim=1)
        # Contract prefixes are sums of descendant leaf probabilities.
        prefixes=[leaves.reshape(len(z),2**depth,16//(2**depth)).sum(-1) for depth in range(1,5)]
        return leaves,prefixes,logits
    def hard(self,z):
        logits=self.logits(z);node=torch.zeros(len(z),device=z.device,dtype=torch.int64);row=torch.arange(len(z),device=z.device);path=[]
        for depth in range(4):node=2*node+1+(logits[row,node]>0).to(torch.int64);path.append(node)
        return torch.stack(path,dim=1),logits
    @torch.no_grad()
    def project(self):
        norm=torch.linalg.vector_norm(self.weight.double(),dim=1,keepdim=True);self.weight.copy_((self.weight.double()*(8./torch.maximum(norm,norm.new_tensor(8.)))).float());self.bias.clamp_(-8.,8.)
        if not bool((torch.linalg.vector_norm(self.weight.double(),dim=1)<=8+1e-6).all()):raise FloatingPointError('Gateprojection outside declared tolerance')


class Hadd(nn.Module):
    def __init__(self):
        super().__init__();self.first=nn.Linear(64,64);self.V=nn.Parameter(torch.empty(30,16,128));self.bias=nn.Parameter(torch.zeros(30,16));self.U=nn.Parameter(torch.zeros(30,64,16));self.B=nn.Parameter(torch.empty(3,64))
        with torch.no_grad():
            initialize(self.first.weight,'head/W0');self.first.bias.zero_();initialize(self.B,'head/B')
            for node in range(30):initialize(self.V[node],f'head/node{node+1}/V')
    def forward(self,t,root,path,*,canonical=False,compiled=False):
        h=F.silu(self.first(t));features=torch.cat((h,t),dim=1);effect=torch.zeros((len(t),4,64 if not compiled else 3),device=t.device,dtype=t.dtype)
        C=(self.B.double()[None]@self.U.double()).float() if compiled else None
        for node in range(1,31):
            found=(path==node).nonzero(as_tuple=False)
            if not len(found) and not canonical:continue
            rows=found[:,0];depth=found[:,1];values=features if canonical else features[rows]
            hidden=F.silu(F.linear(values,self.V[node-1],self.bias[node-1]));e=F.linear(hidden,C[node-1] if compiled else self.U[node-1])
            effect[rows,depth]=e[rows] if canonical else e
        # Ascending ancestor sum defines the original/compiled prefix function.
        cumulative=effect[:,0];result=[]
        for depth in range(4):
            if depth:cumulative=cumulative+effect[:,depth]
            result.append(root+(cumulative if compiled else F.linear(cumulative,self.B)))
        return torch.stack(result,dim=1)


def adam(parameters):return torch.optim.Adam(parameters,lr=.001,betas=(.9,.999),eps=1e-8,weight_decay=0,amsgrad=False,foreach=False,fused=False)


def code_loss(z,left,positive,negative,valid):
    za=z[left];zp=z[positive];zn=z[negative.clamp_min(0)];score=(ordered_dot(za[:,None,:],zn)-ordered_dot(za,zp)[:,None])/.1
    score=torch.where(valid,score,torch.full_like(score,-torch.inf));return torch.logsumexp(torch.cat((torch.zeros((len(left),1),device=z.device,dtype=z.dtype),score),dim=1),dim=1).mean()


def route_parts(z,router,left,positive,negative,valid,A,B,probe_cost,beta):
    code=code_loss(z,left,positive,negative,valid);leaves,prefixes,_=router(z);cut=.25*sum((1-ordered_dot(p[left],p[positive])).mean() for p in prefixes);meanA=leaves[A].mean(0);meanB=leaves[B].mean(0);balance=16*((meanA-1/16)*(meanB-1/16)).sum();pa=leaves[A];safe=torch.where(pa>0,pa,torch.ones_like(pa));entropy=-(pa*safe.log()).sum(1).mean();capacity=(pa*probe_cost).sum(1).mean();total=code+cut+4*balance+.01*entropy+float(beta)*capacity
    return total,dict(code=code,cut=cut,balance=balance,entropy=entropy,capacity=capacity)


def head_loss(coordinates,left,right,depth,importance,positive_events=1024):
    a=coordinates[left,depth];b=coordinates[right,depth];diff=a-b;t=(diff*diff).sum(-1);base=torch.log1p(t+1e-6);loss_positive=base[:positive_events]*importance[:positive_events];loss_negative=(base[positive_events:]-torch.log(t[positive_events:]+1e-6))*importance[positive_events:]
    return (loss_positive.sum()+loss_negative.sum())/positive_events


def canonical_code(encoder,t):
    result=[]
    for begin in range(0,len(t),4096):
        block=t[begin:begin+4096];padded=torch.zeros((4096,64),device=t.device,dtype=torch.float32);padded[:len(block)]=block;result.append(encoder(padded)[:len(block)])
    return torch.cat(result) if result else t.new_empty((0,32))
