"""One fixed small MLP; zero output initialization gives zero displacement."""
import math
import torch
from torch import nn

class ResidualTeacher(nn.Module):
    def __init__(self,d):
        super().__init__()
        self.network=nn.Sequential(nn.Linear(768,1024),nn.SiLU(),nn.Linear(1024,512),nn.SiLU(),
            nn.Linear(512,256),nn.SiLU(),nn.Linear(256,d))
        nn.init.zeros_(self.network[-1].weight);nn.init.zeros_(self.network[-1].bias)
    def forward(self,x):return self.network(x*math.sqrt(768))

def fresh(d):
    torch.manual_seed(2026101817+d)
    model=ResidualTeacher(d).cuda()
    optimizer=torch.optim.AdamW(model.parameters(),lr=3e-4,betas=(.9,.999),eps=1e-8,weight_decay=.01,foreach=False,fused=False)
    generator=torch.Generator(device='cuda').manual_seed(2026101917+d)
    return model,optimizer,generator

def step(model,optimizer,generator,features,targets,fit_ids):
    rows=fit_ids[torch.randint(len(fit_ids),(4096,),generator=generator,device='cuda')]
    optimizer.zero_grad(set_to_none=True)
    with torch.autocast('cuda',dtype=torch.bfloat16):prediction=model(features[rows])
    loss=(prediction.float()-targets[rows]).square().mean()
    loss.backward()
    norm=torch.nn.utils.clip_grad_norm_(model.parameters(),5.,error_if_nonfinite=True)
    assert torch.isfinite(loss).item()
    optimizer.step()
    return float(loss.detach()),float(norm)

def save_state(path,model,optimizer,generator,updates):
    torch.save({'model':model.state_dict(),'optimizer':optimizer.state_dict(),
        'sampler_rng':generator.get_state(),'updates':updates},path)

def load_state(path,d):
    model,optimizer,generator=fresh(d)
    state=torch.load(path,weights_only=False,map_location='cuda')
    model.load_state_dict(state['model']);optimizer.load_state_dict(state['optimizer'])
    generator.set_state(state['sampler_rng'].cpu())
    return model,optimizer,generator,state['updates']

def equal(a,b):
    if isinstance(a,torch.Tensor):assert torch.equal(a.cpu(),b.cpu())
    elif isinstance(a,dict):
        assert a.keys()==b.keys()
        for k in a:equal(a[k],b[k])
    elif isinstance(a,(list,tuple)):
        assert len(a)==len(b)
        for x,y in zip(a,b):equal(x,y)
    else:assert a==b

@torch.no_grad()
def predict(model,features,rows,batch=2048):
    model.eval();parts=[]
    for begin in range(0,len(rows),batch):parts.append(model(features[rows[begin:begin+batch]]).float().cpu())
    model.train()
    return torch.cat(parts).numpy()
