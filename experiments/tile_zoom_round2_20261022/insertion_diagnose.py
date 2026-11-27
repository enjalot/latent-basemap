"""Locate permutation-sensitive arithmetic before accepting new placements."""
from .common import *
import numpy as np


def run():
    from experiments.tile_zoom_20261022.teacher import setup,insert
    from .project import coordinates,parent_path
    from .sources import Source
    from .tiles import grid_from_training,owner_bounds
    from .insertion import CachedInsertion,decode_bounds
    torch=setup();ds='openalex-denseon';source=Source(ds)
    parent=read(parent_path(ds,262144));f=read(OLDROOT/'fits'/f'{ds}-262144-N2-teacher_tile_only-s42/fit_receipt.json')
    train=coordinates(parent,'train_2m');tc=coordinates(f,'train_2m',2);grid=grid_from_training(train)
    ix=np.array([0,17,1023,2048,4095]);perm=np.array([4,2,0,3,1]);inverse=np.argsort(perm)
    q=coordinates(parent,'dev_queries')[ix];ids=source.arrays('dev_queries')[1][ix]
    rec=read(OLDROOT/'teacher-neighbors262'/ds/'complete.json')['roles']['dev_queries']['neighbors'];aa=np.load(rec['path'])[ix]
    old,_=insert(q,ids,aa,train,tc,grid,2,'tile_only');op,_=insert(q[perm],ids[perm],aa[perm],train,tc,grid,2,'tile_only')
    legacy_delta=float(np.max(np.abs(old-op[inverse])))
    cache=CachedInsertion(train,tc,grid,2)
    from .tiles import numpy_owner
    def context(q,ids,anchors):
        take=np.minimum(np.arange(1024),len(q)-1);q=q[take];ids=ids[take];anchors=anchors[take]
        own=numpy_owner(q,grid,2);positive=np.all(cache.owner[anchors]==own[:,None,:],axis=2)
        starts=np.array([cache.mapping.get(tuple(c),(0,0))[0] for c in own]);sizes=np.array([cache.mapping.get(tuple(c),(0,0))[1] for c in own])
        b=torch.as_tensor(q,device='cuda');_,lo,_,up=owner_bounds(b,grid,2)
        pm=torch.as_tensor(positive,device='cuda',dtype=torch.float32);sizes=torch.as_tensor(sizes,device='cuda')
        w=torch.cat((pm,(sizes.float()/len(train)).pow(.75)[:,None].expand(-1,135)),1)
        y=torch.cat((torch.ones_like(pm),torch.zeros((1024,135),device='cuda')),1)
        d=torch.nn.Parameter(torch.zeros_like(b));opt=torch.optim.Adam([d],lr=.05)
        return dict(b=b,lo=lo,up=up,anchors=torch.as_tensor(anchors,device='cuda'),starts=torch.as_tensor(starts,device='cuda'),sizes=sizes,
            qid=torch.as_tensor(ids.astype(np.int64)%2147483647,device='cuda')[:,None],w=w,labels=y,mask=pm.any(1).float(),d=d,opt=opt)
    contexts=[context(q,ids,aa),context(q[perm],ids[perm],aa[perm])];first={}
    for step in range(256):
        traces=[]
        for c in contexts:
            opt=c['opt'];opt.zero_grad(set_to_none=True)
            for group in opt.param_groups:group['lr']=.05*.5*(1+np.cos(np.pi*step/256))
            slot=torch.arange(135,device='cuda')[None,:]
            draw=(c['qid']*48271+(step+1)*104729+(slot+1)*13007+3*7919+42)%2147483647
            for _ in range(3):draw=(draw*48271)%2147483647
            neg=cache.order[c['starts'][:,None]+draw%c['sizes'][:,None].clamp_min(1)]
            pos=decode_bounds(c['b'],c['d'],c['lo'],c['up']);pos.retain_grad()
            target=torch.cat((cache.tc[c['anchors']],cache.tc[neg]),1)
            diff=pos[:,None,:]-target;diff.retain_grad();r2=diff.square().sum(-1)
            radial=torch.where(r2==0,torch.zeros_like(r2),r2.clamp_min(torch.finfo(r2.dtype).tiny).pow(.7905))
            prob=(1+1.9328*radial).reciprocal().clamp(1e-7,1-1e-7)
            loss=torch.nn.functional.binary_cross_entropy(prob,c['labels'],reduction='none')
            per=(loss*c['w']).sum(1)/c['w'].sum(1).clamp_min(1)
            (per*c['mask']).sum().backward()
            traces.append({k:v[:5].detach().cpu().numpy().copy() for k,v in dict(position=pos,diff=diff,r2=r2,probability=prob,loss=per,edge_gradient=diff.grad,position_gradient=pos.grad,delta_gradient=c['d'].grad).items()})
            opt.step()
        for name in traces[0]:
            a,b=traces[0][name],traces[1][name][inverse]
            if name not in first and not np.array_equal(a,b):first[name]=dict(step=step,max_abs=float(np.max(np.abs(a-b))))
        if 'position' in first:break
    write(ROOT/'reports/insertion-permutation-diagnosis-v1.json',dict(status='complete',legacy_also_sensitive=legacy_delta>0,
        legacy_max_abs=legacy_delta,first_differences=first,completed_utc=now()))
    print('Permutation diagnosis',legacy_delta,first,flush=True)

if __name__=='__main__':run()
