"""Direct local-coordinate optimization with immutable exported tile owners."""
from .common import *
from .prepare import setup
import numpy as np
import sys
import time


def pair_terms(src,pos,negative,a=1.0,b=.75):
    import torch
    p2=(src-pos).square().sum(-1).clamp_min(1e-8)
    n2=(src[:,None]-negative).square().sum(-1).clamp_min(1e-8)
    attraction=torch.log1p(a*p2.pow(b))
    repulsion=torch.log1p((a*n2.pow(b)).reciprocal())
    return attraction,repulsion,p2,n2


def context(partition):
    data=ROOT/'data/legacy255k';p=read(ROOT/'partitions'/partition/'partition.json')
    owner=np.load(p['owner']['path']);n=len(owner)
    knn=np.load(data/'knn50.i32.npy',mmap_mode='r')[:,:15]
    mask=owner[knn]==owner[:,None];src=np.repeat(np.arange(n),15)[mask.ravel()];dst=knn.ravel()[mask.ravel()]
    counts=np.bincount(owner);order=np.argsort(owner,kind='stable');begin=np.r_[0,np.cumsum(counts)[:-1]]
    y=np.load(read(p['parent']['path'])['coordinates']['path']).astype(np.float64)
    centers=np.array([y[owner==k].mean(axis=0) for k in range(len(counts))])
    scale=np.array([max(float(np.std(y[owner==k],axis=0).max()),1e-4) for k in range(len(counts))])
    initial=((y-centers[owner])/scale[owner,None]*5).astype(np.float32)
    return p,owner,knn,src,dst,counts,order,begin,initial


def pack(local,p,owner):
    """An isotropic per-owner fit into its frozen footprint preserves local ranks."""
    lo=np.load(p['lower']['path']);hi=np.load(p['upper']['path']);world=np.empty_like(local,dtype=np.float64)
    transforms=[]
    centers=np.asarray(p['geometry']['centers']) if p['method']=='kmeans' else None
    for k in range(len(lo)):
        rows=np.flatnonzero(owner==k);z=np.asarray(local[rows],np.float64)
        zmid=(z.min(axis=0)+z.max(axis=0))/2;center=(lo[k]+hi[k])/2
        if centers is None:
            scale=float(np.min(.98*(hi[k]-lo[k])/np.maximum(np.ptp(z,axis=0),1e-8)))
        else:
            center=centers[k];dist=np.linalg.norm(centers-center,axis=1);dist[k]=np.inf
            radius=float(dist.min()/2)*.98
            scale=radius/max(float(np.linalg.norm(z-zmid,axis=1).max()),1e-8)
        world[rows]=center+(z-zmid)*scale
        transforms.append(dict(owner=k,scale=scale,local_center=zmid.tolist(),world_center=center.tolist()))
    assert np.isfinite(world).all()
    if centers is None:
        assert np.all((world>=lo[owner])&(world<hi[owner]))
    else:
        from scipy.spatial import cKDTree
        actual=cKDTree(centers).query(world)[1]
        np.testing.assert_array_equal(actual,owner)
    return world,transforms


def qualify():
    torch=setup()
    # Independent scalar formula and finite-difference gradient on nondegenerate distances.
    z=torch.tensor([[.3,-.7],[1.2,.4],[-.4,.8],[.9,-1.3]],dtype=torch.float64,requires_grad=True,device='cuda')
    def calc(v):
        a,r,_,_=pair_terms(v[:1],v[1:2],v[2:][None]);return a.mean()+30*r.mean()
    loss=calc(z);loss.backward();grad=z.grad.detach().cpu().numpy();x=z.detach().cpu().numpy()
    def oracle(v):
        pd=sum((v[0]-v[1])**2); nd=np.array([sum((v[0]-v[j])**2) for j in [2,3]])
        return np.log1p(pd**.75)+30*np.log1p(1/(nd**.75)).mean()
    assert abs(float(loss)-oracle(x))<1e-10
    fd=np.empty_like(x)
    for i in range(4):
        for j in range(2):
            xp=x.copy();xm=x.copy();xp[i,j]+=1e-5;xm[i,j]-=1e-5
            fd[i,j]=(oracle(xp)-oracle(xm))/2e-5
    np.testing.assert_allclose(grad,fd,rtol=1e-6,atol=1e-7)
    # Packing fixture must preserve every within-owner distance ratio and physical bounds.
    p=read(ROOT/'partitions/oa-2000000-N2-common-v3-kd128/partition.json')
    owner=np.load(p['owner']['path']);rng=np.random.default_rng(42);local=rng.normal(size=(len(owner),2))
    world,transform=pack(local,p,owner)
    for k in range(len(transform)):
        rows=np.flatnonzero(owner==k)[:3];r=transform[k]['scale']
        np.testing.assert_allclose(world[rows[1:]]-world[rows[0]],r*(local[rows[1:]]-local[rows[0]]),rtol=1e-10,atol=1e-12)
    write(ROOT/'reports/local-loss-qualification-v1.json',dict(status='passed',
        scalar_loss_abs_error=abs(float(loss)-oracle(x)),gradient_max_abs=float(np.abs(grad-fd).max()),
        rectangular_packing_isotropic_and_contained=True,source=bind(Path(__file__)),completed_utc=now()))


def run(partition,arm,steps='8192',seed='42'):
    torch=setup();steps=int(steps);seed=int(seed);start=time.monotonic()
    assert read(ROOT/'reports/local-loss-qualification-v1.json')['status']=='passed'
    reg=read(ROOT/'registrations/round1-loss-details-v1.json');assert arm in reg['arms']
    assert steps in reg['steps'] and seed in [42,43]
    p,owner,knn,src,dst,counts,order,begin,initial=context(partition)
    name=f'{partition}-{arm}-s{seed}-u{steps}';out=ROOT/'fits'/name;assert not out.exists();out.mkdir()
    rng=torch.Generator(device='cuda').manual_seed(seed+20261024)
    z=torch.nn.Parameter(torch.from_numpy(initial).cuda()+torch.randn(initial.shape,generator=rng,device='cuda')*1e-4)
    opt=torch.optim.Adam([z],lr=.05)
    def tensor(v):return torch.as_tensor(v,device='cuda',dtype=torch.long)
    tsrc,tdst=tensor(src),tensor(dst);towner=tensor(owner);torder=tensor(order);tbegin=tensor(begin);tcount=tensor(counts);tknn=tensor(np.asarray(knn))
    trace=[];t=time.monotonic();touched=torch.zeros(len(owner),device='cuda',dtype=torch.bool)
    for step in range(steps):
        edge=torch.randint(len(src),(1024,),generator=rng,device='cuda');q=tsrc[edge];positive=tdst[edge];oc=towner[q]
        choices=(torch.rand((1024,64),generator=rng,device='cuda')*tcount[oc,None]).long()
        negative=torder[tbegin[oc,None]+choices]
        valid=(negative!=q[:,None])&~(negative[:,:,None]==tknn[q,None,:]).any(dim=-1)
        opt.zero_grad(set_to_none=True)
        attraction,repulsion,p2,n2=pair_terms(z[q],z[positive],z[negative])
        if arm=='hard_rank':
            candidates=n2.detach().masked_fill(~valid,torch.inf)
            hard=candidates.topk(8,dim=1,largest=False).indices
            hard_valid=valid.gather(1,hard);hard_n=n2.gather(1,hard)
            rank=torch.nn.functional.softplus((torch.log1p(p2)[:,None]-torch.log1p(hard_n))/.3)
            rank=(rank*hard_valid).sum()/hard_valid.sum().clamp_min(1)
            repel=(repulsion*valid).sum()/valid.sum().clamp_min(1)
            loss=attraction.mean()+30*repel+10*rank
        else:
            repel=(repulsion*valid).sum(dim=1)/valid.sum(dim=1).clamp_min(1)
            weight=torch.ones_like(repel)
            if arm=='window_size':weight=(tcount[oc].float()/float(np.median(counts))).sqrt().clamp(.25,4)
            rate=2.5 if arm=='low_repulsion' else 30.
            loss=attraction.mean()+rate*(repel*weight).mean()
        loss.backward();torch.nn.utils.clip_grad_value_([z],4.)
        for group in opt.param_groups:group['lr']=.05*.5*(1+np.cos(np.pi*step/steps))
        opt.step();touched[q]=True;touched[positive]=True
        if step%1024==0:
            assert torch.isfinite(z).all();trace.append([step,float(loss.detach())]);print(name,step,float(loss.detach()),flush=True)
    torch.cuda.synchronize();fit_seconds=time.monotonic()-t
    local=z.detach().cpu().numpy();assert np.isfinite(local).all()
    world,transforms=pack(local,p,owner)
    np.save(out/'local.f32.npy',local);np.save(out/'coordinates.f64.npy',world)
    np.testing.assert_array_equal(np.load(out/'coordinates.f64.npy'),world)
    write(out/'fit.json',dict(status='complete',name=name,partition=bind(ROOT/'partitions'/partition/'partition.json'),
        coordinates=bind(out/'coordinates.f64.npy'),local=bind(out/'local.f32.npy'),
        arm=arm,steps=steps,seed=seed,learning_rate=.05,positive_pairs=steps*1024,negative_candidates=steps*1024*64,
        positive_edges=len(src),positive_rows_touched=int(touched.sum()),parameters=int(np.prod(local.shape)),
        local_coordinates='independent per-owner coordinates; exported through a fixed-owner isotropic footprint fit',
        containment='all exported owners verified; no optimization query coupling beyond explicitly transductive panel',
        transforms=transforms,trace=trace,fit_seconds=fit_seconds,elapsed_seconds=time.monotonic()-start,
        source=bind(Path(__file__)),registration=bind(ROOT/'registrations/round1-loss-details-v1.json'),completed_utc=now()))
    print('FIT COMPLETE',name,fit_seconds,flush=True)


if __name__=='__main__':
    if sys.argv[1]=='qualify':qualify()
    else:run(*sys.argv[1:])
