"""Window-normalized partition functions and smooth local average precision."""
from .common import *
from .prepare import setup
import numpy as np
import sys
import time


def prepare():
    start=time.monotonic();reg=read(ROOT/'registrations/round3-v1.json');parent=reg['parent_name']
    fp=ROOT/'fits'/parent/'fit.json';fit=read(fp);p=read(fit['partition']['path'])
    owner=np.load(p['owner']['path']);local=np.load(fit['local']['path']);knn=np.asarray(np.load(ROOT/'data/legacy255k/knn50.i32.npy',mmap_mode='r')[:,:15])
    mask=owner[knn]==owner[:,None];counts=np.bincount(owner);order=np.argsort(owner,kind='stable')
    begins=np.r_[0,np.cumsum(counts)[:-1]];position=np.empty(len(owner),np.int64);position[order]=np.arange(len(owner))
    initial=np.empty_like(local);hard=np.empty((len(owner),64),np.int32);scales=[]
    from scipy.spatial import cKDTree
    for cell in range(len(counts)):
        rows=np.flatnonzero(owner==cell);assert len(rows)>=80
        distances=np.linalg.norm(local[rows,None,:]-local[knn[rows]],axis=2)
        scale=max(float(np.median(distances[mask[rows]])),1e-4);center=local[rows].mean(axis=0,dtype=np.float64)
        initial[rows]=((local[rows]-center)/scale).astype(np.float32);scales.append(scale)
        tree=cKDTree(local[rows])
        for first in range(0,len(rows),4096):
            selected=rows[first:first+4096];near=rows[tree.query(local[selected],k=80,workers=4)[1]]
            valid=(near!=selected[:,None])&~(near[:,:,None]==knn[selected,None,:]).any(axis=2)
            pick=np.argsort(~valid,axis=1,kind='stable')[:,:64]
            chosen=np.take_along_axis(near,pick,axis=1)
            assert np.take_along_axis(valid,pick,axis=1).all()
            hard[selected]=chosen
    out=ROOT/'data/window-objective';out.mkdir()
    arrays=dict(initial=initial,owner=owner,positive=knn,positive_mask=mask,hard=hard,counts=counts,order=order,begins=begins,position=position)
    for key,value in arrays.items():np.save(out/f'{key}.npy',value)
    write(out/'complete.json',dict(status='complete',parent=bind(fp),partition=fit['partition'],
        arrays={key:bind(out/f'{key}.npy') for key in arrays},source15_same_owner_fraction=float(mask.mean()),
        rows_without_positive=int((~mask.any(axis=1)).sum()),hard_negative_count=64,
        negative_proposal='64 nearest parent-map nonself non-source15 rows per owner; proposal frozen, uniform remainder remains sampled',
        per_owner_source_edge_distance_median=scales,elapsed_seconds=time.monotonic()-start,source=bind(Path(__file__)),completed_utc=now()))
    print('window objective proposals ready',time.monotonic()-start,flush=True)


def loss_terms(q,p,h,f,pm,fm,other_count,counts,kind):
    import torch
    pd=(q[:,None]-p).square().sum(-1).clamp_min(1e-8)
    hd=(q[:,None]-h).square().sum(-1).clamp_min(1e-8)
    fd=(q[:,None]-f).square().sum(-1).clamp_min(1e-8)
    positive_count=pm.sum(dim=1).clamp_min(1)
    if kind.startswith('window_nce'):
        lp=-torch.log1p(pd);qh=(1+hd).reciprocal();qf=(1+fd).reciprocal()
        if kind=='window_nce_uniform':normalizer=(counts-1)*qf.mean(dim=1)
        else:
            normalizer=(lp.exp()*pm).sum(dim=1)+qh.sum(dim=1)+(qf*fm).sum(dim=1)/fm.sum(dim=1).clamp_min(1)*other_count
        per=-(lp*pm).sum(dim=1)/positive_count+normalizer.clamp_min(1e-12).log()
        return (per*(pm.sum(dim=1)/15)).mean()
    assert kind=='window_smooth_ap'
    tau=.2;lp=pd.log();lh=hd.log();lf=fd.log();k=pm.shape[1]
    pair=torch.sigmoid((lp[:,:,None]-lp[:,None,:])/tau)
    pairmask=pm[:,:,None]*pm[:,None,:]*(1-torch.eye(k,device=q.device,dtype=q.dtype)[None])
    numerator=1+(pair*pairmask).sum(dim=2)
    hard_count=torch.sigmoid((lp[:,:,None]-lh[:,None,:])/tau).sum(dim=2)
    far_count=(torch.sigmoid((lp[:,:,None]-lf[:,None,:])/tau)*fm[:,None,:]).sum(dim=2)/fm.sum(dim=1).clamp_min(1)[:,None]*other_count[:,None]
    ap=numerator/(numerator+hard_count+far_count)
    return -(ap*pm).sum(dim=1).mean()/15


def qualify():
    torch=setup();rng=np.random.default_rng(19)
    points=rng.normal(size=(13,2));v=torch.tensor(points,device='cuda',dtype=torch.float64,requires_grad=True)
    pm=torch.ones((1,3),device='cuda',dtype=torch.float64);fm=torch.ones((1,5),device='cuda',dtype=torch.float64)
    other=torch.tensor([5.],device='cuda',dtype=torch.float64);counts=torch.tensor([13.],device='cuda',dtype=torch.float64)
    witnesses=[]
    def oracle(x,kind):
        pd=np.sum((x[0]-x[1:4])**2,axis=1);hd=np.sum((x[0]-x[4:8])**2,axis=1);fd=np.sum((x[0]-x[8:13])**2,axis=1)
        if kind=='window_nce_nearfield':return (-np.log(1/(1+pd)).mean()+np.log(np.sum(1/(1+np.r_[pd,hd,fd]))))*(3/15)
        lp=np.log(pd);ln=np.log(np.r_[hd,fd]);sig=lambda x:1/(1+np.exp(-x))
        rank_pos=1+(sig((lp[:,None]-lp[None,:])/.2)*(1-np.eye(3))).sum(axis=1)
        rank_neg=sig((lp[:,None]-ln[None,:])/.2).sum(axis=1)
        return -np.sum(rank_pos/(rank_pos+rank_neg))/15
    for kind in ['window_nce_nearfield','window_smooth_ap']:
        v.grad=None;loss=loss_terms(v[:1],v[1:4][None],v[4:8][None],v[8:13][None],pm,fm,other,counts,kind);loss.backward()
        expected=oracle(points,kind);assert abs(float(loss.detach())-expected)<1e-12
        fdgrad=np.empty_like(points)
        for i in range(13):
            for j in range(2):
                a=points.copy();b=points.copy();a[i,j]+=1e-5;b[i,j]-=1e-5
                fdgrad[i,j]=(oracle(a,kind)-oracle(b,kind))/2e-5
        error=float(np.max(abs(fdgrad-v.grad.cpu().numpy())));assert error<1e-7
        witnesses.append(dict(kind=kind,scalar_loss_error=abs(float(loss.detach())-expected),gradient_max_abs_error=error))
    write(ROOT/'reports/window-objective-qualification-v1.json',dict(status='passed',witnesses=witnesses,
        enumerated_far_remainder_matches_full_window_partition=True,source=bind(Path(__file__)),completed_utc=now()))


def repack():
    context=read(ROOT/'data/window-objective/complete.json');fit=read(context['parent']['path']);p=read(context['partition']['path'])
    initial=np.load(context['arrays']['initial']['path']);owner=np.load(context['arrays']['owner']['path'])
    from .train import pack
    world,transforms=pack(initial,p,owner);old=np.load(fit['coordinates']['path'])
    name=fit['name']+'-window_repacked';out=ROOT/'fits'/name;out.mkdir()
    np.save(out/'coordinates.f64.npy',world)
    write(out/'fit.json',dict(status='complete',name=name,parent=context['parent'],partition=context['partition'],
        coordinates=bind(out/'coordinates.f64.npy'),engine='initial_repack',transforms=transforms,
        maximum_coordinate_change=float(abs(world-old).max()),optimization_steps=0,
        purpose='Measure finite-precision effect of per-owner unit normalization and repacking before objective continuation.',
        source=bind(Path(__file__)),completed_utc=now()))


def run(kind,steps='8192',seed='42'):
    torch=setup();start=time.monotonic();steps=int(steps);seed=int(seed)
    regp=ROOT/'registrations/round3-v1.json';reg=read(regp);assert kind in reg['objectives'] and steps in reg['continuation_steps']
    assert read(ROOT/'reports/window-objective-qualification-v1.json')['status']=='passed'
    context=read(ROOT/'data/window-objective/complete.json');fit=read(context['parent']['path']);p=read(context['partition']['path'])
    a={key:np.load(rec['path']) for key,rec in context['arrays'].items()}
    tensors={key:torch.as_tensor(value,device='cuda',dtype=torch.float32 if key in ('initial','positive_mask') else torch.long) for key,value in a.items()}
    z=torch.nn.Parameter(tensors['initial'].clone());opt=torch.optim.Adam([z],lr=.01)
    rng=torch.Generator(device='cuda').manual_seed(seed+31024);trace=[];n=len(z);t=time.monotonic()
    for step in range(steps):
        anchor=torch.randint(n,(512,),device='cuda',generator=rng);owner=tensors['owner'][anchor]
        pos=tensors['positive'][anchor];pm=tensors['positive_mask'][anchor];hard=tensors['hard'][anchor]
        count=tensors['counts'][owner];begin=tensors['begins'][owner];own=tensors['position'][anchor]-begin
        draws=(torch.rand((512,128),generator=rng,device='cuda')*(count[:,None]-1)).long()
        draws+=draws>=own[:,None];far=tensors['order'][begin[:,None]+draws]
        fm=~(far[:,:,None]==hard[:,None,:]).any(dim=2)&~(far[:,:,None]==pos[:,None,:]).any(dim=2)
        other=count-1-pm.sum(dim=1)-64
        assert torch.all((fm.sum(dim=1)>0)|(other==0))
        opt.zero_grad(set_to_none=True)
        loss=loss_terms(z[anchor],z[pos],z[hard],z[far],pm,fm.float(),other.float(),count.float(),kind)
        loss=loss+1e-4*(z[anchor]-tensors['initial'][anchor]).square().mean()
        loss.backward();torch.nn.utils.clip_grad_value_([z],4.)
        for group in opt.param_groups:group['lr']=.01*.5*(1+np.cos(np.pi*step/steps))
        opt.step()
        if step%1024==0:
            assert torch.isfinite(z).all();trace.append([step,float(loss.detach())]);print(kind,step,float(loss.detach()),flush=True)
    torch.cuda.synchronize();fit_seconds=time.monotonic()-t;local=z.detach().cpu().numpy()
    from .train import pack
    world,transforms=pack(local,p,a['owner']);name=reg['parent_name']+f'-{kind}-u{steps}-s{seed}'
    out=ROOT/'fits'/name;out.mkdir();np.save(out/'local.f32.npy',local);np.save(out/'coordinates.f64.npy',world)
    write(out/'fit.json',dict(status='complete',name=name,parent=context['parent'],partition=context['partition'],
        coordinates=bind(out/'coordinates.f64.npy'),local=bind(out/'local.f32.npy'),engine=kind,steps=steps,seed=seed,
        candidate_context=bind(ROOT/'data/window-objective/complete.json'),transforms=transforms,trace=trace,
        loss='source15 same-owner positives with unchanged global15 weighting; uniform or stratified window partition function, or smoothed AP',
        estimator='Far partition sum is sampled; finite-sample log/ratio gradients can be biased. No unbiased-gradient claim.',
        optimizer='Adam lr.01 cosine; gradient value clip4; initial-coordinate regularizer1e-4',
        containment='immutable original owner bounds verified after isotropic packing',fit_seconds=fit_seconds,
        elapsed_seconds=time.monotonic()-start,source=bind(Path(__file__)),registration=bind(regp),completed_utc=now()))
    print('WINDOW OBJECTIVE COMPLETE',name,fit_seconds,flush=True)


if __name__=='__main__':
    if sys.argv[1]=='prepare':prepare()
    elif sys.argv[1]=='qualify':qualify()
    elif sys.argv[1]=='repack':repack()
    else:run(*sys.argv[1:])
