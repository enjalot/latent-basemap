"""Temporary extra dimensions with a fixed return to the original 2D window objective."""
from .common import *
from .prepare import setup
from .window_objective import loss_terms
import numpy as np
import sys
import time


def amplitude(progress):
    if progress<=.25:return 1.
    if progress>=.75:return 0.
    return float(np.cos(np.pi*(progress-.25)))


def qualify():
    torch=setup();rng=np.random.default_rng(24);points=rng.normal(size=(13,6));alpha=.4
    scale=np.array([1.,1.,alpha,alpha,alpha,alpha]);v=torch.tensor(points,device='cuda',dtype=torch.float64,requires_grad=True)
    pm=torch.ones((1,3),device='cuda',dtype=torch.float64);fm=torch.ones((1,5),device='cuda',dtype=torch.float64)
    other=torch.tensor([5.],device='cuda',dtype=torch.float64);counts=torch.tensor([13.],device='cuda',dtype=torch.float64)
    def compute(v,kind):return loss_terms(v[:1],v[1:4][None],v[4:8][None],v[8:13][None],pm,fm,other,counts,kind)
    def oracle(x,kind):
        x=x*scale;pd=np.sum((x[0]-x[1:4])**2,axis=1);hd=np.sum((x[0]-x[4:8])**2,axis=1);fd=np.sum((x[0]-x[8:13])**2,axis=1)
        if kind=='window_nce_nearfield':return (np.log1p(pd).mean()+np.log(np.sum(1/(1+np.r_[pd,hd,fd]))))*(3/15)
        lp=np.log(pd);ln=np.log(np.r_[hd,fd]);sig=lambda x:1/(1+np.exp(-x))
        rank_pos=1+(sig((lp[:,None]-lp[None,:])/.2)*(1-np.eye(3))).sum(axis=1)
        rank_neg=sig((lp[:,None]-ln[None,:])/.2).sum(axis=1)
        return -np.sum(rank_pos/(rank_pos+rank_neg))/15
    witnesses=[]
    for kind in ['window_nce_nearfield','window_smooth_ap']:
        v.grad=None;loss=compute(v*torch.tensor(scale,device='cuda'),kind);loss.backward()
        fdgrad=np.empty_like(points)
        for i in range(13):
            for j in range(6):
                a=points.copy();b=points.copy();a[i,j]+=1e-5;b[i,j]-=1e-5
                fdgrad[i,j]=(oracle(a,kind)-oracle(b,kind))/2e-5
        error=float(np.max(abs(v.grad.cpu().numpy()-fdgrad)));assert error<1e-7
        flat=v*torch.tensor([1.,1.,0.,0.,0.,0.],device='cuda',dtype=torch.float64)
        difference=abs(float((compute(flat,kind)-compute(v[:,:2],kind)).detach()));assert difference<1e-12
        witnesses.append(dict(kind=kind,gradient_max_abs_error=error,pure_2d_endpoint_loss_difference=difference))
    assert amplitude(0)==amplitude(.25)==1 and amplitude(.75)==amplitude(1)==0
    write(ROOT/'reports/lift-objective-qualification-v1.json',dict(status='passed',witnesses=witnesses,
        final_quarter_exactly_2d=True,source=bind(Path(__file__)),loss_source=bind(Path(__file__).with_name('window_objective.py')),completed_utc=now()))
    print('LIFT QUALIFIED',flush=True)


def run(kind,extra='1',steps='8192',seed='42'):
    torch=setup();start=time.monotonic();extra=int(extra);steps=int(steps);seed=int(seed)
    regp=ROOT/'registrations/round6-v1.json';reg=read(regp)
    assert kind in reg['objectives'] and extra in reg['extra_dimensions'] and steps in reg['steps']
    assert read(ROOT/'reports/lift-objective-qualification-v1.json')['status']=='passed'
    context=read(ROOT/'data/lift-objective/complete.json');fit=read(context['parent']['path']);p=read(context['partition']['path'])
    a={key:np.load(rec['path']) for key,rec in context['arrays'].items()}
    tensors={key:torch.as_tensor(value,device='cuda',dtype=torch.float32 if key in ('initial','positive_mask') else torch.long) for key,value in a.items()}
    initial=tensors['initial'];initrng=torch.Generator(device='cuda').manual_seed(seed+62026)
    aux=torch.randn((len(initial),extra),generator=initrng,device='cuda')*(.5/np.sqrt(max(extra,1)))
    z=torch.nn.Parameter(torch.cat((initial,aux),dim=1));opt=torch.optim.Adam([z],lr=.01)
    rng=torch.Generator(device='cuda').manual_seed(seed+31024);trace=[];n=len(z);t=time.monotonic()
    for step in range(steps):
        progress=step/max(steps-1,1);alpha=amplitude(progress)
        anchor=torch.randint(n,(512,),device='cuda',generator=rng);owner=tensors['owner'][anchor]
        pos=tensors['positive'][anchor];pm=tensors['positive_mask'][anchor];hard=tensors['hard'][anchor]
        count=tensors['counts'][owner];begin=tensors['begins'][owner];own=tensors['position'][anchor]-begin
        draws=(torch.rand((512,128),generator=rng,device='cuda')*(count[:,None]-1)).long();draws+=draws>=own[:,None]
        far=tensors['order'][begin[:,None]+draws]
        fm=~(far[:,:,None]==hard[:,None,:]).any(dim=2)&~(far[:,:,None]==pos[:,None,:]).any(dim=2)
        other=count-1-pm.sum(dim=1)-64;assert torch.all((fm.sum(dim=1)>0)|(other==0))
        scaling=z.new_tensor([1.,1.]+[alpha]*extra)
        opt.zero_grad(set_to_none=True)
        loss=loss_terms(z[anchor]*scaling,z[pos]*scaling,z[hard]*scaling,z[far]*scaling,pm,fm.float(),other.float(),count.float(),kind)
        loss=loss+1e-4*(z[anchor,:2]-initial[anchor]).square().mean()
        if extra:loss=loss+1e-3*(1-alpha)*z[anchor,2:].square().mean()
        loss.backward();torch.nn.utils.clip_grad_value_([z],4.)
        for group in opt.param_groups:group['lr']=.01*.5*(1+np.cos(np.pi*step/steps))
        opt.step()
        if step%1024==0:
            assert torch.isfinite(z).all();trace.append([step,float(loss.detach()),alpha]);print('lift',kind,extra,step,float(loss.detach()),alpha,flush=True)
    torch.cuda.synchronize();fit_seconds=time.monotonic()-t;local=z.detach().cpu().numpy()[:,:2].copy()
    from .train import pack
    world,transforms=pack(local,p,a['owner']);name=reg['parent_name']+f'-lift{extra}_{kind}-u{steps}-s{seed}'
    out=ROOT/'fits'/name;out.mkdir();np.save(out/'local.f32.npy',local);np.save(out/'coordinates.f64.npy',world)
    write(out/'fit.json',dict(status='complete',name=name,parent=context['parent'],partition=context['partition'],
        coordinates=bind(out/'coordinates.f64.npy'),local=bind(out/'local.f32.npy'),engine=f'lift{extra}_{kind}',
        exported_dimensions=2,temporary_extra_dimensions=extra,steps=steps,seed=seed,transforms=transforms,
        context=bind(ROOT/'data/lift-objective/complete.json'),trace=trace,
        schedule='Auxiliary dimensions full scale forfirst25%;cosine fade tozero by75%;final25%exactly2D. Auxiliary L2penalty1e-3*(1-amplitude).',
        matched_controls='extra0 uses identical query and negative draws, steps, optimizer and original2D initialization',
        fit_seconds=fit_seconds,elapsed_seconds=time.monotonic()-start,source=bind(Path(__file__)),
        loss_source=bind(Path(__file__).with_name('window_objective.py')),registration=bind(regp),completed_utc=now()))
    print('LIFT COMPLETE',name,fit_seconds,flush=True)


if __name__=='__main__':
    if sys.argv[1]=='qualify':qualify()
    else:run(*sys.argv[1:])
