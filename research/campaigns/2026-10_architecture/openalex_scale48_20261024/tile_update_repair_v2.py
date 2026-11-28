"""Restricted coordinate corrections with the complete tile as fixed context."""
from .common import *
from .tile_update_fit import episode,save
from scipy.spatial import cKDTree
import numpy as np
import time
import sys


def decoded(torch,base,delta,active,lower,upper,scale):
    from experiments.openalex_windows_20261024.fermi_trust import decode
    changed=decode(base[active],delta,lower[active],upper[active],scale[active],1.)
    return base.index_copy(0,active,changed)


def objective(torch,base,delta,active,lower,upper,scale,positive,anchor):
    from experiments.openalex_windows_20261024.fermi_loss import Occupancy
    world=decoded(torch,base,delta,active,lower,upper,scale);query=world[anchor]
    energy=(((query[:,None]-world[None]).square().sum(dim=2))/scale[anchor,None].square()).clamp_min(1e-12).log()
    weight=torch.ones_like(energy);weight[torch.arange(len(anchor),device=base.device),anchor]=0
    label=torch.zeros_like(energy);label.scatter_(1,positive[anchor],1.)
    occupancy=Occupancy.apply(energy,weight,.1,15)
    retrieval=-(occupancy*label).sum(dim=1).mean()/15
    movement=((world[active]-base[active])/scale[active,None]).square().mean()
    return retrieval+.01*movement,occupancy,weight


def qualify():
    import torch
    torch.set_num_threads(1);rng=np.random.default_rng(731);n=48
    base=torch.tensor(rng.normal(size=(n,2))*.1,dtype=torch.float64);active=torch.arange(0,12)
    lower=-torch.ones_like(base);upper=torch.ones_like(base);scale=torch.full((n,),.3,dtype=torch.float64)
    positive=torch.tensor(np.array([[(i+j)%n for j in range(1,16)] for i in range(n)]));anchor=torch.tensor([0,15,30])
    delta=torch.tensor(rng.normal(size=(len(active),2))*.01,dtype=torch.float64,requires_grad=True)
    loss,occupancy,weight=objective(torch,base,delta,active,lower,upper,scale,positive,anchor);loss.backward();gradient=delta.grad.numpy()
    finite=np.empty_like(gradient)
    for row in range(len(active)):
        for col in range(2):
            plus=delta.detach().clone();minus=delta.detach().clone();plus[row,col]+=1e-5;minus[row,col]-=1e-5
            a=objective(torch,base,plus,active,lower,upper,scale,positive,anchor)[0]
            b=objective(torch,base,minus,active,lower,upper,scale,positive,anchor)[0];finite[row,col]=float(a-b)/2e-5
    np.testing.assert_allclose(gradient,finite,rtol=2e-5,atol=2e-7)
    zero=decoded(torch,base,torch.zeros_like(delta),active,lower,upper,scale);np.testing.assert_array_equal(zero,base)
    moved=decoded(torch,base,delta.detach(),active,lower,upper,scale);np.testing.assert_array_equal(moved[12:],base[12:])
    np.testing.assert_allclose((occupancy*weight).sum(dim=1).detach(),15,rtol=0,atol=1e-8)
    assert not occupancy[torch.arange(len(anchor)),anchor].any()
    write(ROOT/'reports/tile-update-repair-qualification-v2.json',dict(status='passed',gradient_max_abs_error=float(abs(gradient-finite).max()),
        fixed_context_bitwise_unchanged=True,zero_displacement_bitwise=True,cardinality15=True,self_excluded=True,
        source=bind(Path(__file__)),occupancy=bind(REPO/'experiments/openalex_windows_20261024/fermi_loss.py'),
        trust=bind(REPO/'experiments/openalex_windows_20261024/fermi_trust.py'),completed_utc=now()))


def run():
    from experiments.openalex_windows_20261024.prepare import setup
    torch=setup();qpath=ROOT/'reports/tile-update-repair-qualification-v2.json';q=read(qpath)
    assert q['status']=='passed' and q['source']==bind(Path(__file__))
    for k in ['occupancy','trust']:assert bind(q[k]['path'])==q[k]
    registration=ROOT/'registrations/round05-tile-updates-v1.json';reg=read(registration);records=[]
    for b in read(ROOT/'data/tile-updates/complete.json')['episodes']:
        start=time.monotonic();assert bind(b['path'])==b
        p,r,a=episode(b['path'],{'initial','neighbors','lower','upper','active'})
        base=torch.as_tensor(a['initial'],dtype=torch.float64,device='cuda');n=len(base)
        lower=torch.as_tensor(np.broadcast_to(a['lower'],(n,2)).copy(),device='cuda')
        upper=torch.as_tensor(np.broadcast_to(np.nextafter(a['upper'],a['lower']),(n,2)).copy(),device='cuda')
        radii=cKDTree(a['initial']).query(a['initial'],k=16,workers=2)[0][:,15]
        median=max(float(np.median(radii)),1e-6);radii=np.maximum(np.clip(radii,.25*median,4*median),1e-6)
        scale=torch.as_tensor(radii,device='cuda');active=torch.as_tensor(a['active'],dtype=torch.long,device='cuda')
        positive=torch.as_tensor(a['neighbors'],dtype=torch.long,device='cuda')
        delta=torch.nn.Parameter(torch.zeros((len(active),2),dtype=torch.float32,device='cuda'))
        optimizer=torch.optim.Adam([delta],lr=.0025,betas=(.9,.999),eps=1e-8)
        random=torch.Generator(device='cuda').manual_seed(reg['seed']+r['cell']);trace=[];t=time.monotonic()
        for step in range(512):
            anchor=torch.randint(n,(64,),generator=random,device='cuda');optimizer.zero_grad(set_to_none=True)
            loss,occ,weight=objective(torch,base,delta,active,lower,upper,scale,positive,anchor)
            loss.backward();torch.nn.utils.clip_grad_value_([delta],4.)
            optimizer.param_groups[0]['lr']=.0025*.5*(1+np.cos(np.pi*step/512));optimizer.step()
            if step%128==0:
                error=float(abs((occ*weight).sum(dim=1)-15).max());assert error<1e-8
                trace.append(dict(step=step,loss=float(loss.detach()),cardinality_error=error))
        torch.cuda.synchronize();fit_seconds=time.monotonic()-t
        result=decoded(torch,base,delta,active,lower,upper,scale).detach().cpu().numpy()
        fixed=np.ones(n,bool);fixed[a['active']]=False;np.testing.assert_array_equal(result[fixed],a['initial'][fixed])
        assert (np.linalg.norm(result-a['initial'],axis=1)/radii<=1+1e-9).all()
        timing=dict(optimization_and_packing_seconds=fit_seconds,load_and_compute_seconds=time.monotonic()-start)
        save(p,'restricted512',result,timing,dict(active_count=len(active),fixed_context_count=int(fixed.sum()),
            fixed_context_bitwise_unchanged=True,steps=512,batch=64,anchor_passes=512*64/n,full_tile_candidate_population=True,
            trace=trace,qualification=bind(qpath),repair_source=bind(Path(__file__)),registration=bind(registration)))
        records.append(dict(cell=r['cell'],**timing));print('RESTRICTED TILE REPAIR',r['cell'],len(active),n,fit_seconds,flush=True)
    write(ROOT/'reports/tile-update-restricted-fits-v1.json',dict(status='complete',records=records,source=bind(Path(__file__)),completed_utc=now()))


if __name__=='__main__':{'qualify':qualify,'run':run}[sys.argv[1]]()
