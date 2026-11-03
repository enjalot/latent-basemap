"""Verify that interaction regions and coordinate ownership stay separate."""
from .common import *
from .nested_fermi import candidates
from .fermi_loss import Occupancy
from .fermi_trust import decode
import numpy as np


def run():
    from .prepare import setup
    torch=setup();rng=np.random.default_rng(28)
    child=np.repeat(np.arange(4),128);ancestor=np.array([0,0,1,1]);parent=ancestor[child]
    lo=np.c_[np.arange(4)*.5,np.zeros(4)];hi=lo+np.array([.5,1.])
    world=lo[child]+rng.uniform(.05,.95,(512,2))*(hi-lo)[child]
    positive=[]
    for i in range(512):
        same=np.flatnonzero((child==child[i])&(np.arange(512)!=i))
        sibling=np.flatnonzero((parent==parent[i])&(child!=child[i]))
        outside=np.flatnonzero(parent!=parent[i])
        positive.append(np.r_[rng.choice(same,7,False),rng.choice(sibling,4,False),rng.choice(outside,4,False)])
    positive=np.array(positive)
    ci,cv,cl,rad=candidates(world,child,positive)
    hi_idx,hv,hl,_=candidates(world,parent,positive)
    assert np.all(cl.sum(axis=1)==7) and np.all(hl.sum(axis=1)==11)
    assert np.all(parent[hi_idx]==parent[:,None])
    for i in range(0,512,17):
        expected={int(j)for j in positive[i]if parent[j]==parent[i]}
        actual={int(j)for j,valid,label in zip(hi_idx[i],hv[i],hl[i])if valid and label}
        assert expected==actual
        allowed=np.flatnonzero((parent==parent[i])&(np.arange(512)!=i))
        distance=np.sum((world[allowed]-world[i])**2,axis=1)
        np.testing.assert_array_equal(hi_idx[i,:64],allowed[np.argsort(distance,kind='stable')[:64]])
    scale=np.array([max(float(np.median(rad[child==c])),1e-6)for c in child])
    def tensor(a,dtype=None):return torch.as_tensor(a,dtype=dtype,device='cuda')
    base,lower,upper=tensor(world),tensor(lo[child]),tensor(np.nextafter(hi[child],-np.inf))
    scales=tensor(scale);delta=torch.nn.Parameter(torch.zeros((512,2),dtype=torch.float32,device='cuda'))
    np.testing.assert_array_equal(decode(base,delta,lower,upper,scales,1).detach().cpu(),world)
    idx=tensor(hi_idx,torch.long);weight=tensor(hv).double();label=tensor(hl).double()
    optimizer=torch.optim.Adam([delta],lr=.02)
    for step in range(32):
        optimizer.zero_grad()
        x=decode(base,delta,lower,upper,scales,1)
        energy=((x[:,None]-x[idx]).square().sum(dim=2)/scales[:,None].square()).clamp_min(1e-12).log()
        occupancy=Occupancy.apply(energy,weight,.1,15)
        loss=-(occupancy*label).sum(dim=1).mean()/15+.01*((x-base)/scales[:,None]).square().mean()
        loss.backward();assert torch.isfinite(delta.grad).all();optimizer.step()
    result=decode(base,delta,lower,upper,scales,1).detach().cpu().numpy()
    assert np.all((result>=lo[child])&(result<hi[child]))
    assert np.linalg.norm(result-world,axis=1).max()>1e-4
    assert np.max(np.linalg.norm(result-world,axis=1)/scale)<=1+1e-10
    assert np.all((result[:,0]>=parent)&(result[:,0]<parent+1))
    write(ROOT/'reports/round28-halo-qualification-v1.json',dict(status='passed',
        interaction_parent_includes_sibling_positives=True,excludes_other_parent_positives=True,
        candidate_nearest64_dense_replay=True,independent_source_label_set_replay=True,
        initial_coordinates_exact=True,nonidentity_optimization=True,all_child_and_parent_bounds_preserved=True,
        child_scale_displacement_cap_preserved=True,source=bind(Path(__file__)),
        candidate_core=bind(Path(__file__).with_name('nested_fermi.py')),loss_core=bind(Path(__file__).with_name('fermi_loss.py')),
        registration=bind(ROOT/'registrations/round28-v1.json'),completed_utc=now()))
    print('HALO OWNERSHIP QUALIFIED',flush=True)


if __name__=='__main__':run()
