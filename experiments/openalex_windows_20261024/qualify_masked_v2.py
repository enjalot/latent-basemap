"""Qualify masked query fields, identity exclusion and source-anchor ordering."""
from .common import *
from .scale_fermi import candidates
from .masked_candidates import masked_candidates, centers_for
from .fermi_loss import Occupancy
from .fermi_trust import decode
import numpy as np


def run():
    from .prepare import setup
    torch=setup();rng=np.random.default_rng(29)
    owner=np.repeat(np.arange(2),256);world=rng.uniform(.02,.98,(512,2));world[:,0]+=owner
    positive=np.stack([rng.choice(np.delete(np.arange(512),i),15,False)for i in range(512)])
    positive[0]=np.arange(256,271)
    centers,active=centers_for(owner,positive)
    assert centers[0]==0 and not active[0]
    assert np.all(centers[active]!=np.flatnonzero(active)) and np.all(owner[centers]==owner)
    direct=candidates(world,owner,positive)
    replay=masked_candidates(world,owner,positive,np.arange(512))
    for a,b in zip(direct,replay):np.testing.assert_array_equal(a,b)
    indices,valid,label,radius=masked_candidates(world,owner,positive,centers)
    for i in range(512):
        allowed=np.flatnonzero((owner==owner[i])&(np.arange(512)!=i))
        distance=np.sum((world[allowed]-world[centers[i]])**2,axis=1)
        np.testing.assert_array_equal(indices[i,:64],allowed[np.argsort(distance,kind='stable')[:64]])
        truth={int(j)for j in positive[i]if owner[j]==owner[i]}
        found={int(j)for j,v,l in zip(indices[i],valid[i],label[i])if v and l}
        assert truth==found and i not in indices[i][valid[i]]
        if active[i]:assert centers[i] in found and indices[i,0]==centers[i]
    def tensor(a,dtype=None):return torch.as_tensor(a,dtype=dtype,device='cuda')
    base=tensor(world);lo=tensor(np.c_[owner,np.zeros(512)]);hi=tensor(np.nextafter(np.c_[owner+1,np.ones(512)].astype(np.float32),np.float32(-np.inf)).astype(np.float64))
    scale=tensor(np.full(512,.1));delta=torch.nn.Parameter(torch.zeros((512,2),dtype=torch.float32,device='cuda'))
    ci=tensor(indices,torch.long);cv=tensor(valid).double();cl=tensor(label).double();center=tensor(centers,torch.long)
    optimizer=torch.optim.Adam([delta],lr=.02)
    for _ in range(16):
        optimizer.zero_grad();mapped=decode(base,delta,lo,hi,scale,1)
        q=mapped[center];energy=((q[:,None]-mapped[ci]).square().sum(dim=2)/.01).clamp_min(1e-12).log()
        p=Occupancy.apply(energy,cv,.1,15)
        loss=-(p*cl).sum(dim=1).mean()/15+.01*((q-base[center])/.1).square().mean()
        loss.backward();assert torch.isfinite(delta.grad).all();optimizer.step()
    result=decode(base,delta,lo,hi,scale,1).detach().cpu().numpy()
    assert not np.array_equal(result,world)
    assert np.all((result>=lo.cpu().numpy())&(result<=hi.cpu().numpy()))
    geometric_upper=np.c_[owner+1,np.ones(512)]
    assert np.all(result<geometric_upper) and np.all(result.astype(np.float32)<geometric_upper)
    for extreme in [-100.,100.]:
        edge=decode(base,torch.full_like(delta,extreme),lo,hi,scale,1).detach().cpu().numpy()
        assert np.all((edge>=lo.cpu().numpy())&(edge<geometric_upper))
        assert np.all(edge.astype(np.float32)<geometric_upper)
    assert np.max(np.linalg.norm(result-world,axis=1))<=.1+1e-10
    manifest=read(ROOT/'data/scale2m/manifest.json');binding=manifest['source_graph']['distances']
    assert bind(binding['path'])==binding
    distances=np.load(binding['path'],mmap_mode='r')[:,:15]
    assert np.isfinite(distances).all()
    violations=int(np.count_nonzero(np.diff(distances,axis=1)<0));assert violations==0
    write(ROOT/'reports/round29-masked-qualification-v2.json',dict(status='passed',half_open_boundary_fixture_uses_production_float32_interior=True,original_failure_retained=True,
        original_query_field_replayed_bitwise=True,all_fixture_nearest64_dense_replay=True,
        query_identity_excluded_from_reference_candidates=True,proxy_reference_identity_retained_as_positive=True,
        zero_internal_anchor_fallback_replayed=True,source_label_sets_scalar_replay=True,
        nonidentity_shared_coordinate_optimization=True,all_owner_bounds_and_caps_preserved=True,
        full_training_approximate_anchor_distance_order_violations=violations,source_distances=binding,
        source=bind(Path(__file__)),candidate_core=bind(Path(__file__).with_name('masked_candidates.py')),
        loss_core=bind(Path(__file__).with_name('fermi_loss.py')),registration=bind(ROOT/'registrations/round29-v1.json'),completed_utc=now()))
    print('MASKED QUERY LOSS QUALIFIED',flush=True)


if __name__=='__main__':run()
