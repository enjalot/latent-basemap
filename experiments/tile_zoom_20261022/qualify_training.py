"""Independent loss and ownership/sampler witnesses; no candidate quality."""
import sys
import numpy as np
from .common import *

def main():
    import torch
    from .train import ContextSampler,kernel_loss
    from .tiles import grid_from_training,numpy_owner,TileResidual
    sys.path.insert(0,'/data/latent-basemap/parametric-umap06-site')
    from basemap.pumap.parametric_umap.core import ParametricUMAP
    rng=np.random.default_rng(20261022)
    src=torch.tensor(rng.normal(size=(100,2)),dtype=torch.float32,requires_grad=True)
    dst=torch.tensor(rng.normal(size=(100,2)),dtype=torch.float32,requires_grad=True)
    target=torch.tensor(rng.integers(0,2,size=100),dtype=torch.float32);weight=torch.tensor(rng.uniform(.01,1,size=100),dtype=torch.float32)
    shell=object.__new__(ParametricUMAP)
    shell.a=1.9328;shell.b=.7905;shell._kernel_exp=1.;shell.low_dim_kernel='umap';shell.kernel_alpha=1.
    q,_=shell._low_dim_qs(src,dst)
    expected=(torch.nn.functional.binary_cross_entropy(q.clamp(1e-7,1-1e-7),target,reduction='none')*weight).sum()/weight.sum()
    actual=kernel_loss(src,dst,target,weight)
    torch.testing.assert_close(actual,expected,rtol=1e-6,atol=1e-7)
    egrad=torch.autograd.grad(expected,(src,dst),retain_graph=True)
    agrad=torch.autograd.grad(actual,(src,dst))
    for a,b in zip(agrad,egrad):torch.testing.assert_close(a,b,rtol=2e-6,atol=1e-7)
    base=rng.uniform(-4,4,size=(256,2)).astype(np.float32);grid=grid_from_training(base)
    a=np.repeat(np.arange(len(base)),len(base)-1);b=np.concatenate([np.delete(np.arange(len(base)),i) for i in range(len(base))])
    edges=dict(sources=a,targets=b,weights=np.ones(len(a),np.float32))
    reports=[]
    for arm in ('tile_only','ghost'):
        sampler=ContextSampler(base,grid,edges,arm,42,'cpu')
        for level in (2,3):
            a,b,target,weights=sampler.sample(level)
            assert len(a)==16384 and (a!=b).all() and torch.isfinite(weights).all()
            owner=numpy_owner(base,grid,level)
            same=np.all(owner[a.numpy()]==owner[b.numpy()],axis=1)
            local_n=14746-(0 if arm=='tile_only' else round(14746*.25))
            assert same[1638:1638+local_n].all()
            if arm=='tile_only':assert same.all()
            else:assert (~same[:1638]).any() and (~same[1638+local_n:]).any()
            reports.append(dict(arm=arm,level=level,all_pairs_distinct=True,local_owner_unchanged=True,
                cross_owner_positive_fraction=float((~same[:1638]).mean()),pair_count=len(a)))
    # A shared network gives the same record its owner-coordinate regardless
    # of whether it occurs as an owned endpoint or a ghost in another pair.
    model=TileResidual(8);torch.manual_seed(4)
    torch.nn.init.normal_(model.net[-1].weight,std=.01)
    x=torch.randn(256,8);base_t=torch.from_numpy(base)
    ids=torch.tensor([8,4,8,100,4])
    out=model(x[ids],base_t[ids],grid,3)
    assert torch.equal(out[0],out[2]) and torch.equal(out[1],out[4])
    write(ROOT/'reports/training-qualification-v1.json',dict(status='passed',
        common_kernel_loss_and_gradients_replayed=True,owner_ghost_output_identical=True,
        sampler_witnesses=reports,training_source=bind(Path(__file__).with_name('train.py')),
        decoder_source=bind(Path(__file__).with_name('tiles.py')),completed_utc=now()))
    print('training loss and sampler qualification passed')

if __name__=='__main__':main()
