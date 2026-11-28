"""Check generalized training sampler and fixed adaptive routing before fits."""
from .common import *
import numpy as np


def run():
    from experiments.tile_zoom_20261022.teacher import setup
    from experiments.tile_zoom_20261022.train import ContextSampler
    from .fit import Sampler
    from .geometry import Geometry,adaptive_tree
    from .tiles import grid_from_training,bounded_residual
    from .insertion import decode_bounds
    from .project import coordinates,parent_path
    torch=setup();ds='openalex-denseon';n=262144
    base=np.asarray(coordinates(read(parent_path(ds,n)),'train_2m'));grid=grid_from_training(base)
    geo=Geometry(grid,3);owners,lo,up=geo.route(base)
    results=[]
    with np.load(ROOT/'data'/ds/str(n)/'fuzzy/fuzzy_edges.npz') as edges:
        for arm,pos,neg in [('tile_only','local','local'),('ghost','global','mixed')]:
            old=ContextSampler(base,grid,edges,arm,42,'cuda');new=Sampler(owners,edges,pos,neg,False,42)
            for _ in range(4):
                a=old.sample(3);b=new.sample()
                for x,y in zip(a,b):assert torch.equal(x,y)
            results.append(dict(arm=arm,four_sample_batches_bitwise_equal=True))
            del old,new
        for pos in ('local','global'):
            for neg in ('local','mixed'):
                sampler=Sampler(owners,edges,pos,neg,True,42)
                src,dst,labels,weights=sampler.sample()
                assert len(src)==16384 and int(labels.sum())==1638
                assert float(weights[:1638].sum())==1638
                assert abs(float(weights[1638:].sum())-14746)<.01
                assert not torch.any(src[1638:]==dst[1638:])
                results.append(dict(positive=pos,negative=neg,normalized_weight_totals=[float(weights[:1638].sum()),float(weights[1638:].sum())]))
                del sampler
    b=torch.from_numpy(np.array(base[:1024],copy=True)).cuda();d=torch.randn_like(b)*4
    a=bounded_residual(b,d,grid,3);other=decode_bounds(b,d,torch.from_numpy(lo[:1024]).cuda(),torch.from_numpy(up[:1024]).cuda())
    assert torch.equal(a,other)
    tree=adaptive_tree(base,grid);adaptive=Geometry(grid,6,tree);owner,low,upper=adaptive.route(base)
    assert tree['occupied_leaves']<=tree['occupied_leaf_budget']
    assert len(np.unique(owner,axis=0))==tree['occupied_leaves']
    rev,_,_=adaptive.route(base[::-1]);np.testing.assert_array_equal(rev[::-1],owner)
    for value in (low,upper,(low.astype(np.float64)+upper).astype(np.float64).__truediv__(2).astype(np.float32)):
        routed,_,_=adaptive.route(value);np.testing.assert_array_equal(routed,owner)
    assert len(owner)==n and np.all((owner[:,0]>=3)&(owner[:,0]<=6))
    write(ROOT/'reports/coordinate-fit-qualification-v1.json',dict(status='passed',results=results,
        uniform_decoder_bitwise_equal=True,adaptive_permutation_and_extreme_bounds_pass=True,
        adaptive_training_leaves=tree['occupied_leaves'],leaf_budget=tree['occupied_leaf_budget'],
        sources={name:bind(Path(__file__).with_name(name+'.py')) for name in ('fit','geometry')},completed_utc=now()))
    print('Coordinate fit qualification passed',flush=True)

if __name__=='__main__':run()
