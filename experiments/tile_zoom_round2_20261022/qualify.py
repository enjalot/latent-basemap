"""Numerical equivalence and fixed-row insertion independence before new scores."""
from .common import *
import numpy as np
import time


def run():
    from experiments.tile_zoom_20261022.teacher import setup,insert
    from .insertion import CachedInsertion, fixed_sum, independent_difference
    from .project import coordinates,parent_path
    from .sources import Source
    from .tiles import grid_from_training,numpy_owner
    torch=setup();results=[];start=time.monotonic()
    gradient_checks=[]
    for d in (2,3):
        a=torch.randn((7,d),device='cuda',dtype=torch.float64,requires_grad=True)
        b=torch.randn((7,150,d),device='cuda',dtype=torch.float64)
        w=torch.rand((7,150),device='cuda',dtype=torch.float64)
        ordinary=((a[:,None,:]-b).square().sum(-1)*w).sum(1)/w.sum(1)
        g0=torch.autograd.grad(ordinary.sum(),a)[0]
        diff=independent_difference(a,b);r=diff[:,:,0].square()
        for axis in range(1,d):r=r+diff[:,:,axis].square()
        corrected=fixed_sum(r*w)/fixed_sum(w)
        g1=torch.autograd.grad(corrected.sum(),a)[0]
        torch.testing.assert_close(corrected,ordinary,atol=1e-12,rtol=1e-12)
        torch.testing.assert_close(g1,g0,atol=1e-12,rtol=1e-12)
        gradient_checks.append(dict(dimension=d,objective_and_gradient_fp64_close=True))
    for ds in ('openalex-denseon','monet-dino-pca768'):
        source=Source(ds);parent=read(parent_path(ds,262144))
        base=np.asarray(coordinates(parent,'train_2m'));q=np.asarray(coordinates(parent,'dev_queries'))
        ids=source.arrays('dev_queries')[1];grid=grid_from_training(base)
        anchor=read(OLDROOT/'teacher-neighbors262'/ds/'complete.json')['roles']['dev_queries']['neighbors']
        assert bind(anchor['path'])==anchor;anchors=np.load(anchor['path'])
        for arm in ('tile_only','ghost'):
            f=read(OLDROOT/'fits'/f'{ds}-262144-N2-teacher_{arm}-s42/fit_receipt.json')
            for z in (2,3):
                tc=coordinates(f,'train_2m',z);cache=CachedInsertion(base,tc,grid,z,arm)
                ix=np.array([0,17,1023,2048,4095]);before=time.monotonic()
                old,detail=insert(q[ix],ids[ix],anchors[ix],base,tc,grid,z,arm)
                new,actual=cache.insert(q[ix],ids[ix],anchors[ix])
                legacy_delta=float(np.max(np.abs(old-new)));assert np.isfinite(new).all()
                perm=np.array([4,2,0,3,1]);permuted,_=cache.insert(q[ix[perm]],ids[ix[perm]],anchors[ix[perm]])
                np.testing.assert_array_equal(permuted,new[perm])
                for j in (0,2,4):
                    single,_=cache.insert(q[ix[j:j+1]],ids[ix[j:j+1]],anchors[ix[j:j+1]])
                    np.testing.assert_array_equal(single,new[j:j+1])
                for steps in ((0,16,64) if arm=='tile_only' else (16,64)):
                    v,_=cache.insert(q[ix],ids[ix],anchors[ix],steps)
                    np.testing.assert_array_equal(numpy_owner(v,grid,z),numpy_owner(q[ix],grid,z))
                results.append(dict(dataset=ds,arm=arm,level=z,steps=256,
                    legacy_max_abs_coordinate_change=legacy_delta,legacy_bitwise_equal=bool(np.array_equal(old,new)),
                    permutation_and_three_single_requests_bitwise=True,seconds=time.monotonic()-before))
                print('Qualified',ds,arm,z,legacy_delta,flush=True)
        source.close()
    write(ROOT/'reports/cached-insertion-qualification-v1.json',dict(status='passed',results=results,gradient_checks=gradient_checks,amendment=bind(ROOT/'registrations/insertion-numerical-amendment-v1.json'),
        original_source=bind(REPO/'experiments/tile_zoom_20261022/teacher.py'),
        cached_source=bind(Path(__file__).with_name('insertion.py')),elapsed_seconds=time.monotonic()-start,completed_utc=now()))
    print('Cached insertion qualification passed',len(results),flush=True)

if __name__=='__main__':run()
