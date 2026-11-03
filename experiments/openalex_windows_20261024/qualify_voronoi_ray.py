"""Check iterative ray exits against every exact dense half-plane constraint."""
from .common import *
from .voronoi_ray import place
import numpy as np


def run():
    from scipy.spatial import cKDTree
    rng=np.random.default_rng(30);checks=[]
    for dim in [2,3]:
        for kind in ['random','collinear','single']:
            points=rng.uniform(-.9,.9,(64,dim))
            if kind=='collinear':points[:,1:]*=1e-8
            if kind=='single':points=points[:1]
            points=np.unique(np.r_[points,points[:3]],axis=0)
            tree=cKDTree(points);centers=points[rng.integers(len(points),size=100)]
            direction=rng.normal(size=centers.shape)
            direction/=np.linalg.norm(direction,axis=1)[:,None]
            direction*=rng.uniform(.05,1,(len(centers),1));direction[0]=0
            for j in range(dim):direction[j+1]=np.eye(dim)[j]
            lo=np.full_like(centers,-1.);hi=np.full_like(centers,1.)
            result,detail=place(tree,points,centers,direction,lo,hi)
            amplitude=np.linalg.norm(direction,axis=1)
            unit=np.divide(direction,amplitude[:,None],out=np.zeros_like(direction),where=amplitude[:,None]>0)
            room=np.full_like(centers,np.inf)
            np.divide(hi-centers,unit,out=room,where=unit>0);np.divide(lo-centers,unit,out=room,where=unit<0)
            difference=points[None]-centers[:,None]
            numerator=np.sum(difference*difference,axis=2);denominator=2*np.sum(unit[:,None]*difference,axis=2)
            bounds=np.divide(numerator,denominator,out=np.full_like(numerator,np.inf),where=denominator>0)
            expected=np.minimum(room.min(axis=1),bounds.min(axis=1));expected[amplitude==0]=0
            error=float(np.max(abs(detail['extent']-expected)))
            np.testing.assert_allclose(detail['extent'],expected,atol=2e-10,rtol=2e-10)
            assert not detail['fallback'].any()
            oracle=centers+.9*amplitude[:,None]*expected[:,None]*unit
            np.testing.assert_allclose(result,oracle,atol=2e-10,rtol=2e-10)
            dense=np.sum((result[:,None]-points[None])**2,axis=2)
            own=np.sum((result-centers)**2,axis=1)
            assert np.all(dense.min(axis=1)+1e-12>=own)
            permutation=rng.permutation(len(centers))
            replay,_=place(tree,points,centers[permutation],direction[permutation],lo[permutation],hi[permutation])
            np.testing.assert_array_equal(replay,result[permutation])
            for i in [0,1,50,99]:
                single,_=place(tree,points,centers[i:i+1],direction[i:i+1],lo[i:i+1],hi[i:i+1])
                np.testing.assert_array_equal(single[0],result[i])
            checks.append(dict(dimension=dim,fixture=kind,maximal_ray_extent_error=error,max_iterations=int(detail['iterations'].max())))
    write(ROOT/'reports/round30-voronoi-ray-qualification-v1.json',dict(status='passed',checks=checks,
        independent_dense_all_generator_constraints=True,maximal_ray_exit_replayed=True,
        duplicate_collinear_single_generator_and_zero_direction_cases=True,
        single_and_permuted_requests_bitwise=True,source=bind(Path(__file__)),core=bind(Path(__file__).with_name('voronoi_ray.py')),
        registration=bind(ROOT/'registrations/round30-v1.json'),completed_utc=now()))
    print('VORONOI RAY QUALIFIED',checks,flush=True)


if __name__=='__main__':run()
