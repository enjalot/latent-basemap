"""Analytic and independent scalar checks for the covariance decomposition."""
from .common import *
from . import density_owner_core as core
from experiments.metrics.density_v3 import spearman
import numpy as np
from scipy.stats import rankdata

QUAL=ROOT/'reports/density-owner-qualification-v1.json'


def run():
    rng=np.random.default_rng(2026102529);cases=0
    for n in [7,31,96,257]:
        for groups in [1,3,11,n]:
            for ties in [False,True]:
                x=rng.uniform(.1,2,n);y=rng.uniform(.1,3,n)
                if ties:x=np.round(x,1);y=np.round(y,1)
                owners=rng.integers(0,groups,n)*7-19
                r=core.compute(x,y,owners)['rank'];a,b=rankdata(x),rankdata(y)
                norm=np.linalg.norm(a-a.mean())*np.linalg.norm(b-b.mean())
                within=between=0.
                for owner in set(owners.tolist()):
                    selected=owners==owner;mx=a[selected].mean();my=b[selected].mean()
                    within+=sum((float(u)-mx)*(float(v)-my) for u,v in zip(a[selected],b[selected]))
                    between+=int(selected.sum())*(mx-a.mean())*(my-b.mean())
                np.testing.assert_allclose([r['correlation'],r['within_component'],r['between_component']],
                    [spearman(x,y),within/norm,between/norm],rtol=0,atol=2e-14)
                perm=rng.permutation(n);p=core.compute(x[perm]**3,y[perm]**3,owners[perm]*-5)['rank']
                for key in ['correlation','within_component','between_component','within_centered_correlation','between_mean_correlation']:
                    if r[key] is None:assert p[key] is None
                    else:np.testing.assert_allclose(r[key],p[key],rtol=0,atol=2e-14)
                cases+=1
    x=np.arange(1,25,dtype=float);y=x*x
    one=core.compute(x,y,np.zeros(24,int))['rank']
    assert one['correlation']==one['within_component']==1 and one['between_component']==0
    assert one['between_mean_correlation'] is None
    single=core.compute(x,y,np.arange(24))['rank']
    assert single['correlation']==single['between_component']==1 and single['within_component']==0
    assert single['within_centered_correlation'] is None
    collapsed=core.compute(x,np.zeros(24),np.arange(24)%3)
    assert collapsed['rank']['status']==collapsed['log_radius']['status']=='undefined'
    assert collapsed['rank']['correlation'] is None and collapsed['map_zero_radius_count']==24
    simpson=core.compute(np.r_[1.,2.,10.,11.],np.r_[2.,1.,11.,10.],[0,0,1,1])['rank']
    assert simpson['correlation']>0 and simpson['within_component']<0 and simpson['between_component']>simpson['correlation']
    immutable(QUAL,dict(status='passed',source=bind(Path(__file__)),core=bind(core.__file__),
        density_core=bind(REPO/'experiments/metrics/density_v3.py'),random_tied_scalar_oracles=cases,
        owner_relabel_and_row_permutation_checks=True,monotone_rank_invariance=True,
        single_owner_and_singleton_owners_analytic=True,constant_and_zero_radii_remain_undefined=True,
        opposite_signed_within_between_components=True,no_research_outcomes_read=True,completed_utc=now()))
    print('Density owner decomposition qualified:',cases,'scalar fixtures.',flush=True)


if __name__=='__main__':run()
