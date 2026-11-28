"""Independent exact-prefix and matched optimizer fixtures."""
from .common import *
from .joint_adaptive_core import diagnostics,filtered
import numpy as np


def run():
    rng=np.random.default_rng(46);n=160;z=rng.normal(size=(n,3));z[80:]+=30
    labels=np.arange(n)//80
    d=((z[:,None]-z[None,:])**2).sum(axis=2);np.fill_diagonal(d,np.inf)
    order=np.argsort(d,axis=1,kind='stable')[:,:90]
    indices=np.column_stack((np.arange(n),order))
    accepted,diagnostic=diagnostics(indices,labels,minimum=32)
    assert accepted
    for side in range(2):
        rows,child=filtered(indices,labels,side)
        exact=np.argsort(d[np.ix_(rows,rows)],axis=1,kind='stable')[:,:15]
        np.testing.assert_array_equal(child[:,1:],exact)
    # Equal-distance source-ID ordering survives the stable filter.
    tied=np.ones((n,n));np.fill_diagonal(tied,np.inf)
    prefix=np.column_stack((np.arange(n),np.argsort(tied,axis=1,kind='stable')[:,:90]))
    sides=np.arange(n)%2
    for side in range(2):
        rows,child=filtered(prefix,sides,side)
        exact=np.argsort(tied[np.ix_(rows,rows)],axis=1,kind='stable')[:,:15]
        np.testing.assert_array_equal(child[:,1:],exact)
    from .joint_bh_core import layout
    from openTSNE import TSNEEmbedding,affinity
    from scipy.sparse import csr_matrix
    x=rng.normal(size=(n,2));a=csr_matrix((np.ones(n*15),(np.repeat(np.arange(n),15),indices[:,1:16].ravel())),shape=(n,n))
    direct=TSNEEmbedding(x,affinity.PrecomputedAffinities(a+a.T,normalize=True),n_jobs=1,random_state=42,
        dof=.7,negative_gradient_method='bh',theta=.5).optimize(150,exaggeration=1.,momentum=.8)
    np.testing.assert_array_equal(layout(x,indices,42,updates=150),np.asarray(direct,np.float32))
    write(ROOT/'reports/round46-qualification-v1.json',dict(status='passed',
        inherited_prefix_exact15_replayed=True,stable_source_id_ties_replayed=True,
        direct_150_update_optimizer_bitwise=True,dense_tree_force_qualification=bind(ROOT/'reports/round43-bh-qualification-v1.json'),
        core=bind(Path(__file__).with_name('joint_adaptive_core.py')),source=bind(Path(__file__)),completed_utc=now()))


if __name__=='__main__':run()
