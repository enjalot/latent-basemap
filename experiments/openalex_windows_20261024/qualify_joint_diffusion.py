"""Replay finite diffusion and verify unequal-region graph cuts on cliques."""
from .common import *
from .joint_diffusion_cut import diffuse,choose
import numpy as np
from scipy.sparse import csr_matrix


def run():
    n=160;labels=np.r_[np.zeros(40,int),np.ones(120,int)]
    a=(labels[:,None]==labels[None,:]).astype(np.int32);np.fill_diagonal(a,0)
    a[39,40]=a[40,39]=1
    sparse=csr_matrix(a);value,residual=diffuse(sparse,0)
    degree=a.sum(axis=1);restart=np.eye(1,n,0).ravel();direct=restart.copy()
    for _ in range(128):direct=.1*restart+.9*(a@(direct/degree))
    np.testing.assert_allclose(value,direct/degree,rtol=0,atol=1e-16)
    d=np.where(labels[:,None]==labels[None,:],1.,10.);np.fill_diagonal(d,np.inf)
    ix=np.column_stack((np.arange(n),np.argsort(d,axis=1,kind='stable')[:,:90]))
    chosen,cut,diagnostic=choose(ix,0,dict(minimum=32,retention=.9,tail=.5))
    assert len(np.unique(chosen[:40]))==len(np.unique(chosen[40:]))==1 and chosen[0]!=chosen[-1]
    assert sorted(np.bincount(chosen).tolist())==[40,120] and cut==0
    write(ROOT/'reports/round47-diffusion-qualification-v1.json',dict(status='passed',
        finite_diffusion_dense_replay=True,unequal_disconnected_regions_recovered=True,
        core=bind(Path(__file__).with_name('joint_diffusion_cut.py')),source=bind(Path(__file__)),
        inherited_prefix_qualification=bind(ROOT/'reports/round46-qualification-v1.json'),completed_utc=now()))


if __name__=='__main__':run()
