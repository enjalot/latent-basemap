"""Replay both phases independently after the dense tree-force qualification."""
from .common import *
from .joint_cold_bh_core import task
import numpy as np


def run():
    from threadpoolctl import threadpool_limits
    from scipy.sparse import csr_matrix
    from openTSNE import TSNEEmbedding, affinity
    qualified = ROOT/'reports/round43-bh-qualification-v1.json'
    q = read(qualified)
    assert q['status'] == 'passed'
    with threadpool_limits(limits=1):
        rng = np.random.default_rng(44024)
        x, y = rng.normal(size=(128,17)), rng.normal(size=(128,2))*10
        distances = np.sum((x[:,None]-x[None])**2,axis=2)
        indices = np.argsort(distances,axis=1,kind='stable')[:,:91]
        dense = np.zeros((128,128))
        for row in range(128):
            dense[row,indices[row,1:16]] = 1
        aff = affinity.PrecomputedAffinities(csr_matrix(dense+dense.T),normalize=True)
        z = y-y.mean(axis=0)
        initial = z/max(z[:,0].std(),1e-8)*1e-4
        model = TSNEEmbedding(initial,aff,n_jobs=1,random_state=42,dof=.7,negative_gradient_method='bh',theta=.5)
        model = model.optimize(250,exaggeration=12,momentum=.5)
        expected = np.asarray(model.optimize(750,momentum=.8),np.float32)
        folder = ROOT/'data/round44-qualification'
        folder.mkdir()
        np.save(folder/'initial.npy',y)
        np.savez(folder/'graph.npz',rows=np.arange(128),indices=indices)
        rows, actual, seconds = task((str(folder/'graph.npz'),str(folder/'initial.npy'),'tsne15_heavy',42))
        np.testing.assert_array_equal(rows,np.arange(128))
        np.testing.assert_array_equal(actual,expected)
    write(ROOT/'reports/round44-cold-bh-qualification-v1.json',dict(status='passed',
        independent_dense_affinity_two_phase_bitwise=True,updates=1000,theta=.5,dof=.7,
        force_qualification=bind(qualified),core=bind(Path(__file__).with_name('joint_cold_bh_core.py')),
        source=bind(Path(__file__)),registration=bind(ROOT/'registrations/round44-v1.json'),completed_utc=now()))
    print('FULL TREE RESTART QUALIFIED',seconds,flush=True)


if __name__=='__main__':
    run()
