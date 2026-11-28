from .common import *
from .query_geometry_core import scores,full_scores,proposals
import numpy as np
from scipy.spatial import cKDTree


def run():
    rng=np.random.default_rng(20261024);errors=[]
    for duplicate in [False,True]:
        points=rng.normal(size=(301,2))
        if duplicate:points=np.round(points);points[:60]=0
        positive=points[rng.choice(len(points),15,replace=False)]
        positions=np.r_[points[:8],rng.normal(size=(60,2)),np.zeros((2,2))]
        tree=cKDTree(points);actual=scores(tree,points,positions,positive);expected=full_scores(points,positions,positive)
        np.testing.assert_array_equal(actual,expected);errors.append(float(np.max(abs(actual-expected))))
        np.testing.assert_array_equal(scores(tree,points,positions[::-1],positive),actual[::-1])
        for i in [0,5,69]:np.testing.assert_array_equal(scores(tree,points,positions[i:i+1],positive)[0],actual[i])
        initial=np.array([0.,0.]);optimized=np.array([.1,-.1]);p=proposals(positive,initial,optimized,np.full(2,-.8),np.full(2,.8),.5)
        assert p.shape==(577,2);np.testing.assert_array_equal(p[0],optimized)
        assert (np.linalg.norm(p-initial,axis=1)<=.5+1e-14).all() and ((p>=-.8)&(p<=.8)).all()
    write(ROOT/'reports/round62-geometry-qualification-v1.json',dict(status='passed',core=bind(Path(__file__).with_name('query_geometry_core.py')),
        exact_dense_score_replay=True,duplicate_cutoff_more_than32_fixture=True,individual_and_permuted_scores_bitwise=True,
        candidate_count=577,optimizer_candidate_preserved=True,trust_ball_and_bounds_checked=True,max_error=max(errors),source=bind(Path(__file__)),completed_utc=now()))
    print('QUERY GEOMETRY QUALIFIED',flush=True)

if __name__=='__main__':run()
