"""Identity regression for the bounded calibration subset repair."""
import unittest
import numpy as np
from experiments.benchmark_20261019 import truth,metrics,map_rank_tree
from .cost_score_v2 import select_truth


class SubsetIdentityTests(unittest.TestCase):
    def setUp(self):
        rng=np.random.default_rng(817)
        self.r=rng.normal(size=(32,4)).astype(np.float32);self.q=rng.normal(size=(4,4)).astype(np.float32)
        self.ri=np.arange(32,dtype=np.int64);self.qi=np.arange(40,44,dtype=np.int64)
        full=truth.build_truth(self.q,self.r,self.qi,self.ri,'squared_l2',k=15)
        self.positions=np.array([2,0]);self.sub=select_truth(full,self.positions,self.qi[self.positions])

    def test_selected_truth_matches_direct_and_reordered_queries_reject(self):
        qi=self.qi[self.positions];q=self.q[self.positions]
        direct=truth.build_truth(q,self.r,qi,self.ri,'squared_l2',k=15)
        for key in ['offsets','ids','weights','eligible_counts','cutoff']:np.testing.assert_array_equal(self.sub[key],direct[key])
        self.assertEqual(self.sub['query_ids_sha256'],direct['query_ids_sha256'])
        self.assertEqual(self.sub['reference_ids_set_sha256'],direct['reference_ids_set_sha256'])
        metrics._validate_truth(self.sub,qi,self.ri)
        with self.assertRaises(ValueError):metrics._validate_truth(self.sub,qi[::-1],self.ri)

    def test_reference_set_change_rejects_and_matched_reorder_preserves_scores(self):
        qi=self.qi[self.positions];qm=self.q[self.positions,:2];rm=self.r[:,:2]
        changed=self.ri.copy();changed[-1]=100
        with self.assertRaises(ValueError):metrics._validate_truth(self.sub,qi,changed)
        duplicate=self.ri.copy();duplicate[-1]=duplicate[0]
        with self.assertRaises(ValueError):metrics._validate_truth(self.sub,qi,duplicate)
        scores=[]
        for order in [np.arange(32),np.arange(31,-1,-1)]:
            rank=map_rank_tree.exact_map_rank_tree(qm,rm[order],qi,self.ri[order],self.sub)
            scores.append(metrics.score_exact(qm,rm[order],qi,self.ri[order],self.sub,rank_result=rank))
        for key in ['recall','rank_strictly_closer','rank_tie_count','coverage']:np.testing.assert_array_equal(scores[0][key],scores[1][key])

    def test_full_synthetic_tie_identity(self):
        ids=np.arange(32,dtype=np.int64);qi=np.array([-1,-2],np.int64)
        t=dict(offsets=np.array([0,15,30]),ids=np.tile(np.arange(15),2),weights=np.ones(30),eligible_counts=np.full(2,32),cutoff=np.zeros(2,np.float32),
            query_ids_sha256=truth.array_sha256(qi),reference_ids_set_sha256=truth.array_sha256(np.sort(ids)))
        qm=np.zeros((2,2));rm=np.zeros((32,2));rank=map_rank_tree.exact_map_rank_tree(qm,rm,qi,ids,t)
        result=metrics.score_exact(qm,rm,qi,ids,t,rank_result=rank)
        np.testing.assert_array_equal(result['rank_tie_count'],np.full(30,32))
        np.testing.assert_allclose(result['recall'],np.tile([15/32,1,1],(2,1)))


if __name__=='__main__':unittest.main()
