"""Scientific boundary fixtures for complete-control reporting adapters."""
import unittest
import numpy as np
from . import contrasts,learning


class AnalysisControls(unittest.TestCase):
    def test_similarity_and_heldout_collapse(self):
        rng=np.random.default_rng(6);af=rng.normal(size=(64,2));ac=rng.normal(size=(64,2));ids=np.arange(64)
        bf=3*af+5;bc=3*ac+5
        _,check,overlap=contrasts.geometry_evidence(af,bf,ac,bc,ids)
        self.assertLess(check['normalized_rms'],1e-12);self.assertTrue(np.all(overlap==1))
        _,check,_=contrasts.geometry_evidence(af,bf,ac,np.zeros_like(bc),ids)
        self.assertEqual(check['alignment_status'],'defined');self.assertTrue(np.isfinite(check['normalized_rms']))

    def test_undefined_zero_radius_preserves_native_and_ties(self):
        z=np.zeros((64,2));ids=np.arange(64)
        fit,check,overlap=contrasts.geometry_evidence(z,z,z,z,ids)
        self.assertIsNone(fit);self.assertIsNone(check['normalized_rms']);self.assertIsNone(check['native_normalized_drift'])
        self.assertTrue(np.all(check['native_distance']==0));self.assertTrue(np.all(overlap==1))

    def test_permutation_exposure_bounds_against_constructed_skips(self):
        rng=np.random.default_rng(7);e=40;p=4;weights=np.linspace(.01,1,e)
        for passes in [1,3,10]:
            perms=[rng.permutation(e) for _ in range(passes)];batches=np.concatenate(perms).reshape(-1,p)
            for skip_count in [0,2,5]:
                skip=rng.choice(len(batches),skip_count,replace=False);keep=np.ones(len(batches),bool);keep[skip]=False
                visited=np.unique(batches[keep]);stats=dict(pipeline_sampler_class='DeviceEdgeSampler',pipeline_positive_sampling='uniform',
                    pipeline_positive_with_replacement=False,pipeline_weighted_effective=False,pipeline_uniform_with_replacement=False,
                    n_pos_edges=e,attempted_batches=len(batches),positive_lr_optimizer_steps=int(keep.sum()),optimizer_steps_succeeded=int(keep.sum()),scheduler_steps=int(keep.sum()))
                proof=learning.graph_exposure(stats,int(keep.sum())*p,e,np.quantile(weights,[0,.1,.5,.9,.99,1]),p)
                self.assertLessEqual(proof['unique_successfully_exposed_directed_edges_lower_bound'],len(visited))
                self.assertLessEqual(proof['stored_fuzzy_weight_fraction_lower_bound'],weights[visited].sum()/weights.sum()+1e-14)
                if not skip_count:self.assertTrue(proof['exact_full_exposure_proven'])
        stats['pipeline_positive_with_replacement']=True
        with self.assertRaises(AssertionError):learning.graph_exposure(stats,4,e,np.quantile(weights,[0,.1,.5,.9,.99,1]),p)


if __name__=='__main__':unittest.main()
