"""Synthetic contraction, optimizer-control and exact-rank witnesses."""
from .common import *
from . import dimensional_annealing_core as core
from .reference_voxel_core import pca_plane
from .adaptive_reference_core import recall,pack_cell,reference_prefix
from .qualify_reference_voxel import dense_recall
import numpy as np
from threadpoolctl import threadpool_limits


QUAL=ROOT/'reports/dimensional-annealing-qualification-v1.json'


def run():
    rng=np.random.default_rng(280125);records=[]
    with threadpool_limits(limits=1):
        for kind in ['random','duplicates','collapsed','line']:
            n=48;points=rng.normal(size=(n,3)).astype(np.float32);native=rng.normal(size=(n,2)).astype(np.float32)
            if kind=='duplicates':points[1:8]=points[0];native[1:8]=native[0]
            if kind=='collapsed':points[:]=0;native[:]=0
            if kind=='line':points[:,1:]=0
            pca,metadata=pca_plane(points);rotated=core.frame(points,pca,metadata)
            np.testing.assert_array_equal(rotated[:,:2],pca)
            distances=lambda x:np.square(np.asarray(x,np.float64)[:,None]-np.asarray(x,np.float64)[None]).sum(-1)
            np.testing.assert_allclose(distances(points),distances(rotated),rtol=3e-6,atol=2e-6)
            source=rng.normal(size=(n,7));distance=distances(source);np.fill_diagonal(distance,-1.)
            neighbors=np.argsort(distance,axis=1,kind='stable')[:,:16].astype(np.int32)
            np.testing.assert_array_equal(neighbors[:,0],np.arange(n))
            outputs,details=core.run(native,rotated,neighbors,42)
            repeated,repeated_details=core.run(native,rotated,neighbors,42)
            assert repeated_details==details
            for arm in core.ARMS:np.testing.assert_array_equal(outputs[arm],repeated[arm])
            for arm,initial in [('native250',native),('abrupt250',pca)]:
                expected=initial.copy()
                for index in range(5):expected=core.layout(expected,neighbors,42,updates=50)
                np.testing.assert_array_equal(outputs[arm],expected)
            # Independent scalar implementation of each coordinate contraction.
            def oracle(value,cap):
                value=np.asarray(value,np.float64).copy();z=value[:,2]-value[:,2].mean()
                rms=float(np.sqrt(np.mean(z*z)));factor=min(1.,cap/rms) if rms else 1.
                value[:,2]=z*factor;return value
            value=np.asarray(rotated,np.float64);z=value[:,2]-value[:,2].mean();height=float(np.sqrt(np.mean(z*z)))
            for fraction in [1.,.75,.5,.25]:
                value=oracle(value,height*fraction)
                value=core.layout(value,neighbors,42,updates=50)
                value=oracle(value,height*fraction)
            expected=core.layout(value[:,:2],neighbors,42,updates=50)
            np.testing.assert_allclose(outputs['anneal250'],expected,atol=2e-6,rtol=2e-6)
            heights=[x['height_rms_cap'] for x in details['stages']['anneal250'][:-1]]
            assert all(a>=b for a,b in zip(heights,heights[1:]))
            for arm,local in outputs.items():
                packed=pack_cell(local,np.array([-2.,3.]),np.array([0.,4.]))
                assert np.all((packed>=[-2.,3.])&(packed<[0.,4.]))
                np.testing.assert_allclose(recall(packed,neighbors[:,1:16]),dense_recall(packed,neighbors[:,1:16]),rtol=0,atol=2e-15)
                assert sum(x['updates'] for x in details['stages'][arm])==250
            flat=core.contract(rotated,0.)
            np.testing.assert_array_equal(flat[:,:2],rotated[:,:2]);assert not flat[:,2].any()
            graph=np.empty((n+3,32),np.int32)
            for i in range(n+3):graph[i]=np.r_[i,rng.choice(np.delete(np.arange(n),i) if i<n else np.arange(n),31,replace=False)]
            changed=graph.copy();changed[n:,1:]=changed[n:,1:][:,::-1]
            for a,b in zip(reference_prefix(np.arange(n+3),graph,n),reference_prefix(np.arange(n+3),changed,n)):
                np.testing.assert_array_equal(a,b)
            records.append(dict(kind=kind,reference_rows=n,all_three_arms_deterministic=True,
                native_and_abrupt_controls_replay_five_original_50_update_calls=True,
                scalar_contraction_replays=True,nonincreasing_height_caps=True,zero_cap_exact=True,
                fixed_saved_PCA_plane_replayed=True,rotation_distance_tolerance=3e-6,
                full_source_rank_and_tie_oracles=True,original_tile_bounds_preserved=True,
                query_row_changes_leave_reference_graph_unchanged=True))
    immutable(QUAL,dict(status='passed',source=bind(Path(__file__)),core=bind(core.__file__),fixtures=records,
        bound_sources=[bind(Path(__file__).with_name(n+'.py')) for n in ['reference_voxel_core','adaptive_reference_core','qualify_reference_voxel']],
        optimizer=bind(REPO/'experiments/openalex_windows_20261024/joint_bh_core.py'),
        production_schedule=dict(updates_per_stage=50,three_dimensional_caps=[1.,.75,.5,.25],final_two_dimensional_updates=50),
        no_research_layout_or_query_outcome_read=True,completed_utc=now()))
    print('Dimensional annealing qualified: four synthetic layouts, three arms, exact controls, contraction and dense retrieval.',flush=True)


if __name__=='__main__':run()
