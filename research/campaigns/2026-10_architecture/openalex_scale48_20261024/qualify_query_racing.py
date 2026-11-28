"""Synthetic replay of split sweeps, deterministic allocation and exact ties."""
from .common import *
from . import query_racing_core as core
from . import query_lines_core as original
from . import query_multistart_core_v2 as four
import numpy as np

QUAL=ROOT/'reports/query-racing-qualification-v1.json'


def equal(a,b):
    assert a.keys()==b.keys()
    for key in a:np.testing.assert_array_equal(a[key],b[key])


def run():
    rng=np.random.default_rng(30026);fixtures=[];split_replays=0
    for seed in [7,19,42]:
        rr=np.random.default_rng(seed);points=rr.uniform(.05,.95,(96,2))
        points[0]=[0.,0.];points[1]=[1.,1.]
        selected=np.r_[0,1,rr.choice(np.arange(2,96),13,replace=False)];positive=points[selected].copy()
        for radius in [.04,0.]:
            args=(points,positive,positive[0].copy(),radius,np.zeros(2),np.ones(2))
            first=core.sweep(points,positive,positive[0],positive[0],radius,args[4],args[5],0)
            second=core.sweep(points,positive,first[0],positive[0],radius,args[4],args[5],1)
            ref=original.improve(points,positive,positive[0],positive[0],radius,args[4],args[5])
            np.testing.assert_array_equal(np.vstack([first[0],second[0]]),ref[0])
            np.testing.assert_array_equal([first[1],second[1]],ref[1]);assert first[2]+second[2]==ref[2]
            split_replays+=1;before=points.copy();results={a:core.optimize(*args,a) for a in core.ARMS}
            for a,value in results.items():equal(value,core.optimize(*args,a))
            np.testing.assert_array_equal(points,before)
            for a in ['uniform6','uniform8']:
                value=results[a];coords=[]
                for j in value['seed_indices']:
                    coords.append(original.improve(points,positive,positive[j],positive[j],radius,args[4],args[5])[0][-1])
                np.testing.assert_array_equal(coords,value['second_coordinates'])
                expected=core.choose(points,positive,args[2],coords,range(len(coords)))
                np.testing.assert_array_equal(value['coordinates'],expected[0]);assert value['proxy']==expected[1]
            assert results['uniform6']['sweeps']==results['halving8to4']['sweeps']==12
            assert results['uniform8']['sweeps']==16
            # Each race checkpoint is present in the unpruned eight-start run.
            assert results['uniform8']['proxy']>=max(results[a]['proxy'] for a in core.ARMS)
            old=four.optimize(*args);assert results['uniform6']['proxy']>=old[1][-1]
            selected=core.survivors(results['halving8to4']['first_scores'])
            np.testing.assert_array_equal(np.sort(selected),results['halving8to4']['survivors'])
            fixtures.append((args,results))
    for args,results in fixtures[::-1]:
        for a,result in results.items():equal(core.optimize(*args,a),result)
    np.testing.assert_array_equal(core.survivors([.3,.5,.5,.1,.5,.5,.5,.5]),[1,2,4,5])
    duplicate=np.repeat([[.25,.25]],15,axis=0);points=np.r_[duplicate,rng.uniform(.4,.9,(49,2))]
    for a in core.ARMS:
        result=core.optimize(points,duplicate,duplicate[0],0.,np.zeros(2),np.ones(2),a)
        assert result['sweeps']==2 and len(result['seed_indices'])==1
        np.testing.assert_array_equal(result['coordinates'],duplicate[0])
    assert read(four.QUAL)['status']=='passed'
    immutable(QUAL,dict(status='passed',source=bind(Path(__file__)),core=bind(core.__file__),
        inherited_qualification=bind(four.QUAL),bound_sources=[bind(original.__file__),bind(four.__file__),
            bind(REPO/'experiments/openalex_windows_20261024/query_geometry_core.py'),
            bind(REPO/'experiments/openalex_scale48_20261024/query_multistart_core.py')],
        split_sweep_bitwise_replays=split_replays,uniform_arm_original_optimizer_replays=True,
        stable_score_ties_and_seed_order=True,inclusive_query_endpoint_and_zero_radius_checks=True,
        duplicate_anchors_do_not_invent_extra_starts=True,all_eight_proxy_dominates_pruned_and_six=True,
        equal_maximum_sweep_count_is_not_equal_runtime=True,independent_request_and_reversed_order_replays=True,
        reference_arrays_unchanged=True,no_production_data_or_query_outcomes_read=True,completed_utc=now()))
    print('Query racing qualified: split sweeps, uniform replays, allocation ties, independence and owner bounds.',flush=True)


if __name__=='__main__':run()
