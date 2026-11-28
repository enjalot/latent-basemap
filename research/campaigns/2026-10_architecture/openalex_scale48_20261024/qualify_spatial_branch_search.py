"""Affine bound oracles and independent request replays before R36 pilot data."""
from .common import *
from . import spatial_branch_search_core as core
from itertools import product
import numpy as np

INTENT=ROOT/'registrations/round36-spatial-branch-search-intent-v1.json'
QUAL=ROOT/'reports/spatial-branch-search-core-qualification-v1.json'


def same(a,b):
    assert a.keys()==b.keys()
    for key in a:
        if isinstance(a[key],np.ndarray):np.testing.assert_array_equal(a[key],b[key])
        else:assert a[key]==b[key],key


def rejected(fn):
    try:fn()
    except (AssertionError,ValueError,IndexError):return
    raise AssertionError('Invalid branch-search fixture was accepted.')


def run():
    intent=read(INTENT);assert intent['new_branch_coordinates_opened'] is False
    rng=np.random.default_rng(36025);boxes=queries=nontrivial=0;results=[];maximum_affine_error=0.
    for n,scale,offset,duplicates in [(15,1.,0.,False),(32,1.,0.,False),(80,1.,0.,True),
            (300,1.,0.,False),(80,1e-6,0.,False),(80,2.,1e6,False)]:
        lower=np.array([.13,.21])*scale+offset;upper=lower+np.array([.7,1.3])*scale
        points=lower+rng.uniform(.001,.999,(n,2))*(upper-lower)
        if duplicates:points[:25]=points[25]
        positive=points[rng.choice(n,15,replace=False)];state=core.prepare_bound(points,positive,lower,upper)
        for k in range(20):
            endpoints=np.sort(rng.uniform(.001,.999,(2,2)),axis=0);lo=lower+endpoints[0]*(upper-lower);hi=lower+endpoints[1]*(upper-lower)
            if k==0:lo=lower.copy();hi=upper.copy()
            bound=core.rectangle_bound(state,lo,hi);nontrivial+=int(bound<1)
            corners=np.array(list(product(*zip(lo,hi))),np.float64)
            # The affine function's maximum over all corners is an independent
            # extremum oracle for the coefficientwise selected corner.
            direct=np.stack([state['constant']+np.sum(state['coefficient']*corner,axis=2) for corner in corners]).max(0)
            expected=state['constant']+np.sum(state['coefficient']*np.where(state['coefficient']>=0,hi,lo),axis=2)
            maximum_affine_error=max(maximum_affine_error,float(abs(expected-direct).max()))
            np.testing.assert_array_equal(expected,direct)
            x,y=np.meshgrid(np.linspace(lo[0],hi[0],7),np.linspace(lo[1],hi[1],7),indexing='ij')
            q=np.c_[x.ravel(),y.ravel()];values=core.full_scores(points,q,positive)
            assert (values<=bound+1e-15).all(),(n,scale,offset,bound,float(values.max()))
            # Negative affine maxima beyond the guard must correspond to
            # strictly closer competitors at all sampled query positions.
            guaranteed=expected < -state['guard'];competitors=points[state['competitor_indices']]
            for query in q[::8]:
                dc=((query-competitors)**2).sum(2);dp=((query-positive)**2).sum(1)[:,None]
                assert (dc[guaranteed] < np.broadcast_to(dp,dc.shape)[guaranteed]).all()
            boxes+=1;queries+=len(q)
        baseline=lower+.43*(upper-lower);by_arm={}
        for arm in core.ARMS:
            value=core.optimize(points,positive,baseline,lower,upper,arm);by_arm[arm]=value
            assert value['evaluated_boxes']<=core.BUDGETS[arm] and value['bounded_boxes']<=1+2*value['evaluated_boxes']
            assert value['proxy']>=value['initial_proxy'] and value['frontier_proxy_gap']>=0
            assert ((value['coordinates']>=lower)&(value['coordinates']<=upper)).all()
        assert by_arm['branch512']['proxy']>=by_arm['branch128']['proxy']
        for arm in core.ARMS[::-1]:same(by_arm[arm],core.optimize(points,positive,baseline,lower,upper,arm))
        results.append(dict(reference_rows=n,scale=scale,offset=offset,duplicates=duplicates,
            arms={a:{k:v[k] for k in ['initial_proxy','proxy','evaluated_boxes','bounded_boxes','frontier_proxy_gap']} for a,v in by_arm.items()}))
    assert nontrivial>0
    # Coincident points create a complete tie plateau. Equality must retain the
    # original coordinate, while the loose bound must not become a false gap0.
    points=np.full((80,2),.5);positive=points[:15];lower=np.zeros(2);upper=np.ones(2);baseline=np.array([.23,.79])
    plateau=[]
    for arm in core.ARMS:
        value=core.optimize(points,positive,baseline,lower,upper,arm)
        np.testing.assert_array_equal(value['coordinates'],baseline)
        assert value['proxy']==15/80 and value['proxy_gain']==0 and value['frontier_proxy_gap']>0
        plateau.append(dict(arm=arm,evaluated=value['evaluated_boxes']))
    # Fifteen references guarantee objective1 everywhere, including ties.
    for arm in core.ARMS:
        value=core.optimize(points[:15],positive,baseline,lower,upper,arm)
        assert value['early_exact_proxy_one'] and value['evaluated_boxes']==value['bounded_boxes']==0 and value['frontier_proxy_gap']==0
        np.testing.assert_array_equal(value['coordinates'],baseline)
    lo=np.ones(2);hi=np.nextafter(lo,np.inf);p=np.tile(np.array(list(product(*zip(lo,hi)))),(20,1));positive=p[:15]
    tiny=core.optimize(p,positive,lo,lo,hi,'branch128')
    assert tiny['unsplittable_boxes']==1 and tiny['frontier_proxy_upper']==1 and tiny['frontier_proxy_gap']>0
    invalid=[lambda:core.optimize(points[:14],positive,baseline,lower,upper,'branch128'),
        lambda:core.optimize(points,points[:14],baseline,lower,upper,'branch128'),
        lambda:core.optimize(points,points[:15],[-.1,.2],lower,upper,'branch128'),
        lambda:core.optimize(points,points[:15],baseline,lower,lower,'branch128'),
        lambda:core.optimize(points,points[:15],baseline,lower,upper,'unlimited')]
    for fn in invalid:rejected(fn)
    immutable(QUAL,dict(status='passed',source=bind(Path(__file__)),core=bind(core.__file__),intent=bind(INTENT),
        bound_sources=[bind(REPO/'experiments/openalex_windows_20261024/query_geometry_core.py')],
        analytic_rectangle_extremum_cases=boxes,maximum_affine_extremum_error=maximum_affine_error,
        exhaustive_grid_query_bound_witnesses=queries,nontrivial_rectangle_bounds=nontrivial,
        sampled_guaranteed_strictly_closer_comparisons_pass=True,scaled_translated_duplicate_and_small_population_cases=results,
        bound_budget_prefix_monotonicity_and_reverse_request_replays=True,exact_tree_and_full_objective_replay=True,
        tied_plateau_original_coordinate_retained=plateau,exact_proxy_one_stops_without_bound_search=True,
        unsplittable_float_rectangle_retains_unresolved_upper=True,invalid_inputs_rejected=len(invalid),
        scope='Analytic real-arithmetic optimistic rank bound plus a conservative FP64 guard checked by fixtures; not a formal floating-point certificate or true-neighbor guarantee.',
        no_actual_query_coordinates_or_new_retrieval_truth_opened=True,completed_utc=now()))
    print('R36 spatial bounds qualified:',boxes,'rectangles,',queries,'dense query witnesses, independent search replays.',flush=True)


if __name__=='__main__':run()
