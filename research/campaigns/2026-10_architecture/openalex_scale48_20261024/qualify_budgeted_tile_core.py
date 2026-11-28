"""Independent exhaustive fixtures for conservative whole-tile allocation."""
from .common import *
from . import budgeted_tile_routing_core as core
from . import local_neighbor_routing as parent
import itertools
import numpy as np

QUAL=ROOT/'reports/budgeted-tile-routing-core-qualification-v1.json'

def reject(f):
    try:f()
    except (AssertionError,ValueError,IndexError):return
    raise AssertionError('malformed input accepted')

def exhaustive(costs,values,budget,units,max_items):
    best=0.;feasible=[]
    rounded=[(int(c)*units+budget-1)//budget for c in costs]
    for k in range(min(max_items,len(costs))+1):
        for indices in itertools.combinations(range(len(costs)),k):
            if sum(rounded[i] for i in indices)>units:continue
            assert sum(int(costs[i]) for i in indices)<=budget
            value=sum(float(values[i]) for i in indices)
            best=max(best,value);feasible.append(indices)
    return best,feasible

def run():
    parent.validate();intent=read(ROOT/'registrations/round40-budgeted-tile-routing-intent-v1.json')
    assert core.POLICIES==intent['policies']
    rng=np.random.default_rng(40025);checks=0;subset_checks=0
    for trial in range(180):
        n=int(rng.integers(0,11));budget=int(rng.integers(1,500));cost=rng.integers(1,budget+1,n,dtype=np.int64)
        values=rng.integers(1,65,n).astype(np.float64)/64;max_items=int(rng.integers(0,8))
        answers={}
        for units in [128,256]:
            selected,work=core.rounded_knapsack(cost,values,budget,units,max_items)
            expected,feasible=exhaustive(cost,values,budget,units,max_items)
            assert sum(values[selected])==work['dp_value']==expected
            assert len(selected)<=max_items and cost[selected].sum()<=budget
            np.testing.assert_array_equal(selected,core.rounded_knapsack(cost.copy(),values.copy(),budget,units,max_items)[0])
            answers[units]=expected;checks+=1;subset_checks+=len(feasible)
            if units==128:
                for subset in feasible:assert sum((int(cost[i])*256+budget-1)//budget for i in subset)<=256
        assert answers[256]>=answers[128]
    # Stable equal-state retention and final cardinality/cost priorities.
    np.testing.assert_array_equal(core.rounded_knapsack(np.array([4,4]),np.array([.5,.5]),4,128,1)[0],[0])
    np.testing.assert_array_equal(core.rounded_knapsack(np.array([4,3]),np.array([.5,.5]),4,128,1)[0],[1])
    np.testing.assert_array_equal(core.rounded_knapsack(np.array([4,2,2]),np.array([1.,.5,.5]),4,128,2)[0],[0])
    # Integer ceiling arithmetic remains conservative with products above32-bit.
    costs=np.array([123456789012,222222222222,65432098765],np.int64);values=np.array([.25,.5,.125]);budget=333333333333
    chosen,w=core.rounded_knapsack(costs,values,budget,256,7)
    expected,_=exhaustive(costs,values,budget,256,7);assert values[chosen].sum()==expected
    for n in [8,16,32]:
        for trial in range(30):
            populations=rng.integers(1,250,n,dtype=np.int64);scores=rng.integers(1,65,n).astype(np.float64)/64
            owner=int(rng.integers(n));others=np.array([i for i in rng.permutation(n) if i!=owner][:int(rng.integers(0,8))])
            baseline=np.r_[owner,others].astype(np.int32)
            for units in [128,256]:
                selected,stats=core.allocate(scores,populations,owner,baseline,units)
                assert owner in selected and len(selected)<=8 and populations[selected].sum()<=populations[baseline].sum()
                assert core.canonical_utility(selected,scores)>=core.canonical_utility(baseline,scores)
                if stats['baseline_retained']:np.testing.assert_array_equal(selected,baseline)
                else:assert stats['proposed_utility']>stats['baseline_utility']
                assert stats['original_payload_budget']==populations[baseline].sum()
    pop=np.array([100,1,1,1],np.int64);baseline=np.array([0],np.int32)
    selected,stats=core.allocate(np.array([.1,.3,.3,.3]),pop,0,baseline,128)
    np.testing.assert_array_equal(selected,baseline);assert stats['baseline_retained'] and stats['candidate_owner_count']==0
    # Equal utility preserves the original route even if the proposed union is cheaper.
    pop=np.array([1,5,4],np.int64);baseline=np.array([0,1],np.int32)
    selected,stats=core.allocate(np.array([.25,.375,.375]),pop,0,baseline,128)
    np.testing.assert_array_equal(selected,baseline);assert stats['baseline_retained']
    bad=[lambda:core.rounded_knapsack(np.array([0]),np.array([1.]),10,128,1),
        lambda:core.rounded_knapsack(np.array([11]),np.array([1.]),10,128,1),
        lambda:core.rounded_knapsack(np.array([1.]),np.array([1.]),10,128,1),
        lambda:core.rounded_knapsack(np.array([1]),np.array([np.nan]),10,128,1),
        lambda:core.rounded_knapsack(np.array([1]),np.array([1.]),0,128,1),
        lambda:core.rounded_knapsack(np.array([1]),np.array([1.]),10,257,1),
        lambda:core.rounded_knapsack(np.array([1]),np.array([1.]),10,128,8),
        lambda:core.allocate(np.array([.5,.5]),np.array([1,2]),0,np.array([1]),128),
        lambda:core.allocate(np.array([.5,.5]),np.array([1,2]),0,np.array([0,0]),128)]
    for f in bad:reject(f)
    immutable(QUAL,dict(status='passed',source=bind(Path(__file__)),core=bind(core.__file__),
        intent=bind(ROOT/'registrations/round40-budgeted-tile-routing-intent-v1.json'),
        inherited_source_bindings=[bind(parent.__file__),bind(parent.core.__file__),bind(parent.previous.core.__file__)],
        exhaustive_dynamic_program_oracles=checks,feasible_subsets_checked=subset_checks,
        all_cost_cardinality_mandatory_owner_and_fallback_invariants=True,
        conservative_128to256_feasible_set_nesting_verified=True,
        exact_state_ties_and_final_cardinality_cost_ties_checked=True,
        large_integer_ceiling_and_zero_budget_verified=True,malformed_fixtures_rejected=len(bad),
        no_new_actual_routes_or_scores_opened=True,completed_utc=now()))
    print('R40 core qualified',checks,'exhaustive DP cases;',subset_checks,'feasible subsets.',flush=True)

if __name__=='__main__':run()
