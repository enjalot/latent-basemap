"""R40: conservative integer-payload allocation over fixed complete tiles."""
import numpy as np
from . import local_neighbor_routing_core as local
from .bulk_window_core import mark, exact_cover, covered_leaves

POLICIES=[dict(arm='bulk12_replay',kind='baseline',alpha=0.,units=0),
    dict(arm='local_boundary025_replay',kind='local_control',alpha=.25,units=0),
    dict(arm='local_boundary050_replay',kind='local_control',alpha=.5,units=0),
    dict(arm='budget_votes_u256',kind='budget',alpha=0.,units=256),
    dict(arm='budget_boundary025_u128',kind='budget',alpha=.25,units=128),
    dict(arm='budget_boundary025_u256',kind='budget',alpha=.25,units=256),
    dict(arm='budget_boundary050_u256',kind='budget',alpha=.5,units=256)]
ARMS=[v['arm'] for v in POLICIES]
TARGETS={a:12 for a in ARMS}
CONTEXT_FIELDS=local.CONTEXT_FIELDS
SOLVER_FIELDS=['baseline_utility','proposed_utility','selected_utility','original_payload_budget',
    'rounded_capacity','proposed_rounded_cost','candidate_owner_count','reachable_final_states',
    'dp_proposal_states','baseline_retained','original_leaf_count']
local_context=local.local_context


def canonical_utility(selected,scores):
    value=0.
    for owner in np.sort(selected):value+=float(scores[owner])
    return value


def rounded_knapsack(costs,values,budget,units,max_items):
    """Maximize FP64 utility under conservative integer costs; stable DP ties."""
    costs=np.asarray(costs);values=np.asarray(values)
    assert costs.ndim==values.ndim==1 and costs.shape==values.shape and costs.dtype.kind in 'iu'
    assert (costs>0).all() and np.isfinite(values).all() and (values>0).all()
    assert isinstance(budget,(int,np.integer)) and budget>0
    assert isinstance(units,(int,np.integer)) and 1<=units<=256
    assert isinstance(max_items,(int,np.integer)) and 0<=max_items<=7
    assert (costs<=budget).all() and budget<=10**12
    # Python integer products avoid overflow even in deliberately large fixtures.
    rounded=np.array([(int(c)*int(units)+int(budget)-1)//int(budget) for c in costs],np.int64)
    assert ((rounded>=1)&(rounded<=units)).all()
    states=np.full((max_items+1,units+1),-np.inf);states[0,0]=0.
    take=np.zeros((len(costs),max_items+1,units+1),bool);proposals=0
    for i,(cost,value) in enumerate(zip(rounded,values)):
        cost=int(cost)
        for count in range(min(max_items,i+1),0,-1):
            proposal=states[count-1,:units+1-cost]+float(value)
            current=states[count,cost:]
            better=proposal>current
            proposals+=int(np.isfinite(proposal).sum())
            current[better]=proposal[better];take[i,count,cost:]=better
    flat=int(np.argmax(states));count,capacity=np.unravel_index(flat,states.shape)
    chosen=[];remaining_count=int(count);remaining_capacity=int(capacity)
    for i in range(len(costs)-1,-1,-1):
        if take[i,remaining_count,remaining_capacity]:
            chosen.append(i);remaining_count-=1;remaining_capacity-=int(rounded[i])
    assert remaining_count==remaining_capacity==0
    chosen=np.array(chosen[::-1],np.int32)
    assert len(chosen)==count<=max_items and int(rounded[chosen].sum())==capacity<=units
    assert int(costs[chosen].sum())<=budget
    return chosen,dict(rounded_cost=int(capacity),candidate_owner_count=len(costs),
        reachable_final_states=int(np.isfinite(states).sum()),dp_proposal_states=proposals,
        dp_value=float(states[count,capacity]))


def allocate(scores,populations,query_owner,baseline,units):
    scores=np.asarray(scores);pop=np.asarray(populations);baseline=np.asarray(baseline)
    assert scores.ndim==pop.ndim==1 and scores.shape==pop.shape and pop.dtype.kind in 'iu' and (pop>0).all()
    assert np.isfinite(scores).all() and (scores>=0).all()
    assert baseline.ndim==1 and baseline.dtype.kind in 'iu' and 1<=len(baseline)<=8
    assert len(np.unique(baseline))==len(baseline) and ((baseline>=0)&(baseline<len(pop))).all()
    assert 0<=query_owner<len(pop) and query_owner in baseline and units in [128,256]
    total=int(pop[baseline].sum());remaining=total-int(pop[query_owner])
    before=canonical_utility(baseline,scores)
    candidates=np.flatnonzero((scores>0)&(pop<=remaining)&(np.arange(len(pop))!=query_owner))
    if remaining:
        chosen,work=rounded_knapsack(pop[candidates],scores[candidates],remaining,units,7)
        proposed=np.r_[int(query_owner),candidates[chosen]].astype(np.int32)
    else:
        proposed=np.array([query_owner],np.int32)
        work=dict(rounded_cost=0,candidate_owner_count=0,reachable_final_states=1,dp_proposal_states=0,dp_value=0.)
    after=canonical_utility(proposed,scores);retained=after<=before
    selected=np.asarray(baseline if retained else proposed,np.int32)
    final=canonical_utility(selected,scores)
    assert len(np.unique(selected))==len(selected)<=8 and query_owner in selected
    assert int(pop[selected].sum())<=total and final>=before
    stats=dict(baseline_utility=before,proposed_utility=after,selected_utility=final,
        original_payload_budget=total,rounded_capacity=units,proposed_rounded_cost=work['rounded_cost'],
        candidate_owner_count=work['candidate_owner_count'],reachable_final_states=work['reachable_final_states'],
        dp_proposal_states=work['dp_proposal_states'],baseline_retained=retained,original_leaf_count=len(baseline))
    return selected,stats


def select(anchors,query_owner,populations,training_populations,transition,spreads,policy):
    assert policy in POLICIES
    if policy['kind']!='budget':
        arm='bulk12_replay' if policy['kind']=='baseline' else 'local_boundary025' if policy['alpha']==.25 else 'local_boundary050'
        old=next(p for p in local.POLICIES if p['arm']==arm)
        chosen,scores=local.select(anchors,query_owner,populations,training_populations,transition,spreads,old)
        return chosen,scores,None
    anchors=np.asarray(anchors);pop=np.asarray(populations)
    baseline,_=mark(anchors,query_owner,pop,12,8)
    p=np.bincount(anchors,minlength=len(pop)).astype(np.float64)/15
    spread=np.asarray(spreads['boundary']);assert spread.shape==p.shape and (spread>=0).all() and np.isfinite(spread).all()
    np.testing.assert_allclose(spread.sum(),1.,rtol=0,atol=4e-15)
    scores=(1-policy['alpha'])*p+policy['alpha']*spread
    chosen,stats=allocate(scores,pop,query_owner,baseline,policy['units'])
    return chosen,scores,stats


def route(tree,anchors,query_owner,training_populations,transition,spreads,price):
    result={};solver={};pop=tree['populations']
    for policy in POLICIES:
        selected,scores,stats=select(anchors,query_owner,pop,training_populations,transition,spreads,policy)
        cover=exact_cover(tree,selected);loaded=covered_leaves(tree,cover)
        np.testing.assert_array_equal(loaded,np.sort(selected))
        mass=int(np.isin(anchors,selected).sum());payload=int(pop[selected].sum())
        assert query_owner in loaded and payload==int(tree['counts'][cover].sum())
        result[policy['arm']]=dict(marked_leaves=selected,loaded_leaves=loaded,window_nodes=cover,
            marked_anchor_count=mass,covered_anchor_count=mass,loaded_references=payload,
            marked_reference_count=payload,extra_reference_count=0,request_count=len(cover),
            cost_proxy=payload+price*len(cover),target_met=mass>=12,overfetch_fallback=False,
            selected_score_mass=float(scores[selected].sum()))
        if stats is not None:solver[policy['arm']]=stats
    return result,solver
