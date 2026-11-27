"""R42: select fixed owner subtrees under payload and request constraints."""
import numpy as np
from . import anchor_quadrant_routing_core as parent
from . import bulk_window_core as bulk

POLICIES=[dict(arm='bulk12_replay',kind='control',alpha=0.,units=0),
    dict(arm='anchor_quadrant025_replay',kind='control',alpha=.25,units=0),
    dict(arm='anchor_quadrant050_replay',kind='control',alpha=.5,units=0),
    dict(arm='grouped_flat050_u256',kind='flat',alpha=.5,units=256),
    dict(arm='mixed025_u256',kind='mixed',alpha=.25,units=256),
    dict(arm='mixed050_u256',kind='mixed',alpha=.5,units=256),
    dict(arm='mixed050_u128',kind='mixed',alpha=.5,units=128)]
ARMS=[p['arm'] for p in POLICIES]
TARGETS={a:12 for a in ARMS}
CONTEXT_FIELDS=parent.CONTEXT_FIELDS
SOLVER_FIELDS=['incumbent_utility','proposed_utility','selected_utility','original_payload_budget',
    'rounded_capacity','proposed_rounded_cost','proposed_optional_requests','candidate_owner_count',
    'feasible_subset_options','retained_subset_options','reachable_final_states','dp_proposal_states','incumbent_retained']
source_context=parent.source_context


def prepare(refined):
    tree=refined['tree'];owner=refined['cell_owner'];pop=refined['populations'];result=[]
    for original,node_id in enumerate(refined['original_owner_nodes']):
        cells=np.flatnonzero(owner==original);assert 1<=len(cells)<=4
        bit={int(cell):1<<j for j,cell in enumerate(cells)};subtree={}
        def visit(node):
            leaf=tree['nodes'][node].get('leaf_owner')
            if leaf is not None:value=bit[int(leaf)]
            else:
                value=0
                for child in tree['nodes'][node]['children']:value|=visit(child)
            subtree[node]=value;return value
        assert visit(int(node_id))==(1<<len(cells))-1
        options=[]
        for mask in range(1,1<<len(cells)):
            selected=cells[[bool(mask>>j&1) for j in range(len(cells))]]
            def count(node):
                found=mask&subtree[node]
                if found==0:return 0
                if found==subtree[node]:return 1
                return sum(count(child) for child in tree['nodes'][node]['children'])
            options.append(dict(mask=mask,cells=selected,population=int(pop[selected].sum()),requests=count(int(node_id))))
        result.append(options)
    return result


def options_for_owner(options,scores,budget,units,kind):
    assert budget>0 and budget<=10**12 and units in [128,256] and kind in ['mixed','flat']
    available=[]
    for option in options:
        population=option['population']
        if population>budget:continue
        utility=parent.budget.canonical_utility(option['cells'],scores)
        if utility<=0:continue
        requests=option['requests'] if kind=='mixed' else len(option['cells'])
        if requests>7:continue
        available.append(dict(option,cost=(population*units+budget-1)//budget,utility=utility,charged_requests=requests))
    retained=[]
    for i,a in enumerate(available):
        dominated=False
        for j,b in enumerate(available):
            if i==j:continue
            no_worse=b['cost']<=a['cost'] and b['charged_requests']<=a['charged_requests'] and b['utility']>=a['utility']
            strict=b['cost']<a['cost'] or b['charged_requests']<a['charged_requests'] or b['utility']>a['utility'] or b['mask']<a['mask']
            if no_worse and strict:dominated=True;break
        if not dominated:retained.append(a)
    return retained,len(available)


def choose_groups(groups,units):
    assert units in [128,256]
    states=np.full((8,units+1),-np.inf);states[0,0]=0.;history=[];proposals=0
    for options in groups:
        current=states.copy();take=np.zeros(states.shape,np.int16)
        for choice,option in enumerate(options,1):
            cost=option['cost'];requests=option['charged_requests'];utility=option['utility']
            assert 1<=cost<=units and 1<=requests<=7 and np.isfinite(utility) and utility>0
            proposed=states[:8-requests,:units+1-cost]+utility
            view=current[requests:,cost:];better=proposed>view
            proposals+=int(np.isfinite(proposed).sum())
            view[better]=proposed[better];take[requests:,cost:][better]=choice
        history.append(take);states=current
    requests,cost=np.unravel_index(int(np.argmax(states)),states.shape)
    count=int(requests);capacity=int(cost);choices=[]
    for index in range(len(groups)-1,-1,-1):
        choice=int(history[index][count,capacity])
        if choice:
            option=groups[index][choice-1];choices.append((index,choice-1))
            count-=option['charged_requests'];capacity-=option['cost']
    assert count==capacity==0
    choices=choices[::-1]
    assert sum(groups[i][j]['cost'] for i,j in choices)==cost<=units
    assert sum(groups[i][j]['charged_requests'] for i,j in choices)==requests<=7
    return choices,dict(rounded_cost=int(cost),optional_requests=int(requests),
        reachable_final_states=int(np.isfinite(states).sum()),dp_proposal_states=proposals,
        dp_value=float(states[requests,cost]))


def allocate(prepared,scores,populations,cell_owner,query_owner,baseline,incumbent,units,kind):
    scores=np.asarray(scores);pop=np.asarray(populations);owner=np.asarray(cell_owner)
    base=np.asarray(baseline);incumbent=np.asarray(incumbent)
    assert scores.shape==pop.shape==owner.shape and scores.ndim==1 and pop.dtype.kind in 'iu'
    assert np.isfinite(scores).all() and (scores>=0).all() and (pop>0).all()
    assert units in [128,256] and kind in ['mixed','flat'] and 0<=query_owner<len(prepared)
    for selection in [base,incumbent]:
        assert selection.ndim==1 and selection.dtype.kind in 'iu' and len(np.unique(selection))==len(selection)
        assert ((selection>=0)&(selection<len(pop))).all()
    mandatory=np.flatnonzero(owner==query_owner);assert len(mandatory)>0
    assert np.isin(mandatory,base).all() and np.isin(mandatory,incumbent).all()
    total=int(pop[base].sum());remaining=total-int(pop[mandatory].sum())
    assert int(pop[incumbent].sum())<=total
    before=parent.budget.canonical_utility(incumbent,scores);groups=[];feasible=retained=0
    if remaining:
        for original,options in enumerate(prepared):
            if original==query_owner:continue
            options,number=options_for_owner(options,scores,remaining,units,kind)
            feasible+=number;retained+=len(options)
            if options:groups.append(options)
    chosen,work=choose_groups(groups,units)
    proposed=np.concatenate([mandatory,*[groups[i][j]['cells'] for i,j in chosen]]).astype(np.int32)
    assert len(np.unique(proposed))==len(proposed) and int(pop[proposed].sum())<=total
    after=parent.budget.canonical_utility(proposed,scores);keep=after<=before
    selected=np.asarray(incumbent if keep else proposed,np.int32)
    final=parent.budget.canonical_utility(selected,scores)
    assert final>=before and int(pop[selected].sum())<=total
    stats=dict(incumbent_utility=before,proposed_utility=after,selected_utility=final,
        original_payload_budget=total,rounded_capacity=units,proposed_rounded_cost=work['rounded_cost'],
        proposed_optional_requests=work['optional_requests'],candidate_owner_count=len(groups),
        feasible_subset_options=feasible,retained_subset_options=retained,
        reachable_final_states=work['reachable_final_states'],dp_proposal_states=work['dp_proposal_states'],incumbent_retained=keep)
    return selected,stats


def route(refined,prepared,anchor_owners,query_owner,controls,p,h,price):
    tree=refined['tree'];pop=refined['populations'];owner=refined['cell_owner'];result={};solver={}
    base=controls['bulk12_replay']['loaded_leaves']
    for policy in POLICIES:
        arm=policy['arm']
        if policy['kind']=='control':
            result[arm]={k:np.asarray(v).copy() if isinstance(v,np.ndarray) else v for k,v in controls[arm].items()}
            continue
        scores=(1-policy['alpha'])*p+policy['alpha']*h
        incumbent=controls['anchor_quadrant025_replay' if policy['alpha']==.25 else 'anchor_quadrant050_replay']['loaded_leaves']
        selected,work=allocate(prepared,scores,pop,owner,query_owner,base,incumbent,policy['units'],policy['kind'])
        cover=bulk.exact_cover(tree,selected);loaded=bulk.covered_leaves(tree,cover)
        np.testing.assert_array_equal(loaded,np.sort(selected))
        fully=np.array([o for o in np.unique(owner[loaded]) if np.isin(np.flatnonzero(owner==o),loaded).all()],np.int32)
        mass=int(np.isin(anchor_owners,fully).sum());payload=int(pop[loaded].sum())
        assert query_owner in fully and payload==int(tree['counts'][cover].sum()) and len(cover)<=8
        result[arm]=dict(marked_leaves=selected,loaded_leaves=loaded,window_nodes=cover,
            marked_anchor_count=mass,covered_anchor_count=mass,loaded_references=payload,
            marked_reference_count=payload,extra_reference_count=0,request_count=len(cover),
            cost_proxy=payload+price*len(cover),target_met=mass>=12,overfetch_fallback=False,
            selected_score_mass=float(scores[selected].sum()),complete_original_owner_count=len(fully),
            touched_original_owner_count=len(np.unique(owner[loaded])))
        solver[arm]=work
    return result,solver
