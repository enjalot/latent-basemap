"""Explicit request-count states with a finite payload-price envelope."""
import numpy as np
from numba import njit
from . import priced_fine_routing_core as parent
from . import reconstruction_routing_core as prediction

bulk=parent.bulk
prepare=parent.prepare
source_context=parent.source_context
anchor_histograms=prediction.anchor_histograms
CONTROLS=['bulk12_replay','mixed050_replay','priced_fine075_replay','posterior_tau2_replay','distance_kernel']
POLICIES=[dict(arm='request_cap2_sparse',request_multiplier=2.,price_grid='integer_powers'),
          dict(arm='request_cap2_dense',request_multiplier=2.,price_grid='half_powers'),
          dict(arm='request_cap8_dense',request_multiplier=None,price_grid='half_powers')]
SOURCE_ARMS=[p['arm'] for p in POLICIES]
ARMS=CONTROLS+SOURCE_ARMS
TARGETS={a:12 for a in ARMS}
COEFFICIENTS=np.array([0.]+[2.**(k/2) for k in range(-20,9)],np.float64)
SPARSE_INDICES=np.array([0]+[j+1 for j,k in enumerate(range(-20,9)) if k%2==0],np.int32)
SOLVER_FIELDS=['request_cap','incumbent_utility','selected_utility','original_payload_budget','remaining_payload',
               'price_request_states','feasible_price_request_states','distinct_feasible_unions','incumbent_retained',
               'selected_forest_requests','active_optional_owners']


@njit(cache=True,fastmath=False)
def forest_request_grid(left,right,full,population,cell_ids,length,scores,mandatory,payload_prices):
    """At each payload price, optimize each exact optional request count0..7."""
    groups=len(length);prices=len(payload_prices);cap=7
    utility=np.zeros(full.shape,np.float64);active=np.zeros(groups,np.bool_)
    for o in range(groups):
        if o==mandatory:continue
        for node in range(length[o]):
            value=0.
            for bit in range(16):
                if full[o,node]&(1<<bit):value+=scores[cell_ids[o,bit]]
            utility[o,node]=value
        active[o]=utility[o,length[o]-1]>0
    masks=np.zeros((prices,cap+1,groups),np.uint32)
    loads=np.full((prices,cap+1),-1,np.int64)
    objectives=np.full((prices,cap+1),-np.inf,np.float64)
    for price in range(prices):
        lam=payload_prices[price]
        global_objective=np.full(cap+1,-np.inf);global_objective[0]=0.
        global_payload=np.zeros(cap+1,np.int64)
        choices=np.full((groups,cap+1),-1,np.int32)
        owner_masks=np.zeros((groups,cap+1),np.uint32)
        for o in range(groups):
            if o==mandatory:
                for k in range(cap+1):
                    if np.isfinite(global_objective[k]):choices[o,k]=0
                continue
            local_objective=np.full((31,cap+1),-np.inf)
            local_payload=np.zeros((31,cap+1),np.int64)
            local_mask=np.zeros((31,cap+1),np.uint32)
            for node in range(length[o]):
                local_objective[node,0]=0.
                local_objective[node,1]=utility[o,node]-lam*population[o,node]
                local_payload[node,1]=population[o,node];local_mask[node,1]=full[o,node]
                a=left[o,node]
                if a>=0:
                    b=right[o,node]
                    for ka in range(cap+1):
                        if not np.isfinite(local_objective[a,ka]):continue
                        for kb in range(cap+1-ka):
                            if not np.isfinite(local_objective[b,kb]):continue
                            k=ka+kb;objective=local_objective[a,ka]+local_objective[b,kb]
                            payload=local_payload[a,ka]+local_payload[b,kb];mask=local_mask[a,ka]|local_mask[b,kb]
                            best=local_objective[node,k];old_payload=local_payload[node,k];old_mask=local_mask[node,k]
                            if objective>best or (objective==best and (payload<old_payload or (payload==old_payload and mask<old_mask))):
                                local_objective[node,k]=objective;local_payload[node,k]=payload;local_mask[node,k]=mask
            root=length[o]-1;owner_masks[o]=local_mask[root]
            next_objective=np.full(cap+1,-np.inf);next_payload=np.zeros(cap+1,np.int64)
            for previous in range(cap+1):
                if not np.isfinite(global_objective[previous]):continue
                for added in range(cap+1-previous):
                    if not np.isfinite(local_objective[root,added]):continue
                    k=previous+added;objective=global_objective[previous]+local_objective[root,added]
                    payload=global_payload[previous]+local_payload[root,added]
                    # A fixed owner/previous/added iteration resolves remaining exact ties.
                    if objective>next_objective[k] or (objective==next_objective[k] and payload<next_payload[k]):
                        next_objective[k]=objective;next_payload[k]=payload;choices[o,k]=added
            global_objective=next_objective;global_payload=next_payload
        for k in range(cap+1):
            if not np.isfinite(global_objective[k]):continue
            objectives[price,k]=global_objective[k];loads[price,k]=global_payload[k];remaining=k
            for o in range(groups-1,-1,-1):
                used=choices[o,remaining];assert used>=0
                masks[price,k,o]=owner_masks[o,used];remaining-=used
            assert remaining==0
    return masks,loads,objectives,int(active.sum())


def allocate_all(fine,prepared,scores,query_owner,controls):
    scores=np.asarray(scores,np.float64);pop=np.asarray(fine['populations']);owner=np.asarray(fine['cell_owner']);tree=fine['tree']
    assert scores.ndim==1 and scores.shape==pop.shape==owner.shape and np.isfinite(scores).all() and (scores>=0).all()
    assert pop.dtype.kind in 'iu' and (pop>0).all() and 0<=query_owner<len(prepared['length'])
    mandatory=np.flatnonzero(owner==query_owner).astype(np.int32)
    baseline=controls['bulk12_replay'];base=np.asarray(baseline['loaded_leaves']);total=int(pop[base].sum())
    assert np.isin(mandatory,base).all() and int(baseline['loaded_references'])==total
    remaining=total-int(pop[mandatory].sum());outside=np.flatnonzero(owner!=query_owner)
    mass=parent.parent.budget.canonical_utility(outside,scores)
    prices=COEFFICIENTS*(mass/remaining if remaining else 0.)
    masks,loads,objectives,active=forest_request_grid(**prepared,scores=scores,mandatory=query_owner,payload_prices=prices)
    pool=[];seen={};bits=np.arange(16)
    for price in range(len(prices)):
        for requests in range(8):
            if loads[price,requests]<0 or loads[price,requests]>remaining:continue
            key=masks[price,requests].tobytes()
            if key not in seen:
                parts=[mandatory]
                for o in np.flatnonzero(masks[price,requests]):
                    cells=prepared['cell_ids'][o,((masks[price,requests,o]>>bits)&1).astype(bool)]
                    assert (cells>=0).all();parts.append(cells)
                selected=np.sort(np.concatenate(parts)).astype(np.int32)
                payload=int(pop[selected].sum())
                assert payload==int(pop[mandatory].sum())+loads[price,requests]
                value=parent.parent.budget.canonical_utility(selected,scores)
                seen[key]=(selected,None,payload,value)
            pool.append((price,requests+1,seen[key]))
    incumbent_parts=[mandatory]+[np.asarray(controls[a]['loaded_leaves']) for a in ['distance_kernel','priced_fine075_replay','mixed050_replay','bulk12_replay']]
    incumbents=[]
    for selected in incumbent_parts:
        assert selected.ndim==1 and selected.dtype.kind in 'iu' and len(np.unique(selected))==len(selected)
        assert ((selected>=0)&(selected<len(pop))).all() and np.isin(mandatory,selected).all()
        selected=np.sort(selected).astype(np.int32);cover=bulk.exact_cover(tree,selected);payload=int(pop[selected].sum())
        assert payload<=total and len(cover)<=8
        incumbents.append((selected,cover,payload,parent.parent.budget.canonical_utility(selected,scores)))
    def key(item):
        selected,cover,payload,value=item
        return (-value,len(cover),payload,tuple(map(int,selected)))
    results={};details={};cover_cache={v[0].tobytes():v[1] for v in incumbents}
    for policy in POLICIES:
        cap=min(8,2*int(baseline['request_count'])) if policy['request_multiplier'] else 8
        assert 1<=cap<=8
        eligible_incumbents=[v for v in incumbents if len(v[1])<=cap];best_incumbent=min(eligible_incumbents,key=key)
        sparse=policy['price_grid']=='integer_powers'
        candidates=[(v,k) for j,k,v in pool if k<=cap and (not sparse or j in SPARSE_INDICES)]
        best_value=max([best_incumbent[3],*[v[3] for v,k in candidates]])
        finalists=[best_incumbent] if best_incumbent[3]==best_value else []
        finalist_keys=set()
        for v,k in candidates:
            if v[3]!=best_value:continue
            selected,_,payload,value=v;selection_key=selected.tobytes()
            if selection_key in finalist_keys:continue
            finalist_keys.add(selection_key)
            if selection_key not in cover_cache:cover_cache[selection_key]=bulk.exact_cover(tree,selected)
            cover=cover_cache[selection_key]
            assert len(cover)<=k
            finalists.append((selected,cover,payload,value))
        best=min(finalists,key=key)
        selected,cover,payload,value=best;assert len(cover)<=cap and payload<=total and value>=best_incumbent[3]
        results[policy['arm']]=(selected,cover)
        selected_forest=min([k for v,k in candidates if np.array_equal(v[0],selected)],default=-1)
        details[policy['arm']]=dict(request_cap=cap,incumbent_utility=best_incumbent[3],selected_utility=value,
            original_payload_budget=total,remaining_payload=remaining,price_request_states=(len(SPARSE_INDICES) if sparse else len(prices))*cap,
            feasible_price_request_states=len(candidates),distinct_feasible_unions=len({tuple(v[0]) for v,k in candidates}),
            incumbent_retained=int(np.array_equal(selected,best_incumbent[0])),selected_forest_requests=selected_forest,
            active_optional_owners=active)
    return results,details


def outcome(fine,selected,cover,scores,anchor_owners,query_owner,price):
    owner=fine['cell_owner'];pop=fine['populations'];tree=fine['tree']
    loaded=bulk.covered_leaves(tree,cover);np.testing.assert_array_equal(selected,loaded)
    fully=np.array([o for o in np.unique(owner[loaded]) if np.isin(np.flatnonzero(owner==o),loaded).all()],np.int32)
    count=int(np.isin(anchor_owners,fully).sum());payload=int(pop[loaded].sum())
    assert query_owner in fully and payload==int(tree['counts'][cover].sum())
    return dict(marked_leaves=selected,loaded_leaves=loaded,window_nodes=cover,marked_anchor_count=count,covered_anchor_count=count,
        loaded_references=payload,marked_reference_count=payload,extra_reference_count=0,request_count=len(cover),
        cost_proxy=payload+price*len(cover),target_met=count>=12,overfetch_fallback=False,selected_score_mass=float(scores[selected].sum()),
        complete_original_owner_count=len(fully),touched_original_owner_count=len(np.unique(owner[loaded])))
