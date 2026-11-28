"""Feasible source-mass allocation under each incumbent's actual two caps."""
import numpy as np
from experiments.openalex_scale48_20261024 import priced_fine_routing_core as parent
from experiments.openalex_scale48_20261024 import budgeted_tile_routing_core as utility


def cover(tree,selected):
    selected=np.asarray(selected,np.int64)
    assert len(selected)>0 and len(np.unique(selected))==len(selected)
    assert ((selected>=0)&(selected<len(tree['leaf_nodes']))).all()
    nodes=tree['leaf_nodes'][selected];nodes=nodes[np.argsort(tree['tin'][nodes],kind='stable')]
    stack=[];parents=tree['parent']
    for node in nodes:
        stack.append(int(node))
        while len(stack)>=2 and parents[stack[-1]]>=0 and parents[stack[-1]]==parents[stack[-2]]:
            merged=int(parents[stack[-1]]);stack.pop();stack[-1]=merged
    return np.asarray(stack,np.int32)


def allocate(fine,prepared,scores,query_owner,incumbent,payload_cap,request_cap):
    pop=fine['populations'];owner=fine['cell_owner'];tree=fine['tree']
    scores=np.asarray(scores,np.float64);incumbent=np.sort(np.asarray(incumbent,np.int32))
    assert scores.shape==pop.shape and np.isfinite(scores).all() and (scores>=0).all()
    mandatory=np.flatnonzero(owner==query_owner).astype(np.int32)
    assert np.isin(mandatory,incumbent).all() and pop[incumbent].sum()<=payload_cap
    best_cover=cover(tree,incumbent);assert len(best_cover)<=request_cap
    selected=incumbent.copy();before=best=utility.canonical_utility(selected,scores)
    remaining=int(payload_cap-pop[mandatory].sum());evaluated=feasible=distinct=0
    if remaining>0:
        mass=utility.canonical_utility(np.flatnonzero(owner!=query_owner),scores)
        coefficients=parent.COEFFICIENTS
        lam=np.repeat(coefficients,len(coefficients))*mass/remaining
        mu=np.tile(coefficients,len(coefficients))*mass/max(1,request_cap-1)
        masks,loads,forest_requests,_=parent.forest_grid(**prepared,scores=scores,mandatory=query_owner,
            payload_prices=lam,request_prices=mu)
        seen=set();bits=np.arange(16);evaluated=len(lam)
        for index in np.flatnonzero(loads<=remaining):
            key=masks[index].tobytes()
            if key in seen:continue
            seen.add(key);distinct+=1;parts=[mandatory]
            for o in np.flatnonzero(masks[index]):
                cells=prepared['cell_ids'][o,((masks[index,o]>>bits)&1).astype(bool)]
                assert (cells>=0).all();parts.append(cells)
            proposal=np.sort(np.concatenate(parts)).astype(np.int32)
            value=utility.canonical_utility(proposal,scores)
            if value<=best:continue
            proposed_cover=cover(tree,proposal)
            # Count the actual global coalesced cover, including merges across
            # owner boundaries; the forest's conservative count is not the cap.
            if len(proposed_cover)>request_cap:continue
            feasible+=1;selected=proposal;best=value;best_cover=proposed_cover
    assert pop[selected].sum()<=payload_cap and len(best_cover)<=request_cap and best>=before
    assert np.isin(mandatory,selected).all()
    return dict(selected=selected,cover=best_cover,payload=int(pop[selected].sum()),requests=len(best_cover),
        predicted_mass=best,incumbent_predicted_mass=before,price_pairs=evaluated,
        distinct_payload_feasible_proposals=distinct,strict_feasible_improvements=feasible,
        incumbent_retained=bool(np.array_equal(selected,incumbent)))
