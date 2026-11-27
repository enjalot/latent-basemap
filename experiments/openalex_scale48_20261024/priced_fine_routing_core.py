"""R43: fixed finer cells and deterministic resource-priced subtree choices."""
import numpy as np
from numba import njit
from . import anchor_quadrant_routing_core as parent
from . import bulk_window_core as bulk

POLICIES=[dict(arm='bulk12_replay',kind='control',alpha=0.),
    dict(arm='anchor_quadrant050_replay',kind='control',alpha=.5),
    dict(arm='mixed050_replay',kind='control',alpha=.5),
    dict(arm='priced_quadrant050',kind='priced_coarse',alpha=.5),
    dict(arm='priced_fine050',kind='priced_fine',alpha=.5),
    dict(arm='priced_fine075',kind='priced_fine',alpha=.75)]
ARMS=[p['arm'] for p in POLICIES]
TARGETS={a:12 for a in ARMS}
COEFFICIENTS=np.array([0.]+[2.**k for k in range(-8,3)],np.float64)
CONTEXT_FIELDS=parent.CONTEXT_FIELDS
SOLVER_FIELDS=['incumbent_utility','selected_utility','original_payload_budget','remaining_payload',
    'grid_evaluations','feasible_grid_proposals','distinct_feasible_unions','strict_improvements','incumbent_retained']
source_context=parent.source_context
inverted_counts=parent.inverted_counts


def refine(coarse,references):
    fine=parent.refine(coarse['nodes'],references,coarse['reference_cell'],coarse['cell_lower'],coarse['cell_upper'])
    fine['cell_parent']=fine['cell_owner'].copy()
    fine['cell_owner']=coarse['cell_owner'][fine['cell_parent']]
    fine['coarse_cell_nodes']=fine['original_owner_nodes'].copy()
    fine['original_owner_nodes']=coarse['original_owner_nodes'].copy()
    np.testing.assert_array_equal(fine['cell_parent'][fine['reference_cell']],coarse['reference_cell'])
    np.testing.assert_array_equal(fine['cell_owner'][fine['reference_cell']],coarse['cell_owner'][coarse['reference_cell']])
    np.testing.assert_array_equal(np.bincount(fine['cell_parent'],weights=fine['populations']).astype(np.int64),coarse['populations'])
    return fine


def prepare(fine):
    owner=fine['cell_owner'];tree=fine['tree'];groups=len(fine['original_owner_nodes'])
    assert len(np.unique(owner))==groups and np.bincount(owner).max()<=16
    left=np.full((groups,31),-1,np.int32);right=left.copy()
    full=np.zeros((groups,31),np.uint32);population=np.zeros((groups,31),np.int64)
    cell_ids=np.full((groups,16),-1,np.int32);length=np.zeros(groups,np.int32)
    for original,root in enumerate(fine['original_owner_nodes']):
        cells=np.flatnonzero(owner==original);cell_ids[original,:len(cells)]=cells
        bits={int(c):1<<j for j,c in enumerate(cells)};order=[]
        def visit(node):
            children=tree['nodes'][node].get('children',[])
            for child in children:visit(child)
            order.append(node)
        visit(int(root));assert len(order)<=31
        lookup={node:j for j,node in enumerate(order)};length[original]=len(order)
        for j,node in enumerate(order):
            children=tree['nodes'][node].get('children',[])
            if children:
                assert len(children)==2
                a,b=(lookup[c] for c in children);assert a<j and b<j
                left[original,j]=a;right[original,j]=b;full[original,j]=full[original,a]|full[original,b]
            else:full[original,j]=bits[int(tree['nodes'][node]['leaf_owner'])]
            population[original,j]=tree['counts'][node]
        assert int(full[original,len(order)-1])==(1<<len(cells))-1
    return dict(left=left,right=right,full=full,population=population,cell_ids=cell_ids,length=length)


@njit(cache=True,fastmath=False)
def forest_grid(left,right,full,population,cell_ids,length,scores,mandatory,payload_prices,request_prices):
    """Every price pair solves the additive penalized objective on the owner forest."""
    groups=len(length);prices=len(payload_prices)
    utility=np.zeros(full.shape,np.float64)
    for o in range(groups):
        for node in range(length[o]):
            mask=full[o,node];value=0.
            for bit in range(16):
                if mask&(1<<bit):value+=scores[cell_ids[o,bit]]
            utility[o,node]=value
    selected=np.zeros((prices,groups),np.uint32)
    total_payload=np.zeros(prices,np.int64);total_requests=np.zeros(prices,np.int64)
    total_objective=np.zeros(prices,np.float64)
    objectives=np.zeros(31,np.float64);masks=np.zeros(31,np.uint32)
    payload=np.zeros(31,np.int64);requests=np.zeros(31,np.int64)
    for price in range(prices):
        lam=payload_prices[price];mu=request_prices[price]
        for o in range(groups):
            size=length[o]
            if o==mandatory or utility[o,size-1]<=0:continue
            for node in range(size):
                best=0.;chosen=np.uint32(0);loaded=0;count=0
                whole=utility[o,node]-lam*population[o,node]-mu
                if whole>best:
                    best=whole;chosen=full[o,node];loaded=population[o,node];count=1
                a=left[o,node]
                if a>=0:
                    b=right[o,node];split=objectives[a]+objectives[b]
                    if split>best:
                        best=split;chosen=masks[a]|masks[b];loaded=payload[a]+payload[b];count=requests[a]+requests[b]
                objectives[node]=best;masks[node]=chosen;payload[node]=loaded;requests[node]=count
            selected[price,o]=masks[size-1]
            total_payload[price]+=payload[size-1];total_requests[price]+=requests[size-1]
            total_objective[price]+=objectives[size-1]
    return selected,total_payload,total_requests,total_objective


def allocate(prepared,scores,populations,cell_owner,query_owner,baseline,incumbent):
    scores=np.asarray(scores,np.float64);pop=np.asarray(populations);owner=np.asarray(cell_owner)
    base=np.asarray(baseline);incumbent=np.asarray(incumbent)
    assert scores.ndim==1 and scores.shape==pop.shape==owner.shape
    assert np.isfinite(scores).all() and (scores>=0).all() and pop.dtype.kind in 'iu' and (pop>0).all()
    assert 0<=query_owner<len(prepared['length'])
    for selection in [base,incumbent]:
        assert selection.ndim==1 and selection.dtype.kind in 'iu' and len(np.unique(selection))==len(selection)
        assert ((selection>=0)&(selection<len(pop))).all()
    mandatory=np.flatnonzero(owner==query_owner)
    assert np.isin(mandatory,base).all() and np.isin(mandatory,incumbent).all()
    total=int(pop[base].sum());remaining=total-int(pop[mandatory].sum())
    assert int(pop[incumbent].sum())<=total
    before=parent.budget.canonical_utility(incumbent,scores);best=before;selected=incumbent.copy()
    evaluations=feasible_count=distinct=improvements=0
    if remaining:
        mass=parent.budget.canonical_utility(np.flatnonzero(owner!=query_owner),scores)
        lam=np.repeat(COEFFICIENTS,len(COEFFICIENTS))*mass/remaining
        mu=np.tile(COEFFICIENTS,len(COEFFICIENTS))*mass/7
        masks,loads,requests,_=forest_grid(**prepared,scores=scores,mandatory=query_owner,payload_prices=lam,request_prices=mu)
        evaluations=len(lam);feasible=np.flatnonzero((loads<=remaining)&(requests<=7));feasible_count=len(feasible)
        seen=set();bits=np.arange(16)
        for index in feasible:
            key=masks[index].tobytes()
            if key in seen:continue
            seen.add(key);distinct+=1;parts=[mandatory]
            for o in np.flatnonzero(masks[index]):
                cells=prepared['cell_ids'][o,((masks[index,o]>>bits)&1).astype(bool)]
                assert (cells>=0).all();parts.append(cells)
            proposal=np.sort(np.concatenate(parts)).astype(np.int32)
            assert len(np.unique(proposal))==len(proposal) and int(pop[proposal].sum())<=total
            value=parent.budget.canonical_utility(proposal,scores)
            if value>best:best=value;selected=proposal;improvements+=1
    assert best>=before and int(pop[selected].sum())<=total
    return selected,dict(incumbent_utility=before,selected_utility=best,original_payload_budget=total,
        remaining_payload=remaining,grid_evaluations=evaluations,feasible_grid_proposals=feasible_count,
        distinct_feasible_unions=distinct,strict_improvements=improvements,incumbent_retained=improvements==0)


def mapped_control(fine,old):
    out=dict(old)
    for key in ['loaded_leaves','marked_leaves']:
        out[key]=np.flatnonzero(np.isin(fine['cell_parent'],old[key])).astype(np.int32)
    np.testing.assert_array_equal(bulk.exact_cover(fine['tree'],out['loaded_leaves']),old['window_nodes'])
    return out


def route(fine,coarse,prepared_fine,prepared_coarse,anchor_owners,query_owner,controls,p,h,coarse_p,coarse_h,price):
    owner=fine['cell_owner'];pop=fine['populations'];tree=fine['tree']
    result={a:mapped_control(fine,controls[a]) for a in ARMS[:3]};solver={}
    for policy in POLICIES[3:]:
        arm=policy['arm'];alpha=policy['alpha']
        if policy['kind']=='priced_coarse':
            scores=(1-alpha)*coarse_p+alpha*coarse_h
            chosen,work=allocate(prepared_coarse,scores,coarse['populations'],coarse['cell_owner'],query_owner,
                controls['bulk12_replay']['loaded_leaves'],controls['mixed050_replay']['loaded_leaves'])
            mass=float(scores[chosen].sum())
            selected=np.flatnonzero(np.isin(fine['cell_parent'],chosen)).astype(np.int32)
        else:
            scores=(1-alpha)*p+alpha*h
            selected,work=allocate(prepared_fine,scores,pop,owner,query_owner,
                result['bulk12_replay']['loaded_leaves'],result['mixed050_replay']['loaded_leaves'])
            mass=float(scores[selected].sum())
        cover=bulk.exact_cover(tree,selected);loaded=bulk.covered_leaves(tree,cover)
        np.testing.assert_array_equal(loaded,np.sort(selected));assert len(cover)<=8
        fully=np.array([o for o in np.unique(owner[loaded]) if np.isin(np.flatnonzero(owner==o),loaded).all()],np.int32)
        anchor_count=int(np.isin(anchor_owners,fully).sum());payload=int(pop[loaded].sum())
        assert query_owner in fully and payload==int(tree['counts'][cover].sum())
        result[arm]=dict(marked_leaves=selected,loaded_leaves=loaded,window_nodes=cover,
            marked_anchor_count=anchor_count,covered_anchor_count=anchor_count,loaded_references=payload,
            marked_reference_count=payload,extra_reference_count=0,request_count=len(cover),
            cost_proxy=payload+price*len(cover),target_met=anchor_count>=12,overfetch_fallback=False,
            selected_score_mass=mass,complete_original_owner_count=len(fully),touched_original_owner_count=len(np.unique(owner[loaded])))
        solver[arm]=work
    return result,solver
