"""R41: fixed spatial quadrants, inverted anchor counts and bounded payloads."""
import copy
import numpy as np
from . import bulk_window_core as bulk
from . import budgeted_tile_routing_core as budget

POLICIES=[dict(arm='bulk12_replay',kind='baseline',alpha=0.),
    dict(arm='local_boundary025_replay',kind='local_control',alpha=.25),
    dict(arm='local_boundary050_replay',kind='local_control',alpha=.5),
    dict(arm='anchor_owner025',kind='owner',alpha=.25),
    dict(arm='anchor_quadrant025',kind='quadrant',alpha=.25),
    dict(arm='anchor_owner050',kind='owner',alpha=.5),
    dict(arm='anchor_quadrant050',kind='quadrant',alpha=.5)]
ARMS=[p['arm'] for p in POLICIES]
TARGETS={a:12 for a in ARMS}
CONTEXT_FIELDS=['zero_degree_anchor_fraction','posting_cells_requested','reference_incidences_requested']
SOLVER_FIELDS=budget.SOLVER_FIELDS


def refine(nodes,references,reference_owner,lower,upper):
    r=np.asarray(references);owners=np.asarray(reference_owner);lo=np.asarray(lower);hi=np.asarray(upper)
    assert r.shape==(len(owners),2) and lo.shape==hi.shape and lo.ndim==2 and lo.shape[1]==2
    assert owners.dtype.kind in 'iu' and ((owners>=0)&(owners<len(lo))).all()
    assert np.isfinite(r).all() and np.isfinite(lo).all() and np.isfinite(hi).all() and (hi>lo).all()
    assert ((r>=lo[owners])&(r<hi[owners])).all()
    mid=(lo+hi)/2
    bits=r>=mid[owners]
    raw=owners.astype(np.int64)*4+bits[:,0]+2*bits[:,1]
    raw_pop=np.bincount(raw,minlength=4*len(lo));raw_ids=np.flatnonzero(raw_pop).astype(np.int32)
    assert len(np.unique(raw_ids//4))==len(lo)
    lookup=np.full(len(raw_pop),-1,np.int32);lookup[raw_ids]=np.arange(len(raw_ids),dtype=np.int32)
    fine_owner=lookup[raw];pop=raw_pop[raw_ids];cell_owner=raw_ids//4;quadrant=raw_ids%4
    cell_lower=lo[cell_owner].copy();cell_upper=hi[cell_owner].copy()
    for axis in range(2):
        right=((quadrant>>axis)&1).astype(bool)
        cell_lower[right,axis]=mid[cell_owner[right],axis]
        cell_upper[~right,axis]=mid[cell_owner[~right],axis]
    old=bulk.structure(nodes);assert len(old['leaf_nodes'])==len(lo)
    refined=copy.deepcopy(nodes)
    for node in refined:node['children']=list(node.get('children',[]))
    original_owner_nodes=old['leaf_nodes'].copy()
    def fill(node_id,cells,depth):
        node=refined[node_id];node['depth']=depth
        if len(cells)==1:
            node.update(leaf_owner=int(cells[0]),children=[])
            node.pop('axis',None);node.pop('threshold',None)
            return
        x=(quadrant[cells]&1);axis=0 if len(np.unique(x))==2 else 1
        side=(quadrant[cells]>>axis)&1
        assert len(np.unique(side))==2
        children=[]
        for value in [0,1]:
            subset=cells[side==value];child=len(refined);children.append(child)
            refined.append(dict(parent=node_id,depth=depth+1,children=[],leaf_owner=None,
                lo=cell_lower[subset].min(0).tolist(),hi=cell_upper[subset].max(0).tolist()))
            fill(child,subset,depth+1)
        node.update(leaf_owner=None,children=children,axis=axis,threshold=float(mid[cell_owner[cells[0]],axis]))
    for owner,node in enumerate(original_owner_nodes):
        fill(int(node),np.flatnonzero(cell_owner==owner),int(old['depth'][node]))
    tree=bulk.tree_state(refined,pop)
    for node,count in zip(refined,tree['counts']):node['population']=int(count)
    np.testing.assert_array_equal(tree['parent'][:len(nodes)],old['parent'])
    assert len(refined)<=8*len(lo)-1 and tree['counts'][tree['root']]==len(r)
    return dict(nodes=refined,tree=tree,reference_cell=fine_owner,populations=pop,
        raw_cell_ids=raw_ids,cell_owner=cell_owner,quadrants=quadrant,
        cell_lower=cell_lower,cell_upper=cell_upper,original_owner_nodes=original_owner_nodes)


def inverted_counts(reference_anchors,reference_cell,support_rows,cell_count):
    anchors=np.asarray(reference_anchors);cells=np.asarray(reference_cell)
    assert anchors.shape==(len(cells),15) and anchors.dtype.kind in 'iu' and cells.dtype.kind in 'iu'
    assert ((anchors>=0)&(anchors<support_rows)).all() and ((cells>=0)&(cells<cell_count)).all()
    assert len(cells)>0 and support_rows>0 and cell_count>0
    codes=np.empty(anchors.size,np.int64)
    for first in range(0,len(cells),65536):
        last=min(first+65536,len(cells))
        codes[first*15:last*15]=(anchors[first:last].astype(np.int64)*cell_count+cells[first:last,None]).ravel()
    codes.sort(kind='quicksort')
    unique,counts=np.unique(codes,return_counts=True)
    source=unique//cell_count;target=(unique%cell_count).astype(np.int32)
    lengths=np.bincount(source,minlength=support_rows)
    offsets=np.r_[0,np.cumsum(lengths,dtype=np.int64)]
    degrees=np.zeros(support_rows,np.int64);np.add.at(degrees,source,counts)
    assert int(counts.sum())==int(degrees.sum())==anchors.size
    assert counts.max()<=np.iinfo(np.int32).max
    return dict(anchor_offsets=offsets,anchor_cells=target,anchor_counts=counts.astype(np.int32),anchor_degrees=degrees)


def source_context(index,anchors,training_owner,cell_owner,populations):
    anchors=np.asarray(anchors);owner=np.asarray(cell_owner);pop=np.asarray(populations)
    offsets=index['anchor_offsets'];cells=index['anchor_cells'];counts=index['anchor_counts'];degrees=index['anchor_degrees']
    assert anchors.shape==(15,) and anchors.dtype.kind in 'iu' and len(np.unique(anchors))==15
    assert ((anchors>=0)&(anchors<len(degrees))).all()
    assert owner.shape==pop.shape and (pop>0).all() and len(degrees)==len(training_owner)
    original_pop=np.bincount(owner,weights=pop).astype(np.int64)
    share=pop/original_pop[owner]
    anchor_owners=training_owner[anchors]
    p=np.bincount(anchor_owners,minlength=len(original_pop))[owner]/15*share
    h=np.zeros(len(owner));empty=postings=incidences=0
    for anchor in anchors:
        a,b=map(int,offsets[anchor:anchor+2]);degree=int(degrees[anchor])
        assert int(counts[a:b].sum())==degree
        postings+=b-a;incidences+=degree
        if degree:
            h[cells[a:b]]+=counts[a:b]/degree/15
        else:
            keep=owner==training_owner[anchor];h[keep]+=share[keep]/15;empty+=1
    for value in [p,h]:
        assert np.isfinite(value).all() and (value>=0).all()
        np.testing.assert_allclose(value.sum(),1.,rtol=0,atol=2e-14)
    return p,h,dict(zero_degree_anchor_fraction=empty/15,posting_cells_requested=postings,
        reference_incidences_requested=incidences)


def allocate_quadrants(scores,populations,cell_owner,query_owner,baseline):
    scores=np.asarray(scores);pop=np.asarray(populations);owner=np.asarray(cell_owner);base=np.asarray(baseline)
    assert scores.shape==pop.shape==owner.shape and scores.ndim==1 and pop.dtype.kind in 'iu'
    assert np.isfinite(scores).all() and (scores>=0).all() and (pop>0).all()
    assert base.ndim==1 and base.dtype.kind in 'iu' and len(np.unique(base))==len(base)
    assert ((base>=0)&(base<len(pop))).all()
    mandatory=np.flatnonzero(owner==query_owner);assert len(mandatory)>0 and np.isin(mandatory,base).all()
    total=int(pop[base].sum());remaining=total-int(pop[mandatory].sum())
    before=budget.canonical_utility(base,scores)
    candidates=np.flatnonzero((scores>0)&(pop<=remaining)&(owner!=query_owner))
    if remaining:
        chosen,work=budget.rounded_knapsack(pop[candidates],scores[candidates],remaining,256,7)
        proposed=np.r_[mandatory,candidates[chosen]].astype(np.int32)
    else:
        proposed=mandatory.astype(np.int32)
        work=dict(rounded_cost=0,candidate_owner_count=0,reachable_final_states=1,dp_proposal_states=0,dp_value=0.)
    after=budget.canonical_utility(proposed,scores);retained=after<=before
    selected=np.asarray(base if retained else proposed,np.int32)
    final=budget.canonical_utility(selected,scores)
    assert len(np.unique(selected))==len(selected) and np.isin(mandatory,selected).all()
    assert int(pop[selected].sum())<=total and final>=before
    if not retained:assert len(selected)<=len(mandatory)+7
    stats=dict(baseline_utility=before,proposed_utility=after,selected_utility=final,
        original_payload_budget=total,rounded_capacity=256,proposed_rounded_cost=work['rounded_cost'],
        candidate_owner_count=work['candidate_owner_count'],reachable_final_states=work['reachable_final_states'],
        dp_proposal_states=work['dp_proposal_states'],baseline_retained=retained,original_leaf_count=len(base))
    return selected,stats


def route(refined,anchor_owners,query_owner,controls,p,h,price):
    tree=refined['tree'];pop=refined['populations'];owner=refined['cell_owner']
    macro_pop=np.bincount(owner,weights=pop).astype(np.int64)
    baseline=np.flatnonzero(np.isin(owner,controls['bulk12_replay']['loaded_leaves']))
    result={};solver={}
    for policy in POLICIES:
        a=policy['arm'];scores=(1-policy['alpha'])*p+policy['alpha']*h
        if policy['kind'] in ['baseline','local_control']:
            old=controls[a];selected=np.flatnonzero(np.isin(owner,old['loaded_leaves']))
            stats=None;selected_mass=old['selected_score_mass']
        elif policy['kind']=='owner':
            coarse=np.bincount(owner,weights=scores,minlength=len(macro_pop))
            chosen,stats=budget.allocate(coarse,macro_pop,query_owner,controls['bulk12_replay']['loaded_leaves'],256)
            selected=np.flatnonzero(np.isin(owner,chosen));selected_mass=float(scores[selected].sum())
        else:
            selected,stats=allocate_quadrants(scores,pop,owner,query_owner,baseline)
            selected_mass=float(scores[selected].sum())
        cover=bulk.exact_cover(tree,selected);loaded=bulk.covered_leaves(tree,cover)
        np.testing.assert_array_equal(loaded,np.sort(selected))
        fully=np.array([o for o in np.unique(owner[loaded]) if np.isin(np.flatnonzero(owner==o),loaded).all()],np.int32)
        mass=int(np.isin(anchor_owners,fully).sum());payload=int(pop[loaded].sum())
        assert query_owner in fully and payload==int(tree['counts'][cover].sum()) and len(cover)<=8
        result[a]=dict(marked_leaves=selected,loaded_leaves=loaded,window_nodes=cover,
            marked_anchor_count=mass,covered_anchor_count=mass,loaded_references=payload,
            marked_reference_count=payload,extra_reference_count=0,request_count=len(cover),
            cost_proxy=payload+price*len(cover),target_met=mass>=12,overfetch_fallback=False,
            selected_score_mass=selected_mass,complete_original_owner_count=len(fully),
            touched_original_owner_count=len(np.unique(owner[loaded])))
        if stats is not None:solver[a]=stats
    return result,solver
