"""Source-mass marking and disjoint fixed-tree covers; no point movement."""
import numpy as np
from .hierarchy_coverage_core import structure

ARMS=['owner_only','bulk08','bulk12','bulk14','bulk12_coalesced','geometric_count12']
TARGETS={'bulk08':8,'bulk12':12,'bulk14':14}


def tree_state(nodes,populations):
    tree=structure(nodes);pop=np.asarray(populations,np.int64)
    assert len(pop)==len(tree['leaf_nodes']) and (pop>0).all()
    counts=np.zeros(len(nodes),np.int64);leaves=np.zeros(len(nodes),np.int64)
    counts[tree['leaf_nodes']]=pop;leaves[tree['leaf_nodes']]=1
    for node in tree['order'][::-1]:
        parent=tree['parent'][node]
        if parent>=0:counts[parent]+=counts[node];leaves[parent]+=leaves[node]
    return dict(tree,nodes=nodes,populations=pop,counts=counts,subtree_leaves=leaves)


def mark(anchor_owners,query_owner,populations,target,cap=8):
    anchors=np.asarray(anchor_owners,np.int64);pop=np.asarray(populations,np.int64)
    assert anchors.shape==(15,) and 0<target<=15 and 1<=cap<=len(pop)
    assert ((anchors>=0)&(anchors<len(pop))).all() and 0<=query_owner<len(pop)
    counts=np.bincount(anchors,minlength=len(pop));assert counts[query_owner]>0
    first={int(owner):int(np.flatnonzero(anchors==owner)[0]) for owner in np.unique(anchors)}
    order=sorted((int(v) for v in np.unique(anchors) if v!=query_owner),
        key=lambda owner:(-int(counts[owner]),int(pop[owner]),first[owner],owner))
    selected=[int(query_owner)];mass=int(counts[query_owner])
    for owner in order:
        if mass>=target or len(selected)>=cap:break
        selected.append(owner);mass+=int(counts[owner])
    return np.asarray(selected,np.int32),mass


def geometric(query,query_owner,lower,upper,populations,count):
    q=np.asarray(query,np.float64);lo=np.asarray(lower,np.float64);hi=np.asarray(upper,np.float64)
    pop=np.asarray(populations,np.int64);assert lo.shape==hi.shape==(len(pop),len(q))
    assert np.isfinite(q).all() and np.isfinite(lo).all() and np.isfinite(hi).all() and (hi>lo).all()
    assert ((q>=lo[query_owner])&(q<hi[query_owner])).all() and 1<=count<=len(pop)
    gap=np.maximum(lo-q,0)+np.maximum(q-hi,0);distance=np.square(gap).sum(axis=1)
    order=np.lexsort((np.arange(len(pop)),pop,distance))
    return np.asarray([query_owner,*[int(v) for v in order if v!=query_owner][:count-1]],np.int32)


def marked_counts(tree,marked):
    marked=np.asarray(marked,np.int64);assert len(marked)>0 and len(np.unique(marked))==len(marked)
    assert ((marked>=0)&(marked<len(tree['leaf_nodes']))).all()
    counts=np.zeros(len(tree['parent']),np.int64);counts[tree['leaf_nodes'][marked]]=1
    for node in tree['order'][::-1]:
        parent=tree['parent'][node]
        if parent>=0:counts[parent]+=counts[node]
    return counts


def exact_cover(tree,marked):
    selected=marked_counts(tree,marked)
    def visit(node):
        if selected[node]==0:return []
        if selected[node]==tree['subtree_leaves'][node]:return [node]
        return [v for child in tree['nodes'][node]['children'] for v in visit(child)]
    return np.asarray(visit(tree['root']),np.int32)


def covered_leaves(tree,cover):
    cover=np.asarray(cover,np.int64);assert len(cover)>0 and len(np.unique(cover))==len(cover)
    assert ((cover>=0)&(cover<len(tree['parent']))).all()
    leaf_tin=tree['tin'][tree['leaf_nodes']]
    membership=(leaf_tin[None,:]>=tree['tin'][cover,None])&(leaf_tin[None,:]<tree['tout'][cover,None])
    assert (membership.sum(0)<=1).all()
    return np.flatnonzero(membership.any(0)).astype(np.int32)


def coalesced_cover(tree,marked,price):
    assert np.isfinite(price) and price>0
    selected=marked_counts(tree,marked);cost=np.zeros(len(selected),np.float64);covers=[None]*len(selected)
    for node in tree['order'][::-1]:
        if selected[node]==0:covers[node]=[];continue
        whole=float(tree['counts'][node])+price
        children=tree['nodes'][node]['children']
        if not children:cost[node]=whole;covers[node]=[int(node)];continue
        child_cost=float(sum(cost[c] for c in children))
        if whole<child_cost:cost[node]=whole;covers[node]=[int(node)]
        else:cost[node]=child_cost;covers[node]=[v for child in children for v in covers[child]]
    proposed=np.asarray(covers[tree['root']],np.int32);loaded=int(tree['counts'][proposed].sum())
    marked_population=int(tree['populations'][marked].sum());fallback=loaded>2*marked_population
    cover=exact_cover(tree,marked) if fallback else proposed
    return cover,dict(unconstrained_cost=float(cost[tree['root']]),unconstrained_loaded_references=loaded,
        unconstrained_node_count=len(proposed),overfetch_fallback=bool(fallback))


def route(tree,anchor_owners,query_owner,query,lower,upper,price):
    pop=tree['populations'];selected={'owner_only':np.asarray([query_owner],np.int32)};masses={}
    for arm,target in TARGETS.items():selected[arm],masses[arm]=mark(anchor_owners,query_owner,pop,target)
    selected['bulk12_coalesced']=selected['bulk12'].copy()
    selected['geometric_count12']=geometric(query,query_owner,lower,upper,pop,len(selected['bulk12']))
    outcomes={}
    for arm in ARMS:
        marked=selected[arm]
        if arm=='bulk12_coalesced':cover,extra=coalesced_cover(tree,marked,price)
        else:cover=exact_cover(tree,marked);extra={}
        covered=covered_leaves(tree,cover)
        assert np.isin(marked,covered).all() and query_owner in covered
        if arm!='bulk12_coalesced':np.testing.assert_array_equal(np.sort(marked),covered)
        target=TARGETS.get(arm,12 if arm=='bulk12_coalesced' else None)
        marked_mass=int(np.isin(anchor_owners,marked).sum());covered_mass=int(np.isin(anchor_owners,covered).sum())
        loaded=int(pop[covered].sum());marked_load=int(pop[marked].sum())
        assert loaded==int(tree['counts'][cover].sum())
        outcomes[arm]=dict(marked_leaves=marked,window_nodes=cover,loaded_leaves=covered,
            marked_anchor_count=marked_mass,covered_anchor_count=covered_mass,target=target,
            target_met=None if target is None else marked_mass>=target,loaded_references=loaded,
            marked_reference_count=marked_load,extra_reference_count=loaded-marked_load,
            request_count=len(cover),cost_proxy=loaded+price*len(cover),**extra)
    return outcomes
