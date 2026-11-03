"""R39: independent query-local training context and complete-tile routing."""
import numpy as np
from . import boundary_diffusion_routing_core as original
from .bulk_window_core import mark, exact_cover, covered_leaves

POLICIES=[dict(arm='bulk12_replay',kind='baseline',alpha=0.),
    dict(arm='boundary025_replay',kind='global_boundary',alpha=.25),
    dict(arm='local_all025',kind='all',alpha=.25),
    dict(arm='local_boundary025',kind='boundary',alpha=.25),
    dict(arm='local_boundary050',kind='boundary',alpha=.5),
    dict(arm='reciprocal_boundary025',kind='reciprocal_boundary',alpha=.25),
    dict(arm='reciprocal_boundary050',kind='reciprocal_boundary',alpha=.5)]
ARMS=[p['arm'] for p in POLICIES]
TARGETS={a:12 for a in ARMS}
CONTEXT_FIELDS=['boundary_pair_fraction','reciprocal_pair_fraction',
    'reciprocal_boundary_pair_fraction','empty_boundary_anchor_fraction',
    'empty_reciprocal_boundary_anchor_fraction','graph_rows_requested','unique_graph_rows_requested']


def nonself(graph, rows):
    graph=np.asarray(graph);rows=np.asarray(rows)
    assert graph.ndim==2 and graph.dtype.kind in 'iu' and graph.shape[1]>=15
    assert rows.ndim==1 and rows.dtype.kind in 'iu' and ((rows>=0)&(rows<len(graph))).all()
    values=graph[rows];assert ((values>=0)&(values<len(graph))).all()
    width=values.shape[1]
    earlier=np.arange(width)[None,:]<np.arange(width)[:,None]
    duplicate=((values[:,:,None]==values[:,None,:])&earlier).any(2)
    eligible=(values!=rows[:,None])&~duplicate
    assert (eligible.sum(1)>=15).all(), 'fewer than15 distinct nonself training neighbors'
    columns=np.argsort(~eligible,axis=1,kind='stable')[:,:15]
    selected=np.take_along_axis(values,columns,axis=1)
    assert (selected!=rows[:,None]).all() and (np.diff(np.sort(selected,axis=1),axis=1)>0).all()
    return selected


def local_context(graph, owners, anchors, leaves):
    owners=np.asarray(owners);anchors=np.asarray(anchors)
    assert owners.shape==(len(graph),) and owners.dtype.kind in 'iu'
    assert anchors.shape==(15,) and anchors.dtype.kind in 'iu' and len(np.unique(anchors))==15
    assert ((anchors>=0)&(anchors<len(owners))).all() and 1<=leaves<=len(owners)
    forward=nonself(graph,anchors);reverse=nonself(graph,forward.ravel()).reshape(15,15,15)
    own=owners[anchors];other=owners[forward]
    assert ((own>=0)&(own<leaves)).all() and ((other>=0)&(other<leaves)).all()
    boundary=other!=own[:,None];reciprocal=(reverse==anchors[:,None,None]).any(2)
    spreads={}
    masks=dict(all=np.ones((15,15),bool),boundary=boundary,reciprocal_boundary=boundary&reciprocal)
    for kind,mask in masks.items():
        hist=np.zeros((15,leaves),np.float64)
        for i in range(15):
            if mask[i].any():hist[i]=np.bincount(other[i,mask[i]],minlength=leaves)/int(mask[i].sum())
            else:hist[i,own[i]]=1.
        spreads[kind]=hist.mean(0)
        np.testing.assert_allclose(spreads[kind].sum(),1.,rtol=0,atol=4e-15)
    stats=dict(boundary_pair_fraction=float(boundary.mean()),reciprocal_pair_fraction=float(reciprocal.mean()),
        reciprocal_boundary_pair_fraction=float((boundary&reciprocal).mean()),
        empty_boundary_anchor_fraction=float((~boundary.any(1)).mean()),
        empty_reciprocal_boundary_anchor_fraction=float((~(boundary&reciprocal).any(1)).mean()),
        graph_rows_requested=240,unique_graph_rows_requested=len(np.unique(np.r_[anchors,forward.ravel()])))
    return spreads,stats


def select(anchors,query_owner,populations,training_populations,transition,spreads,policy):
    assert policy in POLICIES
    if policy['kind'] in ['baseline','global_boundary']:
        return original.select(anchors,query_owner,populations,training_populations,transition,
            original.POLICIES[0 if policy['kind']=='baseline' else 1])
    anchors=np.asarray(anchors);pop=np.asarray(populations);leaves=len(pop)
    assert anchors.shape==(15,) and anchors.dtype.kind in 'iu' and ((anchors>=0)&(anchors<leaves)).all()
    assert 0<=query_owner<leaves and (pop>0).all()
    baseline,_=mark(anchors,query_owner,pop,12,8)
    p=np.bincount(anchors,minlength=leaves).astype(np.float64)/15
    spread=np.asarray(spreads[policy['kind']]);assert spread.shape==(leaves,)
    assert np.isfinite(spread).all() and (spread>=0).all()
    np.testing.assert_allclose(spread.sum(),1.,rtol=0,atol=4e-15)
    scores=(1-policy['alpha'])*p+policy['alpha']*spread
    first=np.full(leaves,15,np.int64)
    for owner in np.unique(anchors):first[owner]=np.flatnonzero(anchors==owner)[0]
    order=np.lexsort((np.arange(leaves),first,pop,-scores))
    chosen=np.asarray([query_owner,*[int(v) for v in order if v!=query_owner][:len(baseline)-1]],np.int32)
    assert len(np.unique(chosen))==len(chosen)==len(baseline)
    return chosen,scores


def route(tree,anchors,query_owner,training_populations,transition,spreads,price):
    result={};pop=tree['populations']
    for policy in POLICIES:
        selected,scores=select(anchors,query_owner,pop,training_populations,transition,spreads,policy)
        cover=exact_cover(tree,selected);loaded=covered_leaves(tree,cover)
        np.testing.assert_array_equal(loaded,np.sort(selected))
        mass=int(np.isin(anchors,selected).sum());payload=int(pop[selected].sum())
        assert query_owner in loaded and payload==int(tree['counts'][cover].sum())
        result[policy['arm']]=dict(marked_leaves=selected,loaded_leaves=loaded,window_nodes=cover,
            marked_anchor_count=mass,covered_anchor_count=mass,loaded_references=payload,
            marked_reference_count=payload,extra_reference_count=0,request_count=len(cover),
            cost_proxy=payload+price*len(cover),target_met=mass>=12,overfetch_fallback=False,
            selected_score_mass=float(scores[selected].sum()))
    return result
