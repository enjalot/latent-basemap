"""Training-owner boundary diffusion and fixed-count complete-tile selection."""
import numpy as np
from .bulk_window_core import mark, exact_cover, covered_leaves

POLICIES=[dict(arm='bulk12_replay',alpha=0.,hops=0),
    dict(arm='boundary025',alpha=.25,hops=1),dict(arm='boundary050',alpha=.5,hops=1),
    dict(arm='boundary025_twohop',alpha=.25,hops=2),dict(arm='popularity025',alpha=.25,hops=0)]
ARMS=[p['arm'] for p in POLICIES]
TARGETS={a:12 for a in ARMS}


def coarse_counts(neighbors,owners,leaves=512,chunk_rows=65536):
    neighbors=np.asarray(neighbors);owners=np.asarray(owners)
    n=len(owners)
    assert owners.ndim==1 and owners.dtype.kind in 'iu'
    assert neighbors.ndim==2 and neighbors.shape[0]==n and neighbors.shape[1]>=15
    assert neighbors.dtype.kind in 'iu' and 1<=leaves<=n and chunk_rows>0
    assert ((owners>=0)&(owners<leaves)).all()
    populations=np.bincount(owners,minlength=leaves)
    assert (populations>0).all()
    counts=np.zeros((leaves,leaves),np.int64)
    for first in range(0,n,chunk_rows):
        stop=min(first+chunk_rows,n);part=neighbors[first:stop]
        assert ((part>=0)&(part<n)).all()
        nonself=part!=np.arange(first,stop)[:,None]
        assert (nonself.sum(1)>=15).all()
        # Stable filtering preserves the recorded nearest-neighbor order.
        cols=np.argsort(~nonself,axis=1,kind='stable')[:,:15]
        selected=np.take_along_axis(part,cols,axis=1)
        assert (np.diff(np.sort(selected,axis=1),axis=1)>0).all()
        flat=owners[first:stop,None].astype(np.int64)*leaves+owners[selected]
        counts+=np.bincount(flat.ravel(),minlength=leaves*leaves).reshape(leaves,leaves)
    np.testing.assert_array_equal(counts.sum(1),15*populations)
    assert counts.sum()==15*n
    return counts,populations


def boundary_operator(counts):
    counts=np.asarray(counts)
    assert counts.ndim==2 and counts.shape[0]==counts.shape[1] and len(counts)>0
    assert counts.dtype.kind in 'iu' and (counts>=0).all()
    boundary=counts.astype(np.float64);np.fill_diagonal(boundary,0.)
    mass=boundary.sum(1);isolated=mass==0
    transition=np.divide(boundary,mass[:,None],out=np.zeros_like(boundary),where=mass[:,None]>0)
    transition[np.flatnonzero(isolated),np.flatnonzero(isolated)]=1.
    np.testing.assert_allclose(transition.sum(1),1.,rtol=0,atol=4e-15)
    assert np.isfinite(transition).all() and (transition>=0).all()
    return transition,isolated


def select(anchors,query_owner,populations,training_populations,transition,policy):
    anchors=np.asarray(anchors);pop=np.asarray(populations);train=np.asarray(training_populations)
    t=np.asarray(transition);leaves=len(pop)
    assert anchors.shape==(15,) and anchors.dtype.kind in 'iu'
    assert ((anchors>=0)&(anchors<leaves)).all() and 0<=query_owner<leaves
    assert pop.shape==train.shape==(leaves,) and (pop>0).all() and (train>0).all()
    assert t.shape==(leaves,leaves) and np.isfinite(t).all() and (t>=0).all()
    assert policy in POLICIES
    baseline,_=mark(anchors,query_owner,pop,12,8)
    counts=np.bincount(anchors,minlength=leaves);p=counts.astype(np.float64)/15
    if policy['arm']=='popularity025':spread=train.astype(np.float64)/train.sum()
    else:
        spread=p.copy()
        for _ in range(policy['hops']):spread=spread@t
    scores=(1-policy['alpha'])*p+policy['alpha']*spread
    np.testing.assert_allclose(scores.sum(),1.,rtol=0,atol=4e-15)
    first=np.full(leaves,15,np.int64)
    for owner in np.unique(anchors):first[owner]=np.flatnonzero(anchors==owner)[0]
    order=np.lexsort((np.arange(leaves),first,pop,-scores))
    selected=np.asarray([query_owner,*[int(v) for v in order if v!=query_owner][:len(baseline)-1]],np.int32)
    assert len(np.unique(selected))==len(selected)==len(baseline)
    if policy['alpha']==0:np.testing.assert_array_equal(selected,baseline)
    return selected,scores


def route(tree,anchors,query_owner,training_populations,transition,price):
    result={};pop=tree['populations']
    for policy in POLICIES:
        selected,scores=select(anchors,query_owner,pop,training_populations,transition,policy)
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
