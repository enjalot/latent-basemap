"""R46: count-dependent shrinkage of each source-anchor cell distribution."""
import numpy as np
from . import priced_fine_routing_core as parent
from . import balanced_anchor_routing_core as histparent

bulk=parent.bulk
prepare=parent.prepare
source_context=parent.source_context
anchor_histograms=histparent.anchor_histograms
CONTEXT_FIELDS=parent.CONTEXT_FIELDS
POLICIES=[dict(arm='bulk12_replay',kind='control',tau=0.),dict(arm='mixed050_replay',kind='control',tau=0.),
    dict(arm='priced_fine075_replay',kind='control',tau=0.)]
POLICIES += [dict(arm=f'posterior_tau{tau}',kind='anchor_pseudocount',tau=float(tau)) for tau in [1,2,4,8]]
POLICIES.append(dict(arm='mean_weight_tau2',kind='mean_weight_control',tau=2.))
ARMS=[p['arm'] for p in POLICIES]
TARGETS={a:12 for a in ARMS}
SOLVER_FIELDS=parent.SOLVER_FIELDS+['mean_anchor_data_weight','minimum_anchor_data_weight','maximum_anchor_data_weight']


def shrink(hist,degrees,anchor_owners,cell_owner,populations,tau):
    hist=np.asarray(hist,np.float64);degrees=np.asarray(degrees);anchors=np.asarray(anchor_owners)
    owner=np.asarray(cell_owner);pop=np.asarray(populations)
    assert tau in [1.,2.,4.,8.] and hist.shape==(15,len(pop))
    assert degrees.shape==anchors.shape==(15,) and degrees.dtype.kind in 'iu' and (degrees>=0).all()
    assert anchors.dtype.kind in 'iu' and owner.shape==pop.shape and owner.dtype.kind in 'iu'
    assert pop.dtype.kind in 'iu' and (pop>0).all() and (owner>=0).all() and np.isin(anchors,owner).all()
    assert np.isfinite(hist).all() and (hist>=0).all()
    np.testing.assert_allclose(hist.sum(1),1.,rtol=0,atol=2e-14)
    data_weight=degrees.astype(np.float64)/(degrees+tau)
    original_pop=np.bincount(owner,weights=pop)
    prior_weight=np.bincount(anchors,weights=(1-data_weight)/15,minlength=len(original_pop))
    scores=np.sum(hist*(data_weight/15)[:,None],axis=0)+prior_weight[owner]*(pop/original_pop[owner])
    np.testing.assert_allclose(scores.sum(),1.,rtol=0,atol=2e-14)
    return scores,data_weight


def route(fine,coarse,prepared_fine,prepared_coarse,anchor_owners,query_owner,controls,p,h,coarse_p,coarse_h,hist,degrees,price):
    pop=fine['populations'];owner=fine['cell_owner'];tree=fine['tree']
    result={a:{k:np.asarray(v).copy() if isinstance(v,np.ndarray) else v for k,v in controls[a].items()} for a in ARMS[:3]}
    base=result['bulk12_replay']['loaded_leaves'];incumbent=result['priced_fine075_replay']['loaded_leaves']
    np.testing.assert_allclose(hist.mean(0),h,rtol=0,atol=2e-14)
    solver={}
    for policy in POLICIES[3:]:
        arm=policy['arm'];scores,weight=shrink(hist,degrees,anchor_owners,owner,pop,policy['tau'])
        if policy['kind']=='mean_weight_control':
            alpha=float(weight.mean());scores=(1-alpha)*p+alpha*h
        selected,work=parent.allocate(prepared_fine,scores,pop,owner,query_owner,base,incumbent)
        work.update(mean_anchor_data_weight=float(weight.mean()),minimum_anchor_data_weight=float(weight.min()),maximum_anchor_data_weight=float(weight.max()))
        cover=bulk.exact_cover(tree,selected);loaded=bulk.covered_leaves(tree,cover)
        np.testing.assert_array_equal(loaded,np.sort(selected));assert len(cover)<=8
        fully=np.array([o for o in np.unique(owner[loaded]) if np.isin(np.flatnonzero(owner==o),loaded).all()],np.int32)
        count=int(np.isin(anchor_owners,fully).sum());payload=int(pop[loaded].sum())
        assert query_owner in fully and payload==int(tree['counts'][cover].sum())<=int(pop[base].sum())
        result[arm]=dict(marked_leaves=selected,loaded_leaves=loaded,window_nodes=cover,
            marked_anchor_count=count,covered_anchor_count=count,loaded_references=payload,
            marked_reference_count=payload,extra_reference_count=0,request_count=len(cover),
            cost_proxy=payload+price*len(cover),target_met=count>=12,overfetch_fallback=False,
            selected_score_mass=float(scores[selected].sum()),complete_original_owner_count=len(fully),
            touched_original_owner_count=len(np.unique(owner[loaded])))
        solver[arm]=work
    return result,solver
