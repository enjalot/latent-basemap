"""R50: singleton-sensitive interpolation along fixed spatial hierarchy levels."""
import numpy as np
from . import anchor_pseudocount_routing_core as old

parent=old.parent
bulk=parent.bulk
prepare=parent.prepare
source_context=parent.source_context
anchor_histograms=old.anchor_histograms
CONTEXT_FIELDS=parent.CONTEXT_FIELDS
POLICIES=[dict(arm=a,kind='frozen_control') for a in ['bulk12_replay','mixed050_replay','priced_fine075_replay']]
POLICIES += [dict(arm='posterior_tau2_replay',kind='flat_pseudocount',tau=2.),
    dict(arm='singleton_flat',kind='singleton_flat'),dict(arm='singleton_hierarchy',kind='singleton_hierarchy'),
    dict(arm='pseudocount_hierarchy_tau2',kind='pseudocount_hierarchy',tau=2.)]
ARMS=[v['arm'] for v in POLICIES]
TARGETS={a:12 for a in ARMS}
PREDICTION_ARMS=ARMS[2:]
DIAGNOSTIC_FIELDS=['mean_top_data_weight','mean_coarse_conditional_data_weight','mean_fine_conditional_data_weight',
    'mean_singleton_fine_fraction','hierarchical_levels']
SOLVER_FIELDS=parent.SOLVER_FIELDS+DIAGNOSTIC_FIELDS


def counts_from_histogram(hist,degrees):
    hist=np.asarray(hist,np.float64);degrees=np.asarray(degrees)
    assert hist.ndim==2 and hist.shape[0]==15 and degrees.shape==(15,) and degrees.dtype.kind in 'iu'
    assert (degrees>=0).all() and np.isfinite(hist).all() and (hist>=0).all()
    np.testing.assert_allclose(hist.sum(1),1.,rtol=0,atol=2e-14)
    raw=hist*degrees[:,None];counts=np.rint(raw).astype(np.int64)
    assert (counts>=0).all();np.testing.assert_array_equal(counts.sum(1),degrees)
    active=degrees>0
    np.testing.assert_allclose(counts[active]/degrees[active,None],hist[active],rtol=0,atol=2e-14)
    assert not counts[~active].any()
    return counts


def data_weight(total,singletons,kind):
    total=np.asarray(total,np.int64);singletons=np.asarray(singletons,np.int64)
    assert total.shape==singletons.shape and (total>=0).all() and ((singletons>=0)&(singletons<=total)).all()
    assert kind in ['singleton','pseudocount']
    if kind=='pseudocount':return total.astype(np.float64)/(total+2.)
    return np.where(total>0,1.-singletons/np.maximum(total,1),0.)


def hierarchy_distribution(counts,degrees,anchor_owners,cell_owner,cell_parent,populations,kind):
    counts=np.asarray(counts,np.int64);degrees=np.asarray(degrees,np.int64);anchors=np.asarray(anchor_owners,np.int64)
    owner=np.asarray(cell_owner,np.int64);coarse=np.asarray(cell_parent,np.int64);pop=np.asarray(populations,np.int64)
    assert counts.shape==(15,len(pop)) and owner.shape==coarse.shape==pop.shape and anchors.shape==degrees.shape==(15,)
    assert (counts>=0).all() and (pop>0).all() and (owner>=0).all() and (coarse>=0).all()
    np.testing.assert_array_equal(counts.sum(1),degrees)
    no=int(owner.max())+1;nc=int(coarse.max())+1
    assert len(np.unique(owner))==no and len(np.unique(coarse))==nc and ((anchors>=0)&(anchors<no)).all()
    opop=np.bincount(owner,weights=pop);cpop=np.bincount(coarse,weights=pop)
    cowner=np.full(nc,-1,np.int64);cowner[coarse]=owner
    np.testing.assert_array_equal(cowner[coarse],owner)
    assert (cowner>=0).all() and (opop>0).all() and (cpop>0).all()
    scores=np.zeros(len(pop));top_weights=[];coarse_weights=[];fine_weights=[]
    for row in range(15):
        values=counts[row];ocount=np.bincount(owner,weights=values,minlength=no).astype(np.int64)
        ccount=np.bincount(coarse,weights=values,minlength=nc).astype(np.int64)
        top=float(data_weight(degrees[row],np.count_nonzero(ocount==1),kind))
        op=top*ocount/max(int(degrees[row]),1);op[anchors[row]]+=1-top
        osingle=np.bincount(cowner,weights=(ccount==1),minlength=no).astype(np.int64)
        ow=data_weight(ocount,osingle,kind)
        cp=ow[cowner]*ccount/np.maximum(ocount[cowner],1)+(1-ow[cowner])*cpop/opop[cowner]
        csingle=np.bincount(coarse,weights=(values==1),minlength=nc).astype(np.int64)
        cw=data_weight(ccount,csingle,kind)
        fp=cw[coarse]*values/np.maximum(ccount[coarse],1)+(1-cw[coarse])*pop/cpop[coarse]
        prediction=op[owner]*cp[coarse]*fp
        np.testing.assert_allclose(prediction.sum(),1.,rtol=0,atol=3e-14)
        scores+=prediction/15
        top_weights.append(top);coarse_weights.append(float(op@ow));fine_weights.append(float((op[cowner]*cp)@cw))
    np.testing.assert_allclose(scores.sum(),1.,rtol=0,atol=3e-14)
    diagnostics=dict(mean_top_data_weight=float(np.mean(top_weights)),mean_coarse_conditional_data_weight=float(np.mean(coarse_weights)),
        mean_fine_conditional_data_weight=float(np.mean(fine_weights)),mean_singleton_fine_fraction=float(np.mean(np.where(degrees>0,(counts==1).sum(1)/np.maximum(degrees,1),1.))),
        hierarchical_levels=3.)
    return scores,diagnostics


def distributions(fine,hist,degrees,anchor_owners,p,h):
    pop=fine['populations'];owner=fine['cell_owner'];counts=counts_from_histogram(hist,degrees)
    np.testing.assert_allclose(hist.mean(0),h,rtol=0,atol=2e-14)
    scores={'priced_fine075_replay':.25*p+.75*h};diagnostics={}
    rare=np.where(degrees>0,(counts==1).sum(1)/np.maximum(degrees,1),1.)
    for arm in ['posterior_tau2_replay','singleton_flat']:
        if arm=='posterior_tau2_replay':value,weight=old.shrink(hist,degrees,anchor_owners,owner,pop,2.)
        else:
            weight=data_weight(degrees,(counts==1).sum(1),'singleton');opop=np.bincount(owner,weights=pop)
            prior=np.bincount(anchor_owners,weights=(1-weight)/15,minlength=len(opop))
            value=np.sum(hist*(weight/15)[:,None],axis=0)+prior[owner]*(pop/opop[owner])
        scores[arm]=value;diagnostics[arm]=dict(mean_top_data_weight=float(weight.mean()),
            mean_coarse_conditional_data_weight=0.,mean_fine_conditional_data_weight=0.,
            mean_singleton_fine_fraction=float(rare.mean()),hierarchical_levels=0.)
    for arm,kind in [('singleton_hierarchy','singleton'),('pseudocount_hierarchy_tau2','pseudocount')]:
        scores[arm],diagnostics[arm]=hierarchy_distribution(counts,degrees,anchor_owners,owner,fine['cell_parent'],pop,kind)
    for value in scores.values():
        assert np.isfinite(value).all() and (value>=0).all();np.testing.assert_allclose(value.sum(),1.,rtol=0,atol=3e-14)
    return scores,diagnostics


def route(fine,coarse,prepared_fine,prepared_coarse,anchor_owners,query_owner,controls,p,h,coarse_p,coarse_h,hist,degrees,price):
    pop=fine['populations'];owner=fine['cell_owner'];tree=fine['tree']
    result={a:{k:np.asarray(v).copy() if isinstance(v,np.ndarray) else v for k,v in controls[a].items()} for a in ARMS[:3]}
    base=result['bulk12_replay']['loaded_leaves'];incumbent=result['priced_fine075_replay']['loaded_leaves']
    distributions_by_arm,diagnostics=distributions(fine,hist,degrees,anchor_owners,p,h);solver={}
    for arm in ARMS[3:]:
        scores=distributions_by_arm[arm]
        selected,work=parent.allocate(prepared_fine,scores,pop,owner,query_owner,base,incumbent)
        work.update(diagnostics[arm]);cover=bulk.exact_cover(tree,selected);loaded=bulk.covered_leaves(tree,cover)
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


def prediction_metrics(prediction,truth_cells,truth_weights,cell_owner,query_owner):
    prediction=np.asarray(prediction,np.float64);cells=np.asarray(truth_cells,np.int64);weights=np.asarray(truth_weights,np.float64)/15
    assert prediction.ndim==1 and cells.shape==weights.shape and ((cells>=0)&(cells<len(prediction))).all()
    assert np.isfinite(prediction).all() and (prediction>=0).all() and np.isfinite(weights).all() and (weights>0).all()
    np.testing.assert_allclose(prediction.sum(),1.,rtol=0,atol=3e-14);np.testing.assert_allclose(weights.sum(),1.,rtol=0,atol=3e-14)
    positive=prediction>0;true=prediction[cells]
    return dict(expected_categorical_Brier=float(1+prediction@prediction-2*(true@weights)),
        capped_cross_entropy=float(-(weights*np.log(np.maximum(true,1e-12))).sum()),
        zero_predicted_truth_mass=float(weights[true==0].sum()),entropy=float(-(prediction[positive]*np.log(prediction[positive])).sum()),
        predicted_mass_outside_original_owner=float(prediction[np.asarray(cell_owner)!=int(query_owner)].sum()))
