"""Source-anchor leave-one-out stacking with unchanged owner marginals."""
import numpy as np
from . import optional_tree_routing_core as old
from .queue_phase_v11 import injected

parent=old.parent
bulk=old.bulk
prepare=old.prepare
source_context=old.source_context
anchor_histograms=old.anchor_histograms
counts_from_histogram=old.counts_from_histogram
prediction_metrics=old.prediction_metrics
CONTEXT_FIELDS=old.CONTEXT_FIELDS
POLICIES=[dict(arm=a,kind='exact_control') for a in old.ARMS[:4]]+[
    dict(arm='optional05_replay',kind='exact_optional_mean_control',alpha=.5),
    dict(arm='stacking_full_brier',kind='leave_one_anchor_out_stacking',loss='full_expected_categorical_Brier',alpha=.5),
    dict(arm='stacking_outside_brier',kind='leave_one_anchor_out_stacking',loss='conditional_outside_expected_categorical_Brier',alpha=.5)]
ARMS=[p['arm'] for p in POLICIES]
PREDICTION_ARMS=ARMS[2:]
DIAGNOSTIC_FIELDS=['optional_mixture_weight','eligible_validation_anchors','flat_validation_Brier',
    'stacked_validation_Brier','validation_Brier_gain','quadratic_curvature','outside_validation']
SOLVER_FIELDS=parent.SOLVER_FIELDS+DIAGNOSTIC_FIELDS


def leave_one_out(values):
    a=np.asarray(values,np.float64)
    assert a.ndim==2 and len(a)>=2 and np.isfinite(a).all() and (a>=0).all()
    np.testing.assert_allclose(a.sum(1),1.,rtol=0,atol=3e-14)
    result=(a.sum(0)[None,:]-a)/(len(a)-1)
    assert (result>=0).all();np.testing.assert_allclose(result.sum(1),1.,rtol=0,atol=3e-14)
    return result


def quadratic_weight(flat,optional,target):
    a,b,t=(np.asarray(v,np.float64) for v in [flat,optional,target])
    assert a.ndim==2 and a.shape==b.shape==t.shape and a.shape[1]>0
    for value in [a,b,t]:
        assert np.isfinite(value).all() and (value>=0).all()
        if len(value):np.testing.assert_allclose(value.sum(1),1.,rtol=0,atol=3e-14)
    if not len(a):return 0.,dict(eligible_validation_anchors=0.,flat_validation_Brier=0.,stacked_validation_Brier=0.,validation_Brier_gain=0.,quadratic_curvature=0.)
    delta=b-a;curvature=float(np.mean(np.sum(delta*delta,axis=1)))
    projection=float(np.mean(np.sum(delta*(t-a),axis=1)))
    weight=float(np.clip(projection/curvature,0.,1.)) if curvature>0 else 0.
    mixed=(1-weight)*a+weight*b
    loss=lambda prediction:float(np.mean(1+np.sum(prediction*prediction,axis=1)-2*np.sum(prediction*t,axis=1)))
    before,after=loss(a),loss(mixed)
    assert after<=before+3e-14 and after<=loss(b)+3e-14
    return weight,dict(eligible_validation_anchors=float(len(a)),flat_validation_Brier=before,
        stacked_validation_Brier=after,validation_Brier_gain=before-after,quadratic_curvature=curvature)


def stack_weight(flat,optional,hist,degrees,cell_owner,query_owner,outside):
    a=leave_one_out(flat);b=leave_one_out(optional);t=np.asarray(hist,np.float64)
    degrees=np.asarray(degrees,np.int64);owner=np.asarray(cell_owner,np.int64)
    assert a.shape==b.shape==t.shape and degrees.shape==(len(a),) and owner.shape==(a.shape[1],)
    assert (degrees>=0).all() and query_owner in owner and isinstance(outside,bool)
    np.testing.assert_allclose(t.sum(1),1.,rtol=0,atol=3e-14)
    active=degrees>0
    if outside:
        mask=owner!=query_owner
        if not mask.any():return 0.,dict(eligible_validation_anchors=0.,flat_validation_Brier=0.,stacked_validation_Brier=0.,validation_Brier_gain=0.,quadratic_curvature=0.,outside_validation=1.)
        a,b,t=a[:,mask],b[:,mask],t[:,mask]
        am,bm,tm=a.sum(1),b.sum(1),t.sum(1)
        np.testing.assert_allclose(am,bm,rtol=0,atol=3e-14)
        active&=(am>0)&(bm>0)&(tm>0)
        a,b,t=a[active]/am[active,None],b[active]/bm[active,None],t[active]/tm[active,None]
    else:a,b,t=a[active],b[active],t[active]
    weight,detail=quadratic_weight(a,b,t)
    return weight,dict(detail,outside_validation=float(outside))


def anchor_predictions(fine,counts,anchor_owners):
    counts=np.asarray(counts,np.int64);anchors=np.asarray(anchor_owners,np.int64)
    assert counts.shape==(15,len(fine['populations'])) and anchors.shape==(15,)
    g=old.geometry(fine,.5);owner=g['owner'];pop=g['pop'];opop=np.bincount(owner,weights=pop)
    flat=np.empty(counts.shape);optional=np.empty(counts.shape)
    for i in range(15):
        prior=np.where(owner==anchors[i],pop/opop[anchors[i]],0.)
        flat[i]=(counts[i]+2*prior)/(counts[i].sum()+2)
        optional[i],_,_=old.anchor_prediction(counts[i],int(anchors[i]),g)
        np.testing.assert_allclose(np.bincount(owner,weights=flat[i]),np.bincount(owner,weights=optional[i]),rtol=0,atol=3e-14)
    return flat,optional


def distributions(fine,hist,degrees,anchor_owners,p,h,query_owner):
    counts=counts_from_histogram(hist,degrees);np.testing.assert_allclose(hist.mean(0),h,rtol=0,atol=2e-14)
    # Preserve the exact established aggregation for both published controls.
    flat,_=old.old.old.shrink(hist,degrees,anchor_owners,fine['cell_owner'],fine['populations'],2.)
    optional,_=old.optional_distribution(counts,anchor_owners,fine,.5)
    anchor_flat,anchor_optional=anchor_predictions(fine,counts,anchor_owners)
    np.testing.assert_allclose(anchor_flat.mean(0),flat,rtol=0,atol=3e-14)
    np.testing.assert_allclose(anchor_optional.mean(0),optional,rtol=0,atol=3e-14)
    result=dict(priced_fine075_replay=.25*p+.75*h,posterior_tau2_replay=flat,optional05_replay=optional)
    empty={k:0. for k in DIAGNOSTIC_FIELDS}
    details=dict(posterior_tau2_replay=empty.copy(),optional05_replay=dict(empty,optional_mixture_weight=1.))
    for arm,outside in [('stacking_full_brier',False),('stacking_outside_brier',True)]:
        weight,detail=stack_weight(anchor_flat,anchor_optional,hist,degrees,fine['cell_owner'],int(query_owner),outside)
        result[arm]=flat.copy() if weight==0 else optional.copy() if weight==1 else (1-weight)*flat+weight*optional
        details[arm]=dict(detail,optional_mixture_weight=weight)
    mass=np.bincount(fine['cell_owner'],weights=flat)
    for arm,value in result.items():
        assert np.isfinite(value).all() and (value>=0).all();np.testing.assert_allclose(value.sum(),1.,rtol=0,atol=3e-14)
        if arm!='priced_fine075_replay':np.testing.assert_allclose(np.bincount(fine['cell_owner'],weights=value),mass,rtol=0,atol=3e-14)
    return result,details


def route(fine,coarse,prepared_fine,prepared_coarse,anchor_owners,query_owner,controls,p,h,coarse_p,coarse_h,hist,degrees,price):
    def predict(fine,hist,degrees,anchor_owners,p,h):return distributions(fine,hist,degrees,anchor_owners,p,h,query_owner)
    f=injected(old.old.route,ARMS=ARMS,distributions=predict)
    return f(fine,coarse,prepared_fine,prepared_coarse,anchor_owners,query_owner,controls,p,h,coarse_p,coarse_h,hist,degrees,price)
