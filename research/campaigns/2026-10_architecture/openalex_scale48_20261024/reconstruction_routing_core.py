"""Convex source reconstruction weights for fixed-cell incidence routing."""
import numpy as np
from . import hierarchical_backoff_core as old
from .queue_phase_v11 import injected

parent=old.parent
bulk=old.bulk
prepare=old.prepare
source_context=old.source_context
anchor_histograms=old.anchor_histograms
prediction_metrics=old.prediction_metrics
CONTEXT_FIELDS=old.CONTEXT_FIELDS
POLICIES=[dict(arm=a,kind='exact_control') for a in old.ARMS[:4]]+[
    dict(arm='convex_lle_ridge001',kind='convex_reconstruction',ridge=.01),
    dict(arm='convex_lle_ridge010',kind='convex_reconstruction',ridge=.1),
    dict(arm='distance_kernel',kind='source_distance_control')]
ARMS=[p['arm'] for p in POLICIES]
PREDICTION_ARMS=ARMS[2:]
WEIGHT_ARMS=ARMS[4:]
TARGETS={a:12 for a in ARMS}
DIAGNOSTIC_FIELDS=['anchor_weight_entropy','effective_anchors','maximum_anchor_weight','positive_anchor_weights',
    'normalized_source_residual','regularized_source_objective','qp_iterations','qp_kkt_error','zero_gram_fallback']
SOLVER_FIELDS=parent.SOLVER_FIELDS+DIAGNOSTIC_FIELDS


def validate_gram(gram):
    g=np.asarray(gram,np.float64)
    assert g.ndim==2 and g.shape[0]==g.shape[1] and len(g)>0 and np.isfinite(g).all()
    np.testing.assert_allclose(g,g.T,rtol=0,atol=2e-13*max(1.,float(np.max(np.abs(g)))))
    assert np.linalg.eigvalsh(g).min()>=-2e-12*max(1.,float(np.trace(g)))
    trace=float(np.trace(g));assert trace>=0
    if trace==0:assert np.max(np.abs(g))==0
    return g,trace


def simplex_quadratic(gram,ridge):
    g,trace=validate_gram(gram);assert ridge in [.01,.1];k=len(g);u=np.full(k,1/k)
    if trace==0:return u,dict(iterations=0,kkt_error=0.,normalized_residual=0.,objective=ridge/k,zero_gram=True)
    h=g/trace+ridge*np.eye(k);w=u.copy();active=np.ones(k,bool);tolerance=2e-12
    for iteration in range(1,513):
        indices=np.flatnonzero(active);solution=np.linalg.solve(h[np.ix_(indices,indices)],np.ones(len(indices)))
        assert solution.sum()>0;z=np.zeros(k);z[indices]=solution/solution.sum()
        negative=active&(z<-tolerance)
        if negative.any():
            alpha=float(np.min(w[negative]/(w[negative]-z[negative])))
            assert -tolerance<=alpha<=1+tolerance
            w+=np.clip(alpha,0.,1.)*(z-w);drop=active&(w<=tolerance)
            assert drop.any();w[drop]=0.;active[drop]=False;w/=w.sum()
            continue
        w=np.maximum(z,0.);w/=w.sum();gradient=h@w;positive=w>tolerance
        multiplier=float(np.mean(gradient[positive]));reduced=gradient-multiplier
        if (~active).any() and reduced[~active].min()<-tolerance:
            candidate=np.flatnonzero(~active)[np.argmin(reduced[~active])];active[candidate]=True;continue
        error=max(float(np.max(np.abs(reduced[positive]))),float(max(0.,-reduced[~positive].min())) if (~positive).any() else 0.,abs(float(w.sum())-1.))
        assert error<=2e-10 and (w>=0).all()
        objective=float(w@h@w);assert objective<=float(u@h@u)+2e-12
        return w,dict(iterations=iteration,kkt_error=error,normalized_residual=float(w@(g/trace)@w),objective=objective,zero_gram=False)
    raise AssertionError('Convex source reconstruction exceeded its frozen512-iteration limit.')


def weight_summary(w,detail):
    positive=w>0
    return dict(anchor_weight_entropy=float(-(w[positive]*np.log(w[positive])).sum()),
        effective_anchors=float(1/(w@w)),maximum_anchor_weight=float(w.max()),positive_anchor_weights=float(positive.sum()),
        normalized_source_residual=detail['normalized_residual'],regularized_source_objective=detail['objective'],
        qp_iterations=float(detail['iterations']),qp_kkt_error=detail['kkt_error'],zero_gram_fallback=float(detail['zero_gram']))


def source_weights(gram):
    g,trace=validate_gram(gram);assert g.shape==(15,15);weights=[];details=[]
    for ridge in [.01,.1]:
        w,d=simplex_quadratic(g,ridge);weights.append(w);details.append(weight_summary(w,d))
    distance=np.diag(g);temperature=max(float(np.median(distance)-distance.min()),1e-12)
    w=np.exp(-(distance-distance.min())/temperature);w/=w.sum()
    residual=float(w@(g/trace)@w) if trace else 0.
    weights.append(w);details.append(weight_summary(w,dict(iterations=0,kkt_error=0.,normalized_residual=residual,
        objective=residual,zero_gram=trace==0)))
    return np.asarray(weights),np.asarray([[d[k] for k in DIAGNOSTIC_FIELDS] for d in details])


def distributions(fine,hist,degrees,anchor_owners,p,h,query_owner=None,weight_state=None):
    assert weight_state is not None
    weights,detail=weight_state
    weights=np.asarray(weights,np.float64);detail=np.asarray(detail,np.float64)
    assert weights.shape==(3,15) and detail.shape==(3,len(DIAGNOSTIC_FIELDS))
    assert np.isfinite(weights).all() and (weights>=0).all() and np.isfinite(detail).all()
    np.testing.assert_allclose(weights.sum(1),1.,rtol=0,atol=2e-14)
    hist=np.asarray(hist,np.float64);degrees=np.asarray(degrees,np.int64);anchors=np.asarray(anchor_owners,np.int64)
    owner=fine['cell_owner'];pop=fine['populations'];original_pop=np.bincount(owner,weights=pop)
    flat,_=old.old.shrink(hist,degrees,anchors,owner,pop,2.)
    np.testing.assert_allclose(hist.mean(0),h,rtol=0,atol=2e-14)
    prior=(owner[None,:]==anchors[:,None])*(pop[None,:]/original_pop[anchors,None])
    predictions=(hist*degrees[:,None]+2*prior)/(degrees[:,None]+2)
    np.testing.assert_allclose(predictions.sum(1),1.,rtol=0,atol=3e-14)
    result=dict(priced_fine075_replay=.25*p+.75*h,posterior_tau2_replay=flat)
    diagnostics=dict(posterior_tau2_replay={k:0. for k in DIAGNOSTIC_FIELDS})
    for j,arm in enumerate(WEIGHT_ARMS):
        result[arm]=flat.copy() if np.array_equal(weights[j],np.full(15,1/15)) else weights[j]@predictions
        diagnostics[arm]=dict(zip(DIAGNOSTIC_FIELDS,detail[j].tolist()))
    for value in result.values():
        assert np.isfinite(value).all() and (value>=0).all();np.testing.assert_allclose(value.sum(),1.,rtol=0,atol=3e-14)
    return result,diagnostics


def route(fine,coarse,prepared_fine,prepared_coarse,anchor_owners,query_owner,controls,p,h,coarse_p,coarse_h,hist,degrees,price,*,weight_state):
    def predict(fine,hist,degrees,anchor_owners,p,h):
        return distributions(fine,hist,degrees,anchor_owners,p,h,query_owner,weight_state)
    f=injected(old.route,ARMS=ARMS,distributions=predict)
    return f(fine,coarse,prepared_fine,prepared_coarse,anchor_owners,query_owner,controls,p,h,coarse_p,coarse_h,hist,degrees,price)
