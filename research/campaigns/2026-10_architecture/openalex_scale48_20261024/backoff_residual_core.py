"""Descriptive decomposition of prediction loss around a mandatory owner."""
import numpy as np

FIELDS=['full_Brier','inside_owner_Brier_contribution','outside_owner_Brier_contribution',
    'collapsed_owner_Brier','binary_outside_Brier','conditional_outside_Brier','conditional_outside_cross_entropy',
    'true_outside_mass','predicted_outside_mass','unsupported_outside_truth_mass',
    'loaded_outside_truth_mass','loaded_outside_predicted_mass',
    'outside_truth_capture_fraction','outside_prediction_capture_fraction','conditional_outside_defined']


def metrics(p,cells,weights,owners,query_owner,loaded):
    p=np.asarray(p,np.float64);cells=np.asarray(cells,np.int64);w=np.asarray(weights,np.float64)/15
    owners=np.asarray(owners);loaded=np.asarray(loaded,bool)
    assert p.ndim==1 and p.shape==owners.shape==loaded.shape and cells.shape==w.shape
    assert ((cells>=0)&(cells<len(p))).all() and (w>0).all() and (p>=0).all() and np.isfinite(p).all()
    np.testing.assert_allclose([p.sum(),w.sum()],1.,rtol=0,atol=3e-14)
    outside=owners!=query_owner;truth_outside=outside[cells]
    assert loaded[~outside].all()
    po=float(p[outside].sum());qo=float(w[truth_outside].sum())
    cross=float(p[cells[truth_outside]]@w[truth_outside]);square=float(p[outside]@p[outside])
    loss_out=qo+square-2*cross
    loss_in=float(w[~truth_outside].sum()+p[~outside]@p[~outside]-2*p[cells[~truth_outside]]@w[~truth_outside])
    collapsed=1+square+(1-po)**2-2*(cross+(1-po)*(1-qo))
    defined=qo>0 and po>0
    conditional=1+square/po**2-2*cross/(po*qo) if defined else np.nan
    cross_entropy=float(-(w[truth_outside]/qo*np.log(np.maximum(p[cells[truth_outside]]/po,1e-12))).sum()) if defined else np.nan
    loaded_true=float(w[truth_outside&loaded[cells]].sum());loaded_pred=float(p[outside&loaded].sum())
    result=[loss_in+loss_out,loss_in,loss_out,collapsed,2*(po*po-2*po*qo+qo),conditional,cross_entropy,
        qo,po,float(w[truth_outside&(p[cells]==0)].sum()),loaded_true,loaded_pred,
        loaded_true/qo if qo>0 else np.nan,loaded_pred/po if po>0 else np.nan,float(defined)]
    return np.asarray(result,np.float64)


def qualify():
    import math
    rng=np.random.default_rng(50029);checks=0
    for i in range(36):
        n=12;owners=np.arange(n)%3;query_owner=i%3;outside=owners!=query_owner
        p=rng.random(n);p[rng.random(n)<.2]=0
        if i==0:p[outside]=0
        p/=p.sum();cells=rng.integers(0,n,19);w=rng.random(19);w/=w.sum()
        if i==1:cells[:]=np.flatnonzero(~outside)[0]
        loaded=rng.random(n)<.5;loaded[~outside]=True
        got=dict(zip(FIELDS,metrics(p,cells,15*w,owners,query_owner,loaded)))
        for label,mask in [('full_Brier',np.ones(n,bool)),('inside_owner_Brier_contribution',~outside),('outside_owner_Brier_contribution',outside)]:
            literal=math.fsum(float(weight)*math.fsum((float(p[j])-(j==int(c)))**2 for j in np.flatnonzero(mask)) for c,weight in zip(cells,w))
            np.testing.assert_allclose(got[label],literal,rtol=0,atol=2e-15);checks+=1
        probs=np.r_[p[outside],p[~outside].sum()];lookup=np.full(n,len(probs)-1);lookup[outside]=np.arange(outside.sum())
        literal=math.fsum(float(weight)*math.fsum((float(prob)-(j==lookup[c]))**2 for j,prob in enumerate(probs)) for c,weight in zip(cells,w))
        np.testing.assert_allclose(got['collapsed_owner_Brier'],literal,rtol=0,atol=2e-15);checks+=1
        po=p[outside].sum();qo=w[outside[cells]].sum()
        binary=math.fsum(float(weight)*((po-outside[c])**2+(1-po-(not outside[c]))**2) for c,weight in zip(cells,w))
        np.testing.assert_allclose(got['binary_outside_Brier'],binary,rtol=0,atol=2e-15);checks+=1
        if po>0 and qo>0:
            literal=math.fsum(float(weight/qo)*math.fsum((float(p[j]/po)-(j==int(c)))**2 for j in np.flatnonzero(outside)) for c,weight in zip(cells,w) if outside[c])
            np.testing.assert_allclose(got['conditional_outside_Brier'],literal,rtol=0,atol=2e-15);checks+=1
        else:assert np.isnan(got['conditional_outside_Brier']) and got['conditional_outside_defined']==0
        np.testing.assert_allclose(got['loaded_outside_truth_mass'],sum(float(weight) for c,weight in zip(cells,w) if outside[c] and loaded[c]),rtol=0,atol=2e-15)
        assert got['unsupported_outside_truth_mass']<=got['true_outside_mass']+2e-15
        np.testing.assert_allclose(got['full_Brier'],got['inside_owner_Brier_contribution']+got['outside_owner_Brier_contribution'],rtol=0,atol=2e-15)
    return dict(literal_event_expectation_checks=checks,fixtures=36,zero_predicted_or_true_outside_cases_retained=True,
        fractional_duplicate_truth_cells_retained=True,mandatory_owner_asserted=True,exact_loss_decomposition=True)
