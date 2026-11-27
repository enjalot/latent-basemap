"""Finite optional-tree prediction with fixed tau2 owner marginals."""
import numpy as np
from scipy.special import gammaln
from . import hierarchical_backoff_core as old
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
    dict(arm='optional_mean_alpha2',kind='posterior_mean',alpha=2.,stop_probability=.5),
    dict(arm='optional_mean_alpha05',kind='posterior_mean',alpha=.5,stop_probability=.5),
    dict(arm='optional_threshold_alpha2',kind='local_stop_threshold',alpha=2.,stop_probability=.5,threshold=.5)]
ARMS=[p['arm'] for p in POLICIES]
PREDICTION_ARMS=ARMS[2:]
DIAGNOSTIC_FIELDS=['owner_marginal_data_weight','mean_owner_stop_probability','mean_quadrant_stop_probability',
    'mean_fine_resolution_mass','optional_alpha','hard_threshold']
SOLVER_FIELDS=parent.SOLVER_FIELDS+DIAGNOSTIC_FIELDS


def geometry(fine,alpha):
    source=tuple(fine[k] for k in ['populations','cell_owner','cell_parent'])
    cache=fine.setdefault('_optional_geometry',{})
    if alpha in cache and all(x is y for x,y in zip(cache[alpha]['inputs'],source)):return cache[alpha]
    pop=np.asarray(source[0],np.float64);owner=np.asarray(source[1],np.int64);coarse=np.asarray(source[2],np.int64)
    assert alpha>0 and pop.shape==owner.shape==coarse.shape and (pop>0).all() and (owner>=0).all() and (coarse>=0).all()
    no=int(owner.max())+1;nc=int(coarse.max())+1;opop=np.bincount(owner,weights=pop);cpop=np.bincount(coarse,weights=pop)
    assert (opop>0).all() and (cpop>0).all()
    cowner=np.full(nc,-1,np.int64);cowner[coarse]=owner;np.testing.assert_array_equal(cowner[coarse],owner)
    fp=pop/cpop[coarse];cp=cpop/opop[cowner];op=pop/opop[owner]
    af=alpha*fp;ac=alpha*cp
    result=dict(inputs=source,pop=pop,owner=owner,coarse=coarse,cowner=cowner,no=no,nc=nc,
        fine_prior=fp,coarse_prior=cp,owner_prior=op,log_fine_prior=np.log(fp),log_owner_prior=np.log(op),
        af=af,ac=ac,lgaf=gammaln(af),lgac=gammaln(ac),lga=float(gammaln(alpha)),alpha=float(alpha))
    cache[alpha]=result;return result


def anchor_prediction(counts,anchor_owner,g,hard=False):
    c=np.asarray(counts,np.int64);owner=g['owner'];coarse=g['coarse'];cowner=g['cowner'];alpha=g['alpha']
    assert c.shape==owner.shape and (c>=0).all() and 0<=anchor_owner<g['no']
    oc=np.bincount(owner,weights=c,minlength=g['no']);cc=np.bincount(coarse,weights=c,minlength=g['nc'])
    log_half=np.log(.5)
    coarse_stop=np.bincount(coarse,weights=c*g['log_fine_prior'],minlength=g['nc'])
    coarse_split=g['lga']-gammaln(alpha+cc)+np.bincount(coarse,weights=gammaln(g['af']+c)-g['lgaf'],minlength=g['nc'])
    coarse_marginal=np.logaddexp(log_half+coarse_stop,log_half+coarse_split)
    # A centered Dirichlet tree has the same prior predictive for zero or one
    # observation under stopping and splitting. Preserve that exact identity,
    # including the declared >= .5 tie rule in the hard-threshold ablation.
    coarse_marginal[cc<=1]=coarse_stop[cc<=1]
    coarse_stop_probability=np.exp(log_half+coarse_stop-coarse_marginal)
    coarse_stop_probability[cc<=1]=.5
    owner_stop=np.bincount(owner,weights=c*g['log_owner_prior'],minlength=g['no'])
    owner_split=g['lga']-gammaln(alpha+oc)+np.bincount(cowner,
        weights=gammaln(g['ac']+cc)-g['lgac']+coarse_marginal,minlength=g['no'])
    owner_marginal=np.logaddexp(log_half+owner_stop,log_half+owner_split)
    owner_marginal[oc<=1]=owner_stop[oc<=1]
    owner_stop_probability=np.exp(log_half+owner_stop-owner_marginal)
    owner_stop_probability[oc<=1]=.5
    assert np.isfinite(owner_marginal).all() and np.isfinite(coarse_marginal).all()
    # Local thresholding is a deterministic ablation, not global MAP inference.
    cs=(coarse_stop_probability>=.5).astype(float) if hard else coarse_stop_probability
    os=(owner_stop_probability>=.5).astype(float) if hard else owner_stop_probability
    within_coarse=cs[coarse]*g['fine_prior']+(1-cs[coarse])*(c+g['af'])/(cc[coarse]+alpha)
    child_mass=(cc+g['ac'])/(oc[cowner]+alpha)
    within_owner=os[owner]*g['owner_prior']+(1-os[owner])*child_mass[coarse]*within_coarse
    np.testing.assert_allclose(np.bincount(owner,weights=within_owner),1.,rtol=0,atol=3e-14)
    owner_mass=oc.copy();owner_mass[anchor_owner]+=2;owner_mass/=c.sum()+2
    prediction=owner_mass[owner]*within_owner
    np.testing.assert_allclose(np.bincount(owner,weights=prediction),owner_mass,rtol=0,atol=3e-14)
    detail=dict(owner_marginal_data_weight=float(c.sum()/(c.sum()+2)),
        mean_owner_stop_probability=float(owner_mass@owner_stop_probability),
        mean_quadrant_stop_probability=float((owner_mass[cowner]*child_mass)@coarse_stop_probability),
        mean_fine_resolution_mass=float((owner_mass[cowner]*(1-os[cowner])*child_mass)@(1-cs)),
        optional_alpha=alpha,hard_threshold=float(hard))
    return prediction,detail,dict(owner_stop=owner_stop_probability,coarse_stop=coarse_stop_probability,
        owner_log_marginal=owner_marginal,coarse_log_marginal=coarse_marginal,owner_mass=owner_mass)


def optional_distribution(counts,anchor_owners,fine,alpha,hard=False):
    counts=np.asarray(counts,np.int64);anchors=np.asarray(anchor_owners,np.int64)
    assert counts.shape==(15,len(fine['populations'])) and anchors.shape==(15,)
    g=geometry(fine,alpha);p=np.zeros(counts.shape[1]);details=[]
    for row in range(15):
        value,detail,_=anchor_prediction(counts[row],int(anchors[row]),g,hard);p+=value/15;details.append(detail)
    np.testing.assert_allclose(p.sum(),1.,rtol=0,atol=3e-14)
    return p,{k:float(np.mean([v[k] for v in details])) for k in DIAGNOSTIC_FIELDS}


def distributions(fine,hist,degrees,anchor_owners,p,h):
    counts=counts_from_histogram(hist,degrees);np.testing.assert_allclose(hist.mean(0),h,rtol=0,atol=2e-14)
    flat,weight=old.old.shrink(hist,degrees,anchor_owners,fine['cell_owner'],fine['populations'],2.)
    result=dict(priced_fine075_replay=.25*p+.75*h,posterior_tau2_replay=flat)
    detail={k:0. for k in DIAGNOSTIC_FIELDS};detail['owner_marginal_data_weight']=float(weight.mean())
    details=dict(posterior_tau2_replay=detail)
    owner_mass=np.bincount(fine['cell_owner'],weights=flat)
    for arm,alpha,hard in [('optional_mean_alpha2',2.,False),('optional_mean_alpha05',.5,False),('optional_threshold_alpha2',2.,True)]:
        result[arm],details[arm]=optional_distribution(counts,anchor_owners,fine,alpha,hard)
        np.testing.assert_allclose(np.bincount(fine['cell_owner'],weights=result[arm]),owner_mass,rtol=0,atol=3e-14)
    return result,details


def route(*args):
    f=injected(old.route,ARMS=ARMS,distributions=distributions)
    assert f.__code__ is old.route.__code__
    return f(*args)
