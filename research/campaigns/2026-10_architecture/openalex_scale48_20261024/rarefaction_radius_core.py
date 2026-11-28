"""Finite-population thinning predictions for frozen mapped neighborhoods."""
import numpy as np
from scipy.spatial import cKDTree
from scipy.stats import hypergeom


def neighbors(points,anchors,reference_rows=None,k=15,workers=4):
    points=np.asarray(points,np.float64);anchors=np.asarray(anchors,np.int64)
    rows=np.arange(len(points),dtype=np.int64) if reference_rows is None else np.asarray(reference_rows,np.int64)
    assert points.ndim==2 and points.shape[1]==2 and np.isfinite(points).all()
    assert anchors.ndim==rows.ndim==1 and len(np.unique(anchors))==len(anchors) and len(rows)>k
    assert ((anchors>=0)&(anchors<len(points))).all() and ((rows>=0)&(rows<len(points))).all() and (np.diff(rows)>0).all()
    selected=points[rows];_,index=cKDTree(selected).query(points[anchors],k=k+1,eps=0.,workers=workers)
    original=rows[index];delta=points[original]-points[anchors,None,:]
    d2=delta[:,:,0]*delta[:,:,0]+delta[:,:,1]*delta[:,:,1];d2[original==anchors[:,None]]=np.inf
    radii=np.sqrt(np.sort(d2,axis=1)[:,:k]);assert np.isfinite(radii).all()
    return radii


def included(rows,anchors):
    rows=np.asarray(rows,np.int64);anchors=np.asarray(anchors,np.int64);positions=np.searchsorted(rows,anchors)
    return (positions<len(rows))&(rows[np.minimum(positions,len(rows)-1)]==anchors)


def rank_cdf(M,m,j,k=15):
    assert isinstance(M,(int,np.integer)) and isinstance(m,(int,np.integer)) and 1<=k<=m<=M
    j=np.asarray(j);assert ((j>=0)&(j<=M)).all()
    return hypergeom.sf(k-1,M,j,m)


def rank_quantile(M,m,probability,k=15):
    assert 0<probability<=1;lo=0;hi=M
    while lo<hi:
        mid=(lo+hi)//2
        if rank_cdf(M,m,mid,k)>=probability:hi=mid
        else:lo=mid+1
    assert lo>=k and rank_cdf(M,m,lo,k)>=probability
    assert lo==0 or rank_cdf(M,m,lo-1,k)<probability
    return lo


def inclusion_weights(M,m,K,k=15):
    assert 1<=k<=K<=M and k<=m<=M
    ranks=np.arange(1,K+1,dtype=np.int64)
    weights=(m/M)*hypergeom.cdf(k-1,M-1,ranks-1,m-1)
    missing=np.arange(k,dtype=np.int64);pmf=hypergeom.pmf(missing,M,K,m)
    missing_count=float(np.dot(k-missing,pmf));probability=float(hypergeom.cdf(k-1,M,K,m))
    assert np.isfinite(weights).all() and ((weights>=0)&(weights<=1)).all()
    np.testing.assert_allclose(weights.sum()+missing_count,k,rtol=0,atol=2e-9)
    return weights,dict(probability_insufficient_prefix=probability,expected_missing_neighbor_count=missing_count,
        numerical_mass_residual=float(weights.sum()+missing_count-k))


def rank_draws(M,m,K,k=15,draws=8192,seed=0):
    assert 1<=k<=K<=M and k<=m<=M
    rng=np.random.default_rng(seed);count=rng.hypergeometric(K,M-K,m,size=draws)
    result=np.full((draws,k),-1,np.int32);censored=count<k
    for i,n in enumerate(count):
        if not censored[i]:result[i]=np.sort(rng.choice(K,int(n),replace=False))[:k]
    return result,censored


def population_predictions(radii,M,m,max_distance,k=15,draws=8192,seed=0):
    radii=np.asarray(radii,np.float64);max_distance=np.asarray(max_distance,np.float64)
    assert radii.ndim==2 and max_distance.shape==(len(radii),) and np.isfinite(radii).all()
    assert (radii>=0).all() and (np.diff(radii,axis=1)>=0).all() and (max_distance>=radii[:,-1]).all()
    K=radii.shape[1];quantiles=np.array([rank_quantile(M,m,p,k) for p in [.025,.5,.975]],np.int64);assert quantiles.max()<=K
    weights,tail=inclusion_weights(M,m,K,k);assert tail['probability_insufficient_prefix']<1e-12
    sampled,censored=rank_draws(M,m,K,k,draws,seed);assert not censored.any(),'Censored rank draw: refuse forecast/admission, never redraw'
    mean=(radii*weights[None,:]).sum(axis=1)/k;upper=mean+max_distance*tail['expected_missing_neighbor_count']/k
    mean_quantiles=np.empty((len(radii),3))
    for start in range(0,len(radii),64):
        sample_mean=radii[start:start+64][:,sampled].mean(axis=2)
        mean_quantiles[start:start+64]=np.quantile(sample_mean,[.025,.5,.975],axis=1).T
    return dict(radius15_quantiles=radii[:,quantiles-1],mean15_expected=mean,mean15_expected_truncation_upper=upper,
        mean15_mc_quantiles=mean_quantiles,rank_quantiles=quantiles,rank_draws=sampled,inclusion_weights=weights,tail=tail)


def owner_composition(owner,rows,anchors):
    owner=np.asarray(owner,np.int64);rows=np.asarray(rows,np.int64);anchors=np.asarray(anchors,np.int64)
    full=np.bincount(owner);counts=np.bincount(owner[rows],minlength=len(full));inc=included(rows,anchors)
    other=counts[owner[anchors]]-inc;full_other=full[owner[anchors]]-1;defined=other>=15
    ratio=np.full(len(anchors),np.nan);ratio[defined]=np.sqrt(full_other[defined]/other[defined])
    active=full>0;relative=counts[active]/(len(rows)*full[active]/len(owner))
    return dict(included_self=inc,owner_factor=ratio,owner_defined=defined,full_owner_count=full,selected_owner_count=counts,
        total_variation=float(.5*np.abs(counts/len(rows)-full/len(owner)).sum()),empty_original_owners=int(((counts==0)&active).sum()),
        mean_selected_owner_count=float(counts[active].mean()),anchor_selected_owner_count_mean=float(counts[owner[anchors]].mean()),
        relative_owner_sampling_quantiles=np.quantile(relative,[0,.05,.5,.95,.99,1]).tolist(),
        selected_owner_count_quantiles=np.quantile(counts[active],[0,.05,.5,.95,.99,1]).tolist())


def ratio_summary(observed,predicted):
    observed=np.asarray(observed,np.float64);predicted=np.asarray(predicted,np.float64)
    assert observed.shape==predicted.shape and np.isfinite(observed).all() and (observed>=0).all()
    finite=np.isfinite(predicted)&(predicted>=0);positive=finite&(observed>0)&(predicted>0)
    ratio=observed[positive]/predicted[positive];log=np.log(ratio)
    return dict(anchors=len(observed),prediction_defined=int(finite.sum()),positive_pairs=int(positive.sum()),observed_zero=int((observed==0).sum()),
        predicted_zero=int((finite&(predicted==0)).sum()),both_zero=int((finite&(predicted==0)&(observed==0)).sum()),
        ratio_quantile_levels=[0,.01,.05,.5,.95,.99,1],ratio_quantiles=np.quantile(ratio,[0,.01,.05,.5,.95,.99,1]).tolist() if len(ratio) else None,
        mean_log_error=float(log.mean()) if len(log) else None,mean_absolute_log_error=float(np.abs(log).mean()) if len(log) else None,
        absolute_log_error_quantiles=np.quantile(np.abs(log),[0,.5,.95,.99,1]).tolist() if len(log) else None)
