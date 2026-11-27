"""Exhaustive finite sampling and direct-distance witnesses."""
from . import rarefaction_radius_core as core
import itertools
import numpy as np


def core_oracles():
    rng=np.random.default_rng(64026);cdfs=means=quantiles=neighbors=0
    for M,m,k in [(6,3,1),(7,4,2),(8,5,3),(18,16,15)]:
        subsets=np.array(list(itertools.combinations(range(M),m)),np.int64);last=subsets[:,k-1]+1
        radii=np.sort(rng.integers(0,12,M).astype(float));weights,tail=core.inclusion_weights(M,m,M,k)
        expected=np.mean(radii[subsets[:,:k]].mean(axis=1));actual=float(np.dot(radii,weights)/k)
        np.testing.assert_allclose(actual,expected,rtol=0,atol=2e-12);assert tail['expected_missing_neighbor_count']==0;means+=1
        for j in range(M+1):np.testing.assert_allclose(core.rank_cdf(M,m,j,k),np.mean(last<=j),rtol=0,atol=2e-12);cdfs+=1
        for p in [.025,.5,.975,1.]:
            expected=min(j for j in range(M+1) if np.mean(last<=j)>=p);assert core.rank_quantile(M,m,p,k)==expected;quantiles+=1
        # Truncation omitted-neighbor count and weighted prefix have literal oracles.
        for K in range(k,M+1):
            w,t=core.inclusion_weights(M,m,K,k);inside=(subsets<K).sum(axis=1)
            np.testing.assert_allclose(t['expected_missing_neighbor_count'],np.maximum(k-inside,0).mean(),rtol=0,atol=2e-12)
            np.testing.assert_allclose(t['probability_insufficient_prefix'],np.mean(inside<k),rtol=0,atol=2e-12)
    for mode in ['random','grid','coincident']:
        points=rng.uniform(-1,1,(32,2))
        if mode=='grid':points=rng.integers(-2,3,(32,2)).astype(float)
        if mode=='coincident':points[:]=.5
        anchors=np.array([0,3,8,16,31])
        for selected in [np.arange(32),np.arange(16),np.arange(8,32)]:
            for k in [3,15]:
                actual=core.neighbors(points,anchors,selected,k,1)
                expected=np.array([sorted(np.sqrt(sum(float(x-y)**2 for x,y in zip(points[j],points[a]))) for j in selected if j!=a)[:k] for a in anchors])
                np.testing.assert_allclose(actual,expected,rtol=0,atol=2e-15);neighbors+=len(anchors)
                np.testing.assert_array_equal(core.included(selected,anchors),np.isin(anchors,selected))
    draws,censored=core.rank_draws(20,15,15,3,512,64027);again,flags=core.rank_draws(20,15,15,3,512,64027)
    np.testing.assert_array_equal(draws,again);np.testing.assert_array_equal(censored,flags);assert not censored.any()
    bad,flags=core.rank_draws(100,15,15,15,128,64028);assert flags.all() and (bad==-1).all()
    # Population conditioning on self inclusion is checked by enumerating actual subsets.
    points=rng.uniform(-1,1,(8,2));anchor=2;d=np.sort(np.sqrt(((points-points[anchor])**2).sum(axis=1))[np.arange(8)!=anchor]);self_cases=0
    for selected_self in [False,True]:
        subsets=[a for a in itertools.combinations(range(8),5) if (anchor in a)==selected_self]
        truth=np.array([sorted(np.linalg.norm(points[j]-points[anchor]) for j in a if j!=anchor)[:3] for a in subsets])
        w,t=core.inclusion_weights(7,5-int(selected_self),7,3);np.testing.assert_allclose(np.dot(d,w)/3,truth.mean(),rtol=0,atol=2e-12);self_cases+=1
    return dict(exhaustive_CDF_values=cdfs,exhaustive_expected_means=means,discrete_rank_quantiles=quantiles,direct_neighbor_anchor_checks=neighbors,
        self_inclusion_conditioning_enumerations=self_cases,truncated_mass_oracles=True,deterministic_rank_sampling=True,censored_draws_retained=True,
        duplicate_zero_radius_and_external_anchors_checked=True)
