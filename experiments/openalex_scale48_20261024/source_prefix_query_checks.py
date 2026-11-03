"""Independent finite-depth agreement and protected-choice oracles."""
from . import source_prefix_query_core as core
import numpy as np


def literal(points,positive,q):
    d=[(float(p[0])-float(q[0]))**2+(float(p[1])-float(q[1]))**2 for p in points]
    pd=[(float(p[0])-float(q[0]))**2+(float(p[1])-float(q[1]))**2 for p in positive]
    result=[]
    for depth in range(1,16):
        cutoff=sorted(d)[depth-1];strict=sum(v<cutoff for v in d);ties=sum(v==cutoff for v in d)
        value=sum(v<cutoff for v in pd[:depth])+sum(v==cutoff for v in pd[:depth])*(depth-strict)/ties
        result.append(value/depth)
    return np.array(result)


def core_oracles():
    rng=np.random.default_rng(62026);checks=permutations=choices=0
    for mode in ['random','grid','coincident','line','exact15']:
        n=15 if mode=='exact15' else 64;points=rng.uniform(.1,.9,(n,2))
        if mode=='grid':points=rng.integers(1,8,(n,2)).astype(float)/8
        if mode=='coincident':points[:]=.5
        if mode=='line':points[:,1]=.5
        positive=points[rng.permutation(n)[:15]];q=np.r_[rng.uniform(0,1,(8,2)),[[.5,.5],[0.,0.]]]
        got=core.prefix_agreements(points,positive,q)
        expected=np.array([literal(points,positive,row) for row in q]);np.testing.assert_allclose(got,expected,rtol=0,atol=2e-15);checks+=got.size
        np.testing.assert_array_equal(core.prefix_agreements(points[rng.permutation(n)],positive,q),got);permutations+=len(q)
        if mode=='coincident':np.testing.assert_allclose(got,np.tile(np.arange(1,16)/n,(len(q),1)),rtol=0,atol=2e-15)
        for p in core.POLICIES:
            u=core.utility(p,got)
            if p['kind']=='control':expected=got[:,-1]
            else:
                weights=[p['p']**j if p['kind']=='prefix_geometric' else 1. for j in range(15)]
                expected=np.array([sum(float(v)*w for v,w in zip(row,weights))/sum(weights) for row in got])
            np.testing.assert_allclose(u,expected,rtol=0,atol=4e-15)
    for _ in range(256):
        scores=rng.integers(0,16,18)/15;scores[0]=scores.max();u=rng.integers(0,8,18)/7
        for p in core.POLICIES:
            candidates=[i for i,s in enumerate(scores) if s==scores.max()]
            expected=0 if p['kind']=='control' else min(candidates,key=lambda i:(-u[i],i))
            assert core.select(p,scores,u)==expected;choices+=1
    points=rng.uniform(.1,.9,(64,2));positive=points[:15];args=(points,positive,np.array([.5,.5]),.15,np.zeros(2),np.ones(2))
    first=core.optimize(*args);again=core.optimize(*args)
    for key in ['bank','proxies','prefixes']:np.testing.assert_array_equal(first[key],again[key])
    for p in core.POLICIES:
        arm=p['arm'];a,b=first['arms'][arm],again['arms'][arm]
        for key in ['coordinates','proxy','prefix_utility','candidate']:np.testing.assert_array_equal(a[key],b[key])
        assert a['proxy']==first['parent']['proxy']
    return dict(literal_prefix_agreement_values=checks,reference_permutation_replays=permutations,literal_protected_choices=choices,
        geometric_and_flat_weight_oracles=True,coincident_fractional_ties_and_exact15_population_checked=True,whole_optimizer_replay_identical_except_timers=True,
        A15_replays_original_source_proxy_bitwise=True,all_treatments_preserve_maximum_source_proxy=True)
