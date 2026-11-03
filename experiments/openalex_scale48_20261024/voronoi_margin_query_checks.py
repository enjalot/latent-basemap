"""Literal owner-local order-k margin and endpoint-choice oracles."""
import math
import numpy as np
from . import voronoi_margin_query_core as core


def literal_margin(points,q,lower,upper,k):
    ds=[(float(p[0])-float(q[0]))**2+(float(p[1])-float(q[1]))**2 for p in points]
    order=sorted(range(len(points)),key=lambda j:(ds[j],j));selected=order[:k];outside=order[k:]
    values=[float(q[j]-lower[j]) for j in range(2)]+[float(upper[j]-q[j]) for j in range(2)]
    for a in selected:
        for b in outside:
            norm=math.hypot(float(points[b,0]-points[a,0]),float(points[b,1]-points[a,1]))
            if norm:values.append((ds[b]-ds[a])/(2*norm))
    return min(values),selected


def core_oracles():
    rng=np.random.default_rng(61026);lo=np.zeros(2);hi=np.ones(2);literal=perturbations=boundaries=permutations=0
    for mode in ['random','grid','duplicates','coincident','line','exact_k']:
        n=15 if mode=='exact_k' else 48
        points=rng.uniform(.1,.9,(n,2))
        if mode=='grid':points=rng.integers(1,8,(n,2)).astype(float)/8
        if mode=='duplicates':points[:20]=points[0]
        if mode=='coincident':points[:]=.5
        if mode=='line':points[:,1]=.5
        for q in [np.array([.5,.5]),np.array([0.,.4]),*rng.uniform(.1,.9,(6,2))]:
            actual=core.margin(points,q,lo,hi);expected,inside=literal_margin(points,q,lo,hi,15)
            np.testing.assert_allclose(actual['radius'],expected,rtol=4e-13,atol=2e-15);np.testing.assert_array_equal(actual['top_indices'],inside);literal+=1
            order=rng.permutation(n);again=core.margin(points[order],q,lo,hi);np.testing.assert_allclose(actual['radius'],again['radius'],rtol=4e-13,atol=2e-15);permutations+=1
            radius=actual['radius']
            if radius>1e-10:
                for angle in np.arange(16)*np.pi/8:
                    changed=q+.5*radius*np.array([np.cos(angle),np.sin(angle)])
                    assert ((changed>=lo)&(changed<=hi)).all()
                    _,selected=literal_margin(points,changed,lo,hi,15)
                    assert set(selected)==set(inside);perturbations+=1
                boundary=q+radius*actual['limiting_direction']
                if actual['limiting_kind']=='owner_face':
                    face=actual['owner_face'];np.testing.assert_allclose(boundary[face%2],lo[face] if face<2 else hi[face-2],rtol=0,atol=2e-14)
                else:
                    a,b=actual['limiting_pair'];np.testing.assert_allclose(np.square(boundary-points[a]).sum(),np.square(boundary-points[b]).sum(),rtol=5e-13,atol=2e-14)
                boundaries+=1
    decisions=0
    for _ in range(128):
        values=rng.integers(0,16,18)/15;values[0]=values.max();margins=rng.integers(0,8,18)/100
        for p in core.POLICIES:
            if p['kind']=='control':expected=0
            else:
                eligible=[j for j,v in enumerate(values) if v>=np.float64(values.max()-p['source_proxy_slack'])]
                sign=-1 if p['kind']=='maximum_margin' else 1
                expected=min(eligible,key=lambda j:(sign*margins[j],-values[j],j))
            assert core.select(p,values,margins)==expected;decisions+=1
    points=rng.uniform(.1,.9,(64,2));positive=points[:15];initial=np.array([.5,.5]);r=core.optimize(points,positive,initial,.15,lo,hi)
    for p in core.POLICIES:
        value=r['arms'][p['arm']];chosen=value['candidate'];np.testing.assert_array_equal(value['coordinates'],r['bank'][chosen])
        assert value['proxy']==r['proxies'][chosen] and value['margin']==r['margins'][chosen]
        if p['kind']!='control':assert value['proxy']>=np.float64(r['proxies'].max()-p['source_proxy_slack'])
    again=core.optimize(points,positive,initial,.15,lo,hi)
    for k in ['bank','proxies','margins']:np.testing.assert_array_equal(r[k],again[k])
    for arm in core.ARMS:
        for k in ['coordinates','proxy','margin','candidate']:np.testing.assert_array_equal(r['arms'][arm][k],again['arms'][arm][k])
    return dict(literal_pair_and_owner_margin_oracles=literal,point_permutation_margin_replays=permutations,
        interior_membership_perturbation_witnesses=perturbations,analytic_limiting_boundary_witnesses=boundaries,
        literal_policy_choices=decisions,whole_optimizer_replay_identical_except_timers=True,
        coincident_ties_box_boundaries_and_exactly15_references_checked=True)
