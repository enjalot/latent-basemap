"""Literal source-validation oracles and synthetic constrained routes for R52."""
import ast
import inspect
import math
import numpy as np
from . import stacking_routing_core as core
from . import hierarchical_backoff_checks as previous

fixture=previous.fixture
rejected=previous.rejected


def literal_loss(a,b,t,w):
    losses=[]
    for left,right,target in zip(a,b,t):
        p=[(1-w)*float(x)+w*float(y) for x,y in zip(left,right)]
        losses.append(math.fsum(float(q)*math.fsum((v-(j==k))**2 for j,v in enumerate(p)) for k,q in enumerate(target)))
    return math.fsum(losses)/len(losses)


def literal_weight(a,b,t):
    aa=math.fsum((float(y)-float(x))**2 for ar,br in zip(a,b) for x,y in zip(ar,br))/len(a)
    bb=math.fsum((float(y)-float(x))*(float(q)-float(x)) for ar,br,tr in zip(a,b,t) for x,y,q in zip(ar,br,tr))/len(a)
    return min(1.,max(0.,bb/aa)) if aa else 0.


def run():
    rng=np.random.default_rng(52026);checks=0;grid_checks=0;endpoint_counts={0:0,1:0,'interior':0}
    for rows in [2,5,15]:
        for cells in [2,4,12]:
            for mode in range(6):
                a=rng.dirichlet(np.ones(cells),rows);b=rng.dirichlet(np.ones(cells),rows)
                t=rng.dirichlet(np.ones(cells),rows)
                if mode==0:b=a.copy()
                if mode==1:t=a.copy()
                if mode==2:t=b.copy()
                if mode==3:t=.3*a+.7*b
                w,d=core.quadratic_weight(a,b,t);expected=literal_weight(a,b,t)
                np.testing.assert_allclose(w,expected,rtol=0,atol=2e-14)
                np.testing.assert_allclose(d['flat_validation_Brier'],literal_loss(a,b,t,0),rtol=0,atol=2e-14)
                np.testing.assert_allclose(d['stacked_validation_Brier'],literal_loss(a,b,t,w),rtol=0,atol=2e-14)
                for trial in [0.,.125,.25,.5,.75,.875,1.]:
                    assert literal_loss(a,b,t,w)<=literal_loss(a,b,t,trial)+3e-14;grid_checks+=1
                endpoint_counts[0 if w==0 else 1 if w==1 else 'interior']+=1;checks+=3
                got=core.leave_one_out(a)
                for i in range(rows):
                    expected=np.array([math.fsum(float(a[j,k]) for j in range(rows) if j!=i)/(rows-1) for k in range(cells)])
                    np.testing.assert_allclose(got[i],expected,rtol=0,atol=3e-15)
                    altered=a.copy();altered[i]=rng.dirichlet(np.ones(cells))
                    np.testing.assert_allclose(core.leave_one_out(altered)[i],got[i],rtol=0,atol=3e-15);checks+=2
    assert all(v>0 for v in endpoint_counts.values())
    w,d=core.quadratic_weight(np.empty((0,2)),np.empty((0,2)),np.empty((0,2)))
    assert w==0 and d['eligible_validation_anchors']==0
    validation_checks=0;owner=np.repeat(np.arange(3),4);coarse=np.repeat(np.arange(6),2);pop=rng.integers(1,15,12)
    fine=dict(populations=pop,cell_owner=owner,cell_parent=coarse);anchors=rng.integers(0,3,15)
    for mode in range(6):
        counts=rng.integers(0,5,(15,12))
        if mode==0:counts[:]=0
        if mode==1:counts[:,:4]=0
        if mode==2:counts[::2]=0
        if mode==3:counts[:,4:]=0
        degrees=counts.sum(1);hist=np.empty_like(counts,dtype=float)
        for i,degree in enumerate(degrees):
            hist[i]=counts[i]/degree if degree else np.where(owner==anchors[i],pop/pop[owner==anchors[i]].sum(),0.)
        a,b=core.anchor_predictions(fine,counts,anchors)
        aa=np.array([sum((a[j] for j in range(15) if j!=i),start=np.zeros(12))/14 for i in range(15)])
        bb=np.array([sum((b[j] for j in range(15) if j!=i),start=np.zeros(12))/14 for i in range(15)])
        for qowner in range(3):
            for outside in [False,True]:
                w,d=core.stack_weight(a,b,hist,degrees,owner,qowner,outside)
                left=[];right=[];targets=[]
                for i in range(15):
                    if not degrees[i]:continue
                    mask=(owner!=qowner) if outside else np.ones(12,bool)
                    x,y,t=aa[i][mask],bb[i][mask],hist[i][mask]
                    if outside and (x.sum()<=0 or y.sum()<=0 or t.sum()<=0):continue
                    left.append(x/x.sum());right.append(y/y.sum());targets.append(t/t.sum())
                if left:
                    expected=literal_weight(left,right,targets)
                    np.testing.assert_allclose(w,expected,rtol=0,atol=3e-13)
                    np.testing.assert_allclose(d['stacked_validation_Brier'],literal_loss(left,right,targets,w),rtol=0,atol=3e-14)
                else:assert w==0
                assert d['eligible_validation_anchors']==len(left);validation_checks+=1
            prior=np.array([np.mean(anchors==o)*pop[j]/pop[owner==o].sum() for j,o in enumerate(owner)])
            predictions,details=core.distributions(fine,hist,degrees,anchors,prior,hist.mean(0),qowner)
            old,_=core.old.distributions(fine,hist,degrees,anchors,prior,hist.mean(0))
            for name,key in [('priced_fine075_replay','priced_fine075_replay'),('posterior_tau2_replay','posterior_tau2_replay'),('optional05_replay','optional_mean_alpha05')]:
                np.testing.assert_array_equal(predictions[name],old[key])
            for arm in core.ARMS[5:]:
                weight=details[arm]['optional_mixture_weight']
                expected=(1-weight)*predictions['posterior_tau2_replay']+weight*predictions['optional05_replay']
                np.testing.assert_array_equal(predictions[arm],expected)
                np.testing.assert_allclose(np.bincount(owner,weights=predictions[arm]),np.bincount(owner,weights=predictions['posterior_tau2_replay']),rtol=0,atol=3e-14)
                if mode==0:assert weight==0
    # Full constrained allocator checks retain irregular cells, a zero-degree
    # anchor, mandatory owners, repeated execution and both original controls.
    body=ast.parse(inspect.getsource(previous.run)).body[0].body
    start=next(i for i,v in enumerate(body) if isinstance(v,ast.For) and ast.unparse(v.target)=='mode' and ast.unparse(v.iter)=='[0, 1]')
    stop=next(i for i,v in enumerate(body) if i>start and isinstance(v,ast.Expr) and isinstance(v.value,ast.Call) and isinstance(v.value.func,ast.Name) and v.value.func.id=='rejected')
    block='\n'.join(ast.unparse(v) for v in body[start:stop])
    assert block.count('core.old.route(*args)')==1 and block.count('core.distributions(fine, hist, degrees, ao, p, h)')==1
    block=block.replace('core.old.route(*args)','core.old.old.old.route(*args)')
    block=block.replace('core.distributions(fine, hist, degrees, ao, p, h)','core.distributions(fine, hist, degrees, ao, p, h, 0)')
    namespace=dict(core=core,fixture=fixture,rng=rng,np=np,route_checks=0,monotone=0)
    exec(compile(block,__file__,'exec'),namespace)
    assert namespace['route_checks']==8 and namespace['monotone']==32
    rejected(lambda:core.leave_one_out(np.ones((1,3))/3))
    rejected(lambda:core.quadratic_weight(np.ones((2,3)),np.ones((2,3)),np.ones((2,3))))
    rejected(lambda:core.quadratic_weight(np.ones((2,2))*.5,np.ones((2,3))/3,np.ones((2,2))*.5))
    return dict(literal_quadratic_and_LOO_checks=checks,independent_feasible_weight_comparisons=grid_checks,
        zero_one_and_interior_optima={str(k):v for k,v in endpoint_counts.items()},source_validation_cases=validation_checks,
        zero_degree_and_undefined_outside_fallbacks_verified=True,withheld_anchor_cannot_predict_itself=True,
        exact_flat_and_optional_distribution_controls=True,all_candidate_owner_marginals_preserved=True,
        full_seven_policy_route_fixtures=8,utility_monotonicity_checks=32,invalid_inputs_rejected=3,
        no_actual_candidate_data_or_outcomes=True)
