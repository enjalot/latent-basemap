"""Independent quadratic-program, source-geometry and constrained-route checks."""
import ast
import inspect
import itertools
import math
import numpy as np
from scipy.optimize import minimize
from . import reconstruction_routing_core as core
from . import reconstruction_weights as source
from . import hierarchical_backoff_checks as previous

fixture=previous.fixture
rejected=previous.rejected


def exhaustive(gram,ridge):
    k=len(gram);h=gram/np.trace(gram)+ridge*np.eye(k);best=None
    for size in range(1,k+1):
        for chosen in itertools.combinations(range(k),size):
            chosen=np.array(chosen);block=h[np.ix_(chosen,chosen)]
            # Independently solve the bordered equality-constrained system.
            matrix=np.block([[2*block,np.ones((size,1))],[np.ones((1,size)),np.zeros((1,1))]])
            value=np.linalg.solve(matrix,np.r_[np.zeros(size),1.])[:size]
            if value.min()<-1e-11:continue
            w=np.zeros(k);w[chosen]=value;loss=float(w@h@w)
            if best is None or loss<best[0]:best=(loss,w)
    return best


def run():
    rng=np.random.default_rng(53026);quadratic=0;permutations=0;large=0;scalar_gram=0
    for k in [2,3,5,6]:
        for mode in range(8):
            delta=rng.normal(size=(k,3 if mode%2 else 11));g=delta@delta.T
            for ridge in [.01,.1]:
                w,d=core.simplex_quadratic(g,ridge);loss,expected=exhaustive(g,ridge)
                np.testing.assert_allclose(w,expected,rtol=0,atol=3e-11)
                np.testing.assert_allclose(d['objective'],loss,rtol=0,atol=3e-12);quadratic+=1
                order=rng.permutation(k);permuted,_=core.simplex_quadratic(g[np.ix_(order,order)],ridge)
                scaled,_=core.simplex_quadratic(37*g,ridge)
                np.testing.assert_allclose(permuted,w[order],rtol=0,atol=2e-11)
                np.testing.assert_allclose(scaled,w,rtol=0,atol=2e-11);permutations+=2
    for mode in range(24):
        delta=rng.normal(size=(15,3 if mode%2 else 31));g=delta@delta.T
        for ridge in [.01,.1]:
            w,d=core.simplex_quadratic(g,ridge);h=g/np.trace(g)+ridge*np.eye(15)
            reference=minimize(lambda z:float(z@h@z),np.full(15,1/15),jac=lambda z:2*h@z,
                bounds=[(0,1)]*15,constraints=[dict(type='eq',fun=lambda z:z.sum()-1,jac=lambda z:np.ones(15))],
                method='SLSQP',options=dict(ftol=1e-13,maxiter=1000))
            assert reference.success
            np.testing.assert_allclose(w@h@w,reference.fun,rtol=0,atol=3e-11);large+=1
    zero=np.zeros((15,15));weights,detail=core.source_weights(zero)
    np.testing.assert_array_equal(weights,np.full((3,15),1/15));assert (detail[:,-1]==1).all()
    for dimensions in [8,31,768]:
        q=rng.normal(size=dimensions).astype(np.float32);q/=np.linalg.norm(q)
        a=rng.normal(size=(15,dimensions)).astype(np.float32);a/=np.linalg.norm(a,axis=1,keepdims=True)
        g=source.gram(q,a)
        literal=np.array([[math.fsum((float(a[i,k])-float(q[k]))*(float(a[j,k])-float(q[k])) for k in range(dimensions))
            for j in range(15)] for i in range(15)])
        np.testing.assert_allclose(g,literal,rtol=0,atol=4e-15);scalar_gram+=g.size
        w,d=core.source_weights(g);diagonal=np.diag(g);temperature=max(float(np.median(diagonal)-min(diagonal)),1e-12)
        raw=[math.exp(-(float(v)-float(min(diagonal)))/temperature) for v in diagonal]
        np.testing.assert_allclose(w[2],np.array(raw)/math.fsum(raw),rtol=0,atol=3e-16)
    owner=np.repeat(np.arange(3),8);pop=rng.integers(1,17,24);anchors=rng.integers(0,3,15);probabilities=0
    for mode in range(6):
        counts=rng.integers(0,5,(15,24))
        if mode==0:counts[:]=0
        if mode==1:counts[::2]=0
        degrees=counts.sum(1);prior=np.array([np.where(owner==o,pop/pop[owner==o].sum(),0.) for o in anchors])
        hist=np.array([counts[i]/degrees[i] if degrees[i] else prior[i] for i in range(15)])
        fine=dict(populations=pop,cell_owner=owner)
        # Asymmetric source geometry exercises owner-marginal changes.
        delta=rng.normal(size=(15,9));state=core.source_weights(delta@delta.T)
        result,diagnostics=core.distributions(fine,hist,degrees,anchors,prior.mean(0),hist.mean(0),0,weight_state=state)
        for j,arm in enumerate(core.WEIGHT_ARMS):
            expected=np.array([math.fsum(float(state[0][j,i])*(int(counts[i,c])+2*float(prior[i,c]))/(int(degrees[i])+2) for i in range(15)) for c in range(24)])
            np.testing.assert_allclose(result[arm],expected,rtol=0,atol=3e-15);probabilities+=len(expected)
    body=ast.parse(inspect.getsource(previous.run)).body[0].body
    start=next(i for i,v in enumerate(body) if isinstance(v,ast.For) and ast.unparse(v.target)=='mode' and ast.unparse(v.iter)=='[0, 1]')
    stop=next(i for i,v in enumerate(body) if i>start and isinstance(v,ast.Expr) and isinstance(v.value,ast.Call) and isinstance(v.value.func,ast.Name) and v.value.func.id=='rejected')
    block='\n'.join(ast.unparse(v) for v in body[start:stop])
    assert block.count('core.old.route(*args)')==1
    block=block.replace('core.old.route(*args)','core.old.old.route(*args)')
    block=block.replace('core.route(*args)','core.route(*args, weight_state=weight_state)')
    block=block.replace('core.distributions(fine, hist, degrees, ao, p, h)','core.distributions(fine, hist, degrees, ao, p, h, weight_state=weight_state)')
    namespace=dict(core=core,fixture=fixture,rng=rng,np=np,route_checks=0,monotone=0,weight_state=state)
    exec(compile(block,__file__,'exec'),namespace)
    assert namespace['route_checks']==8 and namespace['monotone']==32
    invalid=[lambda:core.simplex_quadratic(np.eye(3),0),lambda:core.simplex_quadratic(-np.eye(3),.1),
        lambda:core.simplex_quadratic(np.array([[1.,1.],[0.,1.]]),.1),
        lambda:core.simplex_quadratic(np.full((3,3),np.nan),.1),lambda:core.source_weights(np.eye(14)),
        lambda:source.gram(np.ones(3,np.float32),np.ones((15,3),np.float32))]
    for f in invalid:rejected(f)
    return dict(exhaustive_simplex_face_optima=quadratic,independent_SLSQP_optima=large,
        permutation_and_scale_invariance=permutations,literal_source_gram_elements=scalar_gram,
        literal_weighted_prediction_cells=probabilities,full_seven_policy_route_fixtures=8,
        utility_monotonicity_checks=32,uniform_degenerate_fallback_exact=True,invalid_inputs_rejected=len(invalid))
