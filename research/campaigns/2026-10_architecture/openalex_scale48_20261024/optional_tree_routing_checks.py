"""Independent enumeration of finite optional partitions and route fixtures."""
import ast
import inspect
import itertools
import math
import numpy as np
from . import optional_tree_routing_core as core
from . import hierarchical_backoff_checks as previous

fixture=previous.fixture
rejected=previous.rejected


def ordered_dirichlet(counts,parameters):
    total=sum(map(int,counts));a=math.fsum(map(float,parameters))
    return math.exp(math.lgamma(a)-math.lgamma(a+total)+math.fsum(
        math.lgamma(float(prior)+int(count))-math.lgamma(float(prior)) for count,prior in zip(counts,parameters)))


def enumerate_owner(counts,pop,coarse,alpha,hard=False):
    counts=list(map(int,counts));pop=list(map(float,pop));coarse=list(map(int,coarse));n=len(pop)
    total=sum(counts);population=math.fsum(pop);groups=sorted(set(coarse))
    ix=[[j for j in range(n) if coarse[j]==g] for g in groups]
    child_count=[sum(counts[j] for j in indices) for indices in ix]
    child_pop=[math.fsum(pop[j] for j in indices) for indices in ix]
    child_alpha=[alpha*p/population for p in child_pop]
    split_owner=ordered_dirichlet(child_count,child_alpha)
    children=[]
    for indices,degree,mass in zip(ix,child_count,child_pop):
        prior=[pop[j]/mass for j in indices];cc=[counts[j] for j in indices]
        parameter=[alpha*v for v in prior]
        stop_likelihood=math.prod(v**c for v,c in zip(prior,cc))
        split_likelihood=ordered_dirichlet(cc,parameter)
        stop_probability=stop_likelihood/(stop_likelihood+split_likelihood)
        if degree<=1:stop_probability=.5
        children.append(dict(stop_likelihood=stop_likelihood,split_likelihood=split_likelihood,
            stop_prediction=prior,split_prediction=[(c+a)/(degree+alpha) for c,a in zip(cc,parameter)],stop_probability=stop_probability))
    prior=[p/population for p in pop];stop_likelihood=math.prod(p**c for p,c in zip(prior,counts))
    candidates=[(.5*stop_likelihood,np.array(prior))]
    for stops in itertools.product([False,True],repeat=len(groups)):
        likelihood=.5*split_owner;prediction=np.zeros(n)
        for k,(stop,child,indices,degree,a) in enumerate(zip(stops,children,ix,child_count,child_alpha)):
            likelihood*=.5*child['stop_likelihood' if stop else 'split_likelihood']
            for j,p in zip(indices,child['stop_prediction' if stop else 'split_prediction']):prediction[j]=(degree+a)/(total+alpha)*p
        candidates.append((likelihood,prediction))
    denominator=math.fsum(likelihood for likelihood,_ in candidates)
    result=np.array([math.fsum(likelihood*p[j] for likelihood,p in candidates)/denominator for j in range(n)])
    owner_stop=candidates[0][0]/denominator
    if total<=1:owner_stop=.5
    if hard:
        if owner_stop>=.5:result=np.array(prior)
        else:
            result=np.zeros(n)
            for child,indices,degree,a in zip(children,ix,child_count,child_alpha):
                pp=child['stop_prediction' if child['stop_probability']>=.5 else 'split_prediction']
                for j,p in zip(indices,pp):result[j]=(degree+a)/(total+alpha)*p
    return result,owner_stop,denominator,len(candidates)


def run():
    rng=np.random.default_rng(51026);cells_checked=0;partitions=0
    owner=np.repeat(np.arange(3),4);coarse=np.repeat(np.arange(6),2);pop=rng.integers(1,12,12)
    fine=dict(populations=pop,cell_owner=owner,cell_parent=coarse)
    for mode in range(8):
        counts=rng.integers(0,5,12)
        if mode==0:counts[:]=0
        if mode==1:counts[:]=0;counts[0]=1
        if mode==2:counts[:]=0;counts[4]=25
        if mode==3:counts[:4]=0
        for alpha,hard in [(2.,False),(.5,False),(2.,True)]:
            g=core.geometry(fine,alpha);got,detail,witness=core.anchor_prediction(counts,1,g,hard)
            for own in range(3):
                ix=np.flatnonzero(owner==own);expected,stop,likelihood,number=enumerate_owner(counts[ix],pop[ix],coarse[ix],alpha,hard)
                mass=(counts[ix].sum()+2*(own==1))/(counts.sum()+2)
                np.testing.assert_allclose(got[ix],expected*mass,rtol=0,atol=3e-13)
                np.testing.assert_allclose(witness['owner_stop'][own],stop,rtol=0,atol=3e-13)
                np.testing.assert_allclose(witness['owner_log_marginal'][own],math.log(likelihood),rtol=0,atol=3e-13)
                cells_checked+=len(ix);partitions+=number
            perm=rng.permutation(12);gf=core.geometry(dict(populations=pop[perm],cell_owner=owner[perm],cell_parent=coarse[perm]),alpha)
            again,_,_=core.anchor_prediction(counts[perm],1,gf,hard)
            np.testing.assert_allclose(again,got[perm],rtol=0,atol=3e-13)
            assert all(0<=detail[k]<=1+3e-14 for k in ['owner_marginal_data_weight','mean_owner_stop_probability','mean_quadrant_stop_probability','mean_fine_resolution_mass'])
            if mode==0:np.testing.assert_allclose(got,np.where(owner==1,pop/pop[owner==1].sum(),0.),rtol=0,atol=3e-14)
    # Reuse only the previously qualified tiny full-route fixtures. No actual
    # candidate query, route, prediction or truth enters this numerical test.
    body=ast.parse(inspect.getsource(previous.run)).body[0].body
    start=next(i for i,v in enumerate(body) if isinstance(v,ast.For) and ast.unparse(v.target)=='mode' and ast.unparse(v.iter)=='[0, 1]')
    stop=next(i for i,v in enumerate(body) if i>start and isinstance(v,ast.Expr) and isinstance(v.value,ast.Call) and isinstance(v.value.func,ast.Name) and v.value.func.id=='rejected')
    block='\n'.join(ast.unparse(v) for v in body[start:stop])
    assert block.count('core.old.route(*args)')==1
    block=block.replace('core.old.route(*args)','core.old.old.route(*args)')
    namespace=dict(core=core,fixture=fixture,rng=rng,np=np,route_checks=0,monotone=0)
    exec(compile(block,__file__,'exec'),namespace)
    assert namespace['route_checks']==8 and namespace['monotone']==32
    for alpha in [0.,-1.]:rejected(lambda:core.geometry(dict(populations=pop,cell_owner=owner,cell_parent=coarse),alpha))
    rejected(lambda:core.anchor_prediction(-np.ones(12,int),1,core.geometry(fine,2.)))
    return dict(exhaustive_partition_probability_cells=cells_checked,enumerated_finite_partitions=partitions,
        posterior_stop_and_log_marginal_oracles=True,zero_data_population_prior=True,
        soft_and_local_threshold_predictions_checked=True,permuted_cells_checked=True,
        exact_tau2_route_replays=True,full_seven_policy_route_fixtures=8,utility_monotonicity_checks=32,
        hard_payload_mandatory_owner_and_disjoint_covers=True,invalid_inputs_rejected=3)
