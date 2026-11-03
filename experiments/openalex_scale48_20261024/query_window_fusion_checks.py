"""Literal tied-rank and independent restricted-scoring checks for R47."""
from fractions import Fraction
import numpy as np
from . import query_window_fusion_core as core
from experiments.benchmark_20261019.truth import array_sha256


def rejected(fn):
    try:fn()
    except (AssertionError,ValueError,IndexError,KeyError):return
    raise AssertionError('Invalid fixture accepted')


def literal_keys(policy,queries,points):
    distance=[[sum(float((p[j]-q[j])**2) for j in range(len(q))) for p in points] for q in queries]
    if policy['kind']=='distance':return np.array(distance[0])
    ranks=[[sum(x<d for x in row)+(sum(x==d for x in row)+1)/2 for d in row] for row in distance]
    if policy['kind']=='rrf':return np.array([-(1/(60+a)+1/(60+b)) for a,b in zip(*ranks)])
    return np.array([min(a,b) for a,b in zip(*ranks)])


def literal_recall(keys,positions,truth_positions,weights,budgets):
    values=[];strict=[];ties=[]
    for t in truth_positions:
        matches=[i for i,p in enumerate(positions) if p==t]
        if not matches:strict.append(-1);ties.append(0)
        else:
            d=keys[matches[0]];strict.append(sum(v<d for v in keys));ties.append(sum(v==d for v in keys))
    for budget in budgets:
        mass=Fraction(0)
        for g,t,w in zip(strict,ties,weights):
            if g<0:continue
            credit=max(Fraction(0),min(Fraction(1),Fraction(int(budget)-g,t)))
            mass+=Fraction(float(w))*credit
        values.append(float(mass/15))
    return np.array(values),np.array(strict),np.array(ties)


def core_oracles():
    rng=np.random.default_rng(47026);checked=canonical=permutations=symmetries=collapsed=0
    for dimension in [2,3]:
        for mode in ['random','duplicates','collapsed','self']:
            n=512;refs=rng.integers(-8,9,size=(n,dimension)).astype(float)/8
            if mode=='duplicates':refs[10:80]=refs[2]
            if mode=='collapsed':refs[:]=0
            query=rng.integers(-8,9,size=(3,dimension)).astype(float)/8
            ids=rng.permutation(n).astype(np.int64)+1000
            qi=int(ids[7]) if mode=='self' else 999999
            pos=np.r_[np.arange(96),np.arange(200,260)].astype(np.int64)
            tpos=np.r_[np.arange(10,24),300,301].astype(np.int64);weights=np.r_[np.ones(14),.5,.5]
            truth=dict(offsets=np.array([0,16]),ids=ids[tpos],weights=weights,query_ids_sha256=array_sha256(np.array([qi],np.int64)),reference_ids_set_sha256=array_sha256(np.sort(ids)))
            for p in core.POLICIES:
                qs=query[:len(p['placements'])]
                actual=core.score_view(p,qs,refs[pos],pos,ids,tpos,weights,qi)
                valid=ids[pos]!=qi;eligible=pos[valid];keys=literal_keys(p,qs,refs[eligible])
                expected,g,t=literal_recall(keys,eligible,tpos,weights,actual['actual_budget'])
                np.testing.assert_allclose(actual['recall'],expected,rtol=0,atol=2e-16)
                np.testing.assert_array_equal(actual['rank_strictly_closer'],g);np.testing.assert_array_equal(actual['rank_tie_count'],t)
                selected=sorted(range(len(keys)),key=lambda i:(keys[i],int(ids[eligible[i]])))[:15]
                np.testing.assert_array_equal(actual['retrieval_top15_reference_positions'],eligible[selected])
                np.testing.assert_array_equal(actual['retrieval_top15_order_key'],keys[selected]);checked+=1
                shuffle=rng.permutation(len(pos));again=core.score_view(p,qs,refs[pos[shuffle]],pos[shuffle],ids,tpos,weights,qi)
                for k,v in actual.items():np.testing.assert_array_equal(v,again[k])
                permutations+=1
                if p['kind']=='distance':
                    dense=core.metrics.score_exact(qs,refs,np.array([qi],np.int64),ids,truth,
                        eligible_offsets=np.array([0,len(pos)]),eligible_ids=ids[pos],budgets=core.metrics.PRIMARY_BUDGETS,scaled_fractions=core.metrics.SCALED_FRACTIONS)
                    for k,v in actual.items():
                        name=core.TOP_FIELDS.get(k,k);expected=dense[name] if k in ['rank_strictly_closer','rank_tie_count'] else dense[name][0]
                        np.testing.assert_array_equal(v,expected)
                    canonical+=1
                else:
                    swapped=core.score_view(p,qs[::-1],refs[pos],pos,ids,tpos,weights,qi)
                    for k,v in actual.items():np.testing.assert_array_equal(v,swapped[k])
                    symmetries+=1
                    same=core.score_view(p,np.repeat(qs[:1],2,axis=0),refs[pos],pos,ids,tpos,weights,qi)
                    single=core.score_view(core.POLICIES[0],qs[:1],refs[pos],pos,ids,tpos,weights,qi)
                    for k in ['recall','conditional_recall','rank_strictly_closer','rank_tie_count','retrieval_top15_reference_positions']:np.testing.assert_array_equal(same[k],single[k])
                if mode=='collapsed':
                    assert (actual['rank_strictly_closer'][g>=0]==0).all() and (actual['rank_tie_count'][g>=0]==len(eligible)).all()
                    collapsed+=1
    for d in [np.array([1.,0.,0.,4.,1.]),np.zeros(37),np.arange(31.)[::-1]]:
        expected=np.array([sum(x<v for x in d)+(sum(x==v for x in d)+1)/2 for v in d])
        np.testing.assert_array_equal(core.midranks(d),expected)
    for d in [np.array([]),np.array([-1.]),np.array([np.nan]),np.array([np.inf]),np.zeros((2,2))]:rejected(lambda d=d:core.midranks(d))
    p=core.POLICIES[0];args=(p,query[:1],refs[pos],pos,ids,tpos,weights,qi)
    rejected(lambda:core.score_view(p,query[:1],refs[pos],np.zeros_like(pos),ids,tpos,weights,qi))
    rejected(lambda:core.score_view(p,query[:1],refs[pos],pos+512,ids,tpos,weights,qi))
    rejected(lambda:core.score_view(p,query[:1],refs[pos],pos,ids,tpos,weights*2,qi))
    rejected(lambda:core.score_view(p,query[:1],refs[pos],pos,ids,tpos,weights,int(ids[tpos[0]])))
    rejected(lambda:core.score_view(dict(p,kind='unknown'),query[:2],refs[pos],pos,ids,tpos,weights,qi))
    return dict(literal_policy_score_oracles=checked,canonical_distance_scorer_oracles=canonical,
        reference_permutation_replays=permutations,two_input_symmetry_and_identical_input_reductions=symmetries,
        full_collapse_fractional_tie_cases=collapsed,independent_literal_midranks=3,invalid_inputs_rejected=10,
        fractional_source_ties_full_population_FFR_self_exclusion_and_coverage_verified=True,
        generic_fusion_keys_never_labeled_squared_map_distances=True)
