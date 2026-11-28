"""Independent finite-pool stopping oracles and frozen R55 pool replay."""
import math
import numpy as np
from . import source_stopping_core as core
from . import request_budget_checks as previous
from . import qualify_exact_coalescing_core as tiny


def run():
    rng=np.random.default_rng(56026);oracle_checks=0;reversals=0;pool_replays=0;allocation_checks=0
    for mode in range(64):
        scores=rng.integers(0,9,8).astype(float)/64 if mode<32 else rng.random(8)
        if mode%8==0:scores[1:]=0
        populations=rng.integers(1,11,8);budget=int(populations[0]+rng.integers(1,int(populations[1:].sum())+1))
        candidates=[]
        for mask in range(1<<7):
            selected=np.array([0,*[j+1 for j in range(7) if mask>>j&1]],np.int32)
            payload=int(populations[selected].sum())
            if payload>budget:continue
            value=math.fsum(float(scores[j]) for j in selected)
            candidates.append((selected,selected.copy(),payload,value))
        incumbents=[candidates[0],candidates[-1]]
        pool=[(j%30,min(8,len(v[0])+(j%3==0)),(v[0],None,v[2],v[3])) for j,v in enumerate(candidates)]
        result,details=core.choose(pool,incumbents,float(scores[0]),lambda selected:selected.copy())
        reverse,rdetail=core.choose(pool[::-1],incumbents[::-1],float(scores[0]),lambda selected:selected.copy())
        assert details==rdetail
        upper=max(v[3] for v in candidates)
        for policy in core.POLICIES:
            arm=policy['arm']
            if policy['kind']=='fixed_request_cap':
                cap=policy['cap'];eligible=[v for v in incumbents if len(v[0])<=cap]+[v for _,k,v in pool if k<=cap]
                expected=min(eligible,key=lambda v:(-v[3],len(v[0]),v[2],tuple(v[0])))
            else:
                target=float(scores[0])+policy['fraction']*(upper-float(scores[0]))
                eligible=[v for v in candidates if v[3]>=target]
                expected=min(eligible,key=lambda v:(len(v[0]),-v[3],v[2],tuple(v[0])))
            np.testing.assert_array_equal(result[arm][0],expected[0]);np.testing.assert_array_equal(result[arm][1],expected[0]);oracle_checks+=1
            np.testing.assert_array_equal(result[arm][0],reverse[arm][0]);reversals+=1
    fine,_=previous.fixture();prepared=core.prepare(fine)
    for mode in range(12):
        scores=rng.random(6)
        if mode==0:scores[:]=0
        selected=np.array([0,1,2,3],np.int32);anchors=np.resize(np.arange(3),15)
        outcome=core.outcome(fine,selected,core.bulk.exact_cover(fine['tree'],selected),scores,anchors,0,1.)
        controls={a:outcome for a in core.CONTROLS}
        context=core.CANDIDATE_POOL(fine,prepared,scores,0,controls)
        old_result,old_detail=core.old.allocate_all(fine,prepared,scores,0,controls)
        candidates=[*context['incumbents']]
        for _,k,v in context['pool']:
            selected,_,payload,value=v;cover=core.bulk.exact_cover(fine['tree'],selected);assert len(cover)<=k
            candidates.append((selected,cover,payload,value))
        best=min(candidates,key=lambda v:(-v[3],len(v[1]),v[2],tuple(v[0])))
        np.testing.assert_array_equal(best[0],old_result['request_cap8_dense'][0])
        np.testing.assert_array_equal(best[1],old_result['request_cap8_dense'][1])
        assert best[3]==old_detail['request_cap8_dense']['selected_utility'];pool_replays+=1
        result,detail=core.allocate_all(fine,prepared,scores,0,controls)
        for policy in core.POLICIES:
            arm=policy['arm'];selected,cover=result[arm];d=detail[arm]
            assert np.isin([0,1],selected).all() and fine['populations'][selected].sum()<=outcome['loaded_references']
            assert len(cover)<=d['request_cap'] and d['selected_utility']>=d['source_target']
            if policy['kind']=='source_satisficing' and d['optional_source_gain_defined']:assert d['optional_retention_fraction']>=policy['fraction']-2e-15
            allocation_checks+=1
    tiny.rejects(lambda:core.choose([],[],0.,lambda x:x))
    tiny.rejects(lambda:core.choose(pool,incumbents,float('nan'),lambda x:x))
    return dict(independent_small_pool_policy_oracles=oracle_checks,reversed_pool_and_incumbent_checks=reversals,
        exact_frozen_R55_maximum_pool_replays=pool_replays,allocation_budget_owner_and_retention_checks=allocation_checks,
        source_zero_optional_gain_and_integer_ties=True,malformed_pool_rejections=2,shared_pool_prefix_statements=core.POOL_PREFIX_STATEMENTS)
