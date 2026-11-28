"""Literal move rules, score paths, matched strict continuation and prefix checks."""
from . import neutral_query_walk_core as core
import numpy as np


def literal(points,positive,q):
    distances=[sum((float(a)-float(b))**2 for a,b in zip(p,q)) for p in points];result=0.
    for p in positive:
        d=sum((float(a)-float(b))**2 for a,b in zip(p,q));strict=sum(v<d for v in distances);ties=sum(v==d for v in distances)
        assert ties>0;result+=min(1.,max(0.,(15-strict)/ties))
    return result/15


def same_walk(a,b):
    for key in ['path','path_proxy','move_types','proposal_counts']:np.testing.assert_array_equal(a[key],b[key])
    for step,record in a['snapshots'].items():
        for k,v in record.items():
            if k not in ['extra_search_cpu_seconds','extra_search_wall_seconds']:np.testing.assert_array_equal(v,b['snapshots'][step][k])


def core_oracles():
    rng=np.random.default_rng(63026);decisions=path_checks=prefix_checks=strict_checks=0
    for _ in range(256):
        current=rng.normal(size=2);candidate=rng.integers(-2,3,(16,2)).astype(float);candidate[0]=current;scores=rng.integers(0,16,16)/15;value=float(rng.integers(0,16)/15)
        for neutral in [False,True]:
            better=[i for i,s in enumerate(scores) if s>value]
            equal=[i for i,s in enumerate(scores) if s==value and np.any(candidate[i]!=current)]
            if better:expected=min(better,key=lambda i:(-scores[i],i));kind=2
            elif neutral and equal:expected=min(equal,key=lambda i:(-sum(float(x-y)**2 for x,y in zip(candidate[i],current)),i));kind=1
            else:expected=None;kind=0
            assert core.choose(current,value,candidate,scores,neutral)==(expected,kind);decisions+=1
    fixtures=[]
    for seed in [1,7,42]:
        rr=np.random.default_rng(seed)
        for mode in ['random','grid','line','coincident']:
            points=rr.uniform(.1,.9,(64,2))
            if mode=='grid':points=rr.integers(1,8,(64,2)).astype(float)/8
            if mode=='line':points[:,1]=.5
            if mode=='coincident':points[:]=.5
            positive=points[:15];initial=positive[0].copy();lo=np.zeros(2);hi=np.ones(2);radius=0. if seed==1 else .15
            args=(points,positive,initial,radius,lo,hi);result=core.optimize(*args);start=result['parent']['coordinates']
            for name in ['strict','neutral']:
                w=result[name];assert len(w['path'])==33 and len(w['move_types'])==32
                for i,q in enumerate(w['path']):
                    np.testing.assert_allclose(w['path_proxy'][i],literal(points,positive,q),rtol=0,atol=2e-15);path_checks+=1
                    assert ((q>=lo)&(q<=hi)).all() and np.linalg.norm(q-start)<=radius+1e-9
                delta=np.diff(w['path_proxy']);assert (delta>=0).all() and (delta[w['move_types']==1]==0).all() and (delta[w['move_types']==2]>0).all()
                assert (w['move_types']!=1).all() if name=='strict' else True
                for step,v in w['snapshots'].items():
                    prefix=w['path_proxy'][:step*8+1];first=int(np.argmax(prefix));np.testing.assert_array_equal(v['coordinates'],w['path'][first]);assert v['best_step']==first
            stages,values,count=core.proposals.improve(points,positive,start,start,radius,lo,hi,sweeps=4,directions=8)
            np.testing.assert_array_equal(stages,result['strict']['path'][8::8]);np.testing.assert_array_equal(values,result['strict']['path_proxy'][8::8]);assert count==result['strict']['snapshots'][4]['proposal_count'];strict_checks+=1
            short=core.walk(points,positive,start,radius,lo,hi,True,2);long=result['neutral']
            for k in ['path','path_proxy']:np.testing.assert_array_equal(short[k],long[k][:17])
            for k in ['move_types','proposal_counts']:np.testing.assert_array_equal(short[k],long[k][:16])
            for k,v in short['snapshots'][2].items():
                if k not in ['extra_search_cpu_seconds','extra_search_wall_seconds']:np.testing.assert_array_equal(v,long['snapshots'][2][k])
            prefix_checks+=1;fixtures.append((args,result))
    for args,before in fixtures[::-1]:
        after=core.optimize(*args)
        for name in ['strict','neutral']:same_walk(before[name],after[name])
    return dict(literal_move_choices=decisions,literal_accepted_path_score_checks=path_checks,exact_strict4_qualified_R48_replays=strict_checks,
        independent_two_four_sweep_prefix_replays=prefix_checks,reversed_request_replays=len(fixtures),monotone_paths_first_best_and_unchanged_fallback_checked=True,
        coincident_duplicate_line_zero_radius_and_owner_trust_bounds_checked=True)
