"""Finite source-prefix agreement for existing halving endpoints."""
from . import query_racing_core as parent
from experiments.openalex_windows_20261024.query_geometry_core import distance,full_scores
import numpy as np
import time

POLICIES=[dict(arm='halving8to4_replay',kind='control',eligible=False),
    dict(arm='prefix090_tie',kind='prefix_geometric',p=.9,eligible=True),
    dict(arm='prefix098_tie',kind='prefix_geometric',p=.98,eligible=True),
    dict(arm='prefix_flat_tie',kind='prefix_flat',eligible=False)]
ARMS=[p['arm'] for p in POLICIES]
SOURCE_ARMS=[p['arm'] for p in POLICIES if p['eligible']]


def prefix_agreements(points,positive,queries):
    points=np.asarray(points,np.float64);positive=np.asarray(positive,np.float64);queries=np.asarray(queries,np.float64)
    assert points.ndim==queries.ndim==2 and points.shape[1]==queries.shape[1]==2 and len(points)>=15 and positive.shape==(15,2)
    assert all(np.isfinite(v).all() for v in [points,positive,queries])
    assert np.all(np.any(np.all(points[:,None,:]==positive[None,:,:],axis=2),axis=0))
    d=distance(points,queries);pd=distance(positive,queries);cutoffs=np.partition(d,np.arange(15),axis=1)[:,:15];agreement=[]
    for depth in range(1,16):
        cutoff=cutoffs[:,depth-1];strict=(d<cutoff[:,None]).sum(axis=1);ties=(d==cutoff[:,None]).sum(axis=1)
        assert (strict<depth).all() and (strict+ties>=depth).all()
        selected=pd[:,:depth]
        agreement.append(((selected<cutoff[:,None]).sum(axis=1)+(selected==cutoff[:,None]).sum(axis=1)*(depth-strict)/ties)/depth)
    result=np.stack(agreement,axis=1);assert ((result>=0)&(result<=1)).all()
    np.testing.assert_array_equal(result[:,-1],full_scores(points,queries,positive))
    return result


def utility(policy,prefixes):
    a=np.asarray(prefixes,np.float64);assert a.ndim==2 and a.shape[1]==15 and np.isfinite(a).all()
    if policy['kind']=='control':return a[:,-1].copy()
    if policy['kind']=='prefix_geometric':
        assert 0<policy['p']<1;weights=np.float64(policy['p'])**np.arange(15,dtype=np.float64)
    else:assert policy['kind']=='prefix_flat';weights=np.ones(15)
    weights=weights/weights.sum();return (a*weights[None,:]).sum(axis=1)


def select(policy,proxies,utilities):
    scores=np.asarray(proxies,np.float64);u=np.asarray(utilities,np.float64)
    assert scores.shape==u.shape and scores.ndim==1 and len(scores)>0 and np.isfinite(scores).all() and np.isfinite(u).all()
    assert scores[0]==scores.max()
    if policy['kind']=='control':return 0
    allowed=np.flatnonzero(scores==scores.max());assert allowed[0]==0
    return int(allowed[int(np.argmax(u[allowed]))])


def optimize(points,positive,initial,radius,lower,upper,owner_lower=None,owner_upper=None):
    if owner_lower is not None:assert (np.asarray(lower)>=owner_lower).all() and (np.asarray(upper)<=owner_upper).all()
    wall=time.perf_counter();cpu=time.process_time();replay=parent.optimize(points,positive,initial,radius,lower,upper,'halving8to4')
    base_cpu=time.process_time()-cpu;base_wall=time.perf_counter()-wall
    wall=time.perf_counter();cpu=time.process_time()
    bank=np.vstack([replay['coordinates'],initial,replay['first_coordinates'],replay['second_coordinates']])
    assert 4<=len(bank)<=18 and ((bank>=lower)&(bank<=upper)).all()
    prefixes=prefix_agreements(points,positive,bank);proxies=prefixes[:,-1].copy();assert proxies[0]==proxies.max()==replay['proxy']
    utilities={p['arm']:utility(p,prefixes) for p in POLICIES}
    prefix_cpu=time.process_time()-cpu;prefix_wall=time.perf_counter()-wall;results={}
    for p in POLICIES:
        wall=time.perf_counter();cpu=time.process_time();chosen=select(p,proxies,utilities[p['arm']])
        selection_cpu=time.process_time()-cpu;selection_wall=time.perf_counter()-wall
        results[p['arm']]=dict(coordinates=bank[chosen].copy(),proxy=float(proxies[chosen]),prefix_utility=float(utilities[p['arm']][chosen]),baseline_prefix_utility=float(utilities[p['arm']][0]),candidate=chosen,
            selection_cpu_seconds=selection_cpu,selection_wall_seconds=selection_wall,
            inclusive_search_cpu_seconds=base_cpu+(0. if p['kind']=='control' else prefix_cpu+selection_cpu),
            inclusive_search_wall_seconds=base_wall+(0. if p['kind']=='control' else prefix_wall+selection_wall))
    np.testing.assert_array_equal(results['halving8to4_replay']['coordinates'],replay['coordinates'])
    assert all(v['proxy']==replay['proxy'] for v in results.values())
    return dict(parent=replay,bank=bank,proxies=proxies,prefixes=prefixes,utilities=utilities,arms=results,
        parent_search_cpu_seconds=base_cpu,parent_search_wall_seconds=base_wall,prefix_bank_cpu_seconds=prefix_cpu,prefix_bank_wall_seconds=prefix_wall)
