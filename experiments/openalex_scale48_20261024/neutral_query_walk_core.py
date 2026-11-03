"""Bounded neutral continuation through exact owner-source rank regions."""
from . import query_racing_core as parent
from . import window_aware_query_core_v2 as proposals
from .query_lines_core import limits
from experiments.openalex_windows_20261024.query_geometry_core import full_scores
import numpy as np
import time

POLICIES=[dict(arm='halving8to4_replay',kind='control',sweeps=0,eligible=False),
    dict(arm='strict4',kind='strict',sweeps=4,eligible=False),
    dict(arm='neutral2',kind='neutral',sweeps=2,eligible=True),
    dict(arm='neutral4',kind='neutral',sweeps=4,eligible=True)]
ARMS=[p['arm'] for p in POLICIES]
SOURCE_ARMS=[p['arm'] for p in POLICIES if p['eligible']]


def choose(current,value,candidates,scores,neutral):
    current=np.asarray(current,np.float64);candidates=np.asarray(candidates,np.float64);scores=np.asarray(scores,np.float64)
    assert current.shape==(2,) and candidates.ndim==2 and candidates.shape[1]==2 and scores.shape==(len(candidates),)
    assert np.isfinite(value) and np.isfinite(current).all() and np.isfinite(candidates).all() and np.isfinite(scores).all()
    if not len(candidates):return None,0
    best=int(np.argmax(scores))
    if scores[best]>value:return best,2
    if neutral:
        allowed=np.flatnonzero(scores==value)
        if len(allowed):
            delta=candidates[allowed]-current;ds=delta[:,0]*delta[:,0]+delta[:,1]*delta[:,1];i=int(np.argmax(ds))
            if ds[i]>0:return int(allowed[i]),1
    return None,0


def walk(points,positive,initial,radius,lower,upper,neutral,sweeps=4):
    wall=time.perf_counter();cpu=time.process_time();current=np.asarray(initial,np.float64).copy();center=current.copy()
    value=float(full_scores(points,current[None],positive)[0]);initial_value=value;best=current.copy();best_value=value;best_step=0
    path=[current.copy()];path_proxy=[value];move_types=[];proposal_counts=[];snapshots={};neutral_moves=strict_moves=0
    for sweep in range(sweeps):
        for i in range(8):
            angle=np.pi*(i+.5*sweep)/8;direction=np.array([np.cos(angle),np.sin(angle)])
            lo,hi=limits(current,direction,center,radius,lower,upper);kind=0;count=0
            if hi-lo>1e-12*max(radius,1e-12):
                candidate,_=proposals.line_candidates(points,positive,current,direction,lo,hi);candidate=np.clip(candidate,lower,upper)
                scores=full_scores(points,candidate,positive);count=len(candidate);pick,kind=choose(current,value,candidate,scores,neutral)
                if pick is not None:
                    current=candidate[pick].copy();new=float(scores[pick]);assert new>=value
                    if kind==1:assert new==value;neutral_moves+=1
                    else:assert kind==2 and new>value;strict_moves+=1
                    value=new
                    if value>best_value:best=current.copy();best_value=value;best_step=len(path)
            path.append(current.copy());path_proxy.append(value);move_types.append(kind);proposal_counts.append(count)
            assert ((current>=lower)&(current<=upper)).all() and np.linalg.norm(current-center)<=radius+1e-9
        np.testing.assert_array_equal(full_scores(points,np.array(path),positive),path_proxy)
        assert best_value>=initial_value and value==best_value and np.all(np.diff(path_proxy)>=0)
        if best_value==initial_value:np.testing.assert_array_equal(best,initial)
        snapshots[sweep+1]=dict(coordinates=best.copy(),proxy=best_value,best_step=best_step,neutral_moves=neutral_moves,strict_moves=strict_moves,
            proposal_count=int(sum(proposal_counts)),sweeps=sweep+1,extra_search_cpu_seconds=time.process_time()-cpu,extra_search_wall_seconds=time.perf_counter()-wall)
    return dict(path=np.array(path),path_proxy=np.array(path_proxy),move_types=np.array(move_types,np.int64),proposal_counts=np.array(proposal_counts,np.int64),snapshots=snapshots)


def optimize(points,positive,initial,radius,lower,upper,owner_lower=None,owner_upper=None):
    if owner_lower is not None:assert (np.asarray(lower)>=owner_lower).all() and (np.asarray(upper)<=owner_upper).all()
    wall=time.perf_counter();cpu=time.process_time();replay=parent.optimize(points,positive,initial,radius,lower,upper,'halving8to4')
    base_cpu=time.process_time()-cpu;base_wall=time.perf_counter()-wall;start=replay['coordinates']
    strict=walk(points,positive,start,radius,lower,upper,False,4);neutral=walk(points,positive,start,radius,lower,upper,True,4)
    results={}
    for p in POLICIES:
        if p['kind']=='control':
            value=dict(coordinates=start.copy(),proxy=replay['proxy'],best_step=0,neutral_moves=0,strict_moves=0,proposal_count=0,sweeps=0,
                extra_search_cpu_seconds=0.,extra_search_wall_seconds=0.)
        else:value=dict((strict if p['kind']=='strict' else neutral)['snapshots'][p['sweeps']])
        value.update(source_gain=float(value['proxy']-replay['proxy']),inclusive_search_cpu_seconds=base_cpu+value['extra_search_cpu_seconds'],
            inclusive_search_wall_seconds=base_wall+value['extra_search_wall_seconds'])
        assert value['proxy']>=replay['proxy']
        if value['proxy']==replay['proxy']:np.testing.assert_array_equal(value['coordinates'],start)
        results[p['arm']]=value
    return dict(parent=replay,strict=strict,neutral=neutral,arms=results,parent_search_cpu_seconds=base_cpu,parent_search_wall_seconds=base_wall)
