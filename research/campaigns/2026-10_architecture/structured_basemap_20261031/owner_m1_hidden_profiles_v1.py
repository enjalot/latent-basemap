"""Registered M1 native/product and chart-feature diagnostics, complete distances."""
from pathlib import Path
import sys,time,traceback,gc
import numpy as np
from threadpoolctl import threadpool_limits
from .durable_common import bind,checked,read,write
from .owner_m1_cohorts_v1 import array
from .owner_m1_profiles_v1 import panel_data,finish_profile,summarize
from .owner_m4_truth_v1 import Rows
from .owner_r4_truth_v1 import bundle
from .architecture_profiles_v1 import score_from_rank
from .architecture_rank_v1 import truth_identity
from .architecture_truth_v1 import ordered_distances
from experiments.benchmark_20261019.truth import array_sha256


def empty_rank(data,qc,rc):
    qi,ri,qf,rf,truth=(data[k] for k in ('qi','ri','qf','rf','truth'));n=len(qi);nt=len(truth['ids'])
    return dict(rank_strictly_closer=np.full(nt,-1,np.int64),rank_tie_count=np.zeros(nt,np.int64),map_top15_reference_positions=np.full((n,15),-1,np.int64),map_top15_distance_squared=np.full((n,15),np.inf),eligible_reference_count=np.zeros(n,np.int64),query_ids_sha256=array_sha256(qi),reference_ids_set_sha256=array_sha256(np.sort(ri)),reference_ids_ordered_sha256=array_sha256(ri),truth_identity=truth_identity(truth),query_families_sha256=array_sha256(qf),reference_families_aligned_sha256=array_sha256(rf),query_charts_sha256=None if qc is None else array_sha256(qc),reference_charts_sha256=None if rc is None else array_sha256(rc),backend='m1-complete-native-or-feature-distance-row-scan-v1')

def consume(rank,q,distance,positions,target_positions,data):
    truth,ri=data['truth'],data['ri'];count=len(positions);rank['eligible_reference_count'][q]=count
    if count==0:return
    values=distance[positions];ordered=np.sort(values);lo,hi=truth['offsets'][q:q+2];target=target_positions[lo:hi];eligible=np.zeros(len(ri),bool);eligible[positions]=True;valid=eligible[target];t=distance[target[valid]]
    rank['rank_strictly_closer'][lo:hi][valid]=np.searchsorted(ordered,t,side='left');rank['rank_tie_count'][lo:hi][valid]=np.searchsorted(ordered,t,side='right')-np.searchsorted(ordered,t,side='left')
    k=min(15,count);cutoff=ordered[k-1];candidates=positions[values<=cutoff];top=candidates[np.lexsort((ri[candidates],distance[candidates]))[:k]];rank['map_top15_reference_positions'][q,:k]=top;rank['map_top15_distance_squared'][q,:k]=distance[top]

def qualify_scan():
    from .architecture_truth_v1 import build_truth
    from .architecture_compact_windows_v1 import point_window_rank
    rng=np.random.Generator(np.random.PCG64(27310051));ri=np.arange(171,dtype=np.int64);qi=np.r_[ri[:3],np.arange(1000,1014)].astype(np.int64);rf=ri//2;qf=np.r_[rf[:3],np.arange(2000,2014)].astype(np.int64);rc=ri%7;qc=np.r_[rc[:3],np.arange(14)%8].astype(np.int64)
    sr=rng.integers(-2,3,(171,4)).astype(np.float32);sq=np.r_[sr[:3],rng.integers(-2,3,(14,4)).astype(np.float32)];truth=build_truth(sq,sr,qi,ri,qf,rf,provenance={'fixture':'M1 native rank reduction'},query_batch_rows=17,reference_chunk_rows=171,maximum_tied_entries=3000);data=dict(qi=qi,ri=ri,qf=qf,rf=rf,truth=truth);positions=truth['ids'];cases=[]
    for dims in (2,3):
        rm=rng.integers(-2,3,(171,dims)).astype(np.float32);qm=np.r_[rm[:3],rng.integers(-2,3,(14,dims)).astype(np.float32)]
        for window in (False,True):
            qchart,rchart=(qc,rc) if window else (None,None);rank=empty_rank(data,qchart,rchart);args=dict(query_families=qf,reference_families=rf,query_charts=qchart,reference_charts=rchart)
            for q in range(len(qi)):
                valid=(ri!=qi[q])&(rf!=qf[q]);valid &= (rc==qc[q]) if window else True;consume(rank,q,ordered_distances(qm[q:q+1],rm)[0],np.flatnonzero(valid),positions,data)
            expected=point_window_rank(qm,rm,qi,ri,truth,**args)
            for k in ('rank_strictly_closer','rank_tie_count','map_top15_reference_positions','map_top15_distance_squared','eligible_reference_count'):
                if not np.array_equal(rank[k],expected[k]):raise AssertionError('M1 full-distance rank fixture disagrees: '+k)
            actual=score_from_rank(qi,ri,truth,rank,**args,budget_rounding_rule='ceil');reference=score_from_rank(qi,ri,truth,expected,**args,budget_rounding_rule='ceil')
            for k in ('coverage','recall','conditional_recall','eligible_but_missed'):
                if not np.array_equal(actual[k],reference[k],equal_nan=True):raise AssertionError('M1 full profile reduction fixture disagrees: '+k)
            cases.append(dict(dimensions=dims,window=window,exact_target_intervals_top15_profiles=True))
    return dict(cases=cases,source_map_ties=True,family_self_exclusions=True,empty_window=True)


def main(path):
    import torch
    from . import m1_geometry_batched_v1 as g
    spec=read(path);out=Path(spec['output']);(out/'retained').mkdir(parents=True,exist_ok=True);(out/'scratch').mkdir(exist_ok=True);start=time.monotonic();guard=threadpool_limits(1);torch.set_num_threads(1);torch.set_num_interop_threads(1);qs=rs=None
    try:
        fixture=qualify_scan();write(out/'retained/rank-qualification.json',fixture);data=panel_data(spec);science=read(checked(spec['scientific']));qi,ri,qf,rf,truth=(data[k] for k in ('qi','ri','qf','rf','truth'));n=len(qi);qs=Rows(data['qr'],np.arange(n));rs=Rows(data['rr']);qc=array(data['qt']['charts'])[:n];rc=array(data['rt']['charts']);order=np.argsort(ri,kind='stable');target_positions=order[np.searchsorted(ri[order],truth['ids'])];records={};all_positions=np.arange(len(ri));member_positions={int(c):np.flatnonzero(rc==c) for c in np.unique(qc)}
        def save(name,rank,charts):
            args=dict(query_families=qf,reference_families=rf,query_charts=qc if charts else None,reference_charts=rc if charts else None);profile=score_from_rank(qi,ri,truth,rank,**args,budget_rounding_rule='ceil');profile=finish_profile(profile,truth,qs,rs);profile['metric']='Registered nativeFP64 product geometry' if spec['mode']=='native' else 'OrderedFP64 subtraction/square/sum on declaredFP64/actualFP32 commonchart features';definition=next(x for x in science['source_truth_and_scoring']['source_hidden_tangent_profiles'] if x['id']==name);f=out/'retained'/name;f.mkdir();write(f/'profile.json',bundle(f/'profile.npz',profile));write(f/'summary.json',dict(definition=definition,populations=summarize(profile,data['masks']),scope='Surrogate diagnostic only, never actual3Ddisplay utility or promotion. CommonEeligibility, completefullsource truth andall6budgets/tails.'));records[name]=dict(profile=bind(f/'profile.json'),summary=bind(f/'summary.json'),definition=definition)
        if spec['mode']=='native':
            for arm in ('E32-scale','E32-radial','E16xH16'):
                qa=data['qt']['projection'][arm];ra=data['rt']['projection'][arm];qe=array(qa['e'])[:n].astype(np.float64);qv=array(qa['v'])[:n];re=array(ra['e']).astype(np.float64);rv=array(ra['v']);scalar=torch.tensor(qa['scalar'],dtype=torch.float64)
                if qa['scalar']!=ra['scalar']:raise ValueError('Native metric scalar mismatch')
                ranks=[empty_rank(data,None,None),empty_rank(data,qc,rc)]
                with torch.no_grad():
                    for q in range(n):
                        distance=np.empty(len(ri),np.float64)
                        for first in range(0,len(ri),32768):
                            last=min(len(ri),first+32768);count=last-first
                            with g.batch_checks():dist,_=g.hidden_squared(torch.from_numpy(qe[q]).expand(count,16),torch.from_numpy(qv[q]).expand(count,16),torch.from_numpy(re[first:last]),torch.from_numpy(rv[first:last]),scalar,arm)
                            distance[first:last]=dist.numpy()
                        if not np.isfinite(distance).all() or np.any(distance<0):raise ValueError('Native distance invalid')
                        valid=(ri!=qi[q])&(rf!=qf[q]);consume(ranks[0],q,distance,all_positions[valid],target_positions,data);pos=member_positions[int(qc[q])];consume(ranks[1],q,distance,pos[valid[pos]],target_positions,data)
                        if (q+1)%128==0:write(out/'progress.json',dict(mode=spec['mode'],arm=arm,queries=q+1,required=n,completed=list(records),elapsed_seconds=time.monotonic()-start))
                save(f'hidden-{arm}-all',ranks[0],False);save(f'hidden-{arm}-common-E-top1',ranks[1],True);del ranks,qe,qv,re,rv;gc.collect()
        elif spec['mode']=='feature':
            for head in ('E_scale','E_radial','H_log','H_tangent'):
                for precision,field in [('FP64-before-head-input-cast','features_FP64'),('actual-FP32-head-input-promoted-to-FP64','features')]:
                    qm=array(data['qt'][field][head])[:n];rm=array(data['rt'][field][head]);rank=empty_rank(data,qc,rc)
                    for q in range(n):
                        pos=member_positions[int(qc[q])];pos=pos[(ri[pos]!=qi[q])&(rf[pos]!=qf[q])];distance=np.full(len(ri),np.nan);distance[pos]=ordered_distances(qm[q:q+1],rm[pos])[0]
                        if not np.isfinite(distance[pos]).all() or np.any(distance[pos]<0):raise ValueError('Feature distance invalid')
                        consume(rank,q,distance,pos,target_positions,data)
                    name='feature-'+head.replace('_','-')+'-'+precision;save(name,rank,True);write(out/'progress.json',dict(mode=spec['mode'],completed=list(records),elapsed_seconds=time.monotonic()-start));del qm,rm,rank;gc.collect()
        else:raise ValueError('Unknown original diagnostic mode')
        expected=6 if spec['mode']=='native' else 8
        if len(records)!=expected:raise AssertionError('Original complete diagnostic roster required')
        write(out/'result.json',dict(status='complete',result=dict(qualification=fixture,profiles=records,panel=data['panel'],mode=spec['mode'],scientific=spec['scientific'],truth=bind(spec['truth_result']),routing=bind(spec['routing_result']),projection=bind(spec['evaluation_projection_result']),scope='Full native all/common distances or eightFP64/FP32 commonchart feature profiles. Allregisteredquery/reference members andcomplete ties, no approximate hiddenANN. Hiddengain is surrogate evidence only.'),elapsed_seconds=time.monotonic()-start))
    except BaseException as exc:write(out/'result.json',dict(status='failed',error=str(exc),traceback=traceback.format_exc(),scientific_rejection=False,elapsed_seconds=time.monotonic()-start));raise
    finally:
        for x in (qs,rs):
            if x is not None:x.close()
if __name__=='__main__':main(sys.argv[1])
