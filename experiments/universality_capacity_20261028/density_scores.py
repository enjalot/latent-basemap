"""Cost-admitted full-density profiles with current and fixed neighbor targets."""
from .common import *
from .jobs import spec, enqueue
from . import sources, profiles, density_truth, density_cpu, density_projections_v2, observed_training
import numpy as np
import sys, time, math

REG = ROOT/'registrations/U6-density-profiles-v1.json'


def inputs():
    from experiments.benchmark_20261019 import metrics, map_rank_tree, truth
    return [__file__, sources.__file__, profiles.__file__, density_truth.__file__,
            density_cpu.__file__, metrics.__file__, map_rank_tree.__file__, truth.__file__]


def register():
    immutable(REG, dict(status='registered', experiment_id='UC-U6-density-profiles-v1', created_utc=now(),
        campaign=bind(ROOT/'campaign.json'), sources=[bind(p) for p in inputs()],
        projection=bind(density_projections_v2.REG), truth=bind(density_truth.REG),
        roster='Both spaces; all four frozen support1M/4M by width1024/2048 models at650874 updates. All available frozen clean/serving tiers. No model selection from quality.',
        queries='256 calibration queries at clean1M for cost admission; then the same1024 frozen dev-density queries at every tier. Confirmation remains closed.',
        readouts=['Current reference-population source15 truth, recomputed at every R.',
                  'Original1M source15 targets ranked among R nested competitors. This is target competition, not global-R nearest-neighbor recovery.'],
        rank_execution='One exact rank pass on the union of both target lists, with half mass from each only as a valid internal envelope. Separate original target weights and CSR identities are restored for each reported readout. Qualification compares both with separate exhaustive oracle scores, including ties and self exclusion.',
        arithmetic='All density source truth is qualified CPU FP64 on canonical FP32 sources. Model coordinates use fixed4096 CPU FP32 projection; map ranks use qualified exact FP64 subtraction/tree pruning. Primary GPU numerical path remains separate.',
        profiles='B15/250/2000 and0.01/0.1/1 percent budgets, all tails/zero/coverage/loss decomposition, exact coordinate collision counts, normalized map radius, source-distance excess, inverse10/25/50/75/90 percent budgets.2000 family bootstrap intervals conditional on fixed fits.',
        cost_admission='Per-model clean1M calibration pilot; full1024-query wall forecast = max(1,pilot rank+scoring seconds)*4*(R/1M)*log2(max(2,R))/log2(1M)*2.5 +120 seconds. Includes dual target envelope, source gathers, profiles and contention allowance. Each tier admitted only if its full bound fits remaining time/CPU/memory/disk; no silent smaller query roster.',
        stopping='Exact qualification/identity/coverage/resource failures stop that stage. Separate per-tier outputs checkpoint progress. Resource-limited tiers remain unresolved; scientific gates unchanged.',
        promotion='Not assessed. Native2D retrieval density is not an application acceptance claim.'))
    enqueue(spec('13c-density-score-qualification',MODULE+'.density_scores',['qualify'],threads=2,memory=2,seconds=300,disk=.001,
        outputs=[ROOT/'reports/density-score-qualification-v1.json'],card='U0',experiment='UC-U6-density-profiles-v1',registration=REG,sources=inputs(),category='preparation'))
    for ds in ['openalex','monet']:
        for n in [4000000,1000000]:
            for w in [1024,2048]:
                name=f'{ds}-n{n}-w{w}'
                enqueue(spec('16a-density-cost-'+name,MODULE+'.density_scores',['pilot',ds,n,w],threads=4,memory=8,seconds=1800,disk=.005,
                    outputs=[ROOT/'reports'/('density-rank-cost-'+name+'-v1.json')],card='U6',experiment='UC-U6-density-profiles-v1',registration=REG,sources=inputs()),
                    [dict(path=str(ROOT/'reports/density-score-qualification-v1.json'),status='complete'),
                     dict(path=str(ROOT/'data'/ds/f'density-projections-v2-n{n}/complete.json'),status='complete')])
                enqueue(spec('16b-density-admit-'+name,MODULE+'.density_scores',['admit',ds,n,w],threads=1,memory=1,seconds=120,disk=.002,
                    outputs=[ROOT/'reports'/('density-rank-admission-'+name+'-v1.json')],card='U6',experiment='UC-U6-density-profiles-v1',registration=REG,sources=inputs()),
                    [dict(path=str(ROOT/'reports'/('density-rank-cost-'+name+'-v1.json')),status='complete')])


def bind_truth(arrays, qi, ri, record=None):
    from experiments.benchmark_20261019.truth import array_sha256
    value={k:arrays[k] for k in arrays}
    assert np.array_equal(value['query_ids'],qi)
    if record is not None:
        assert record['query_ids_sha256']==array_sha256(np.asarray(qi,np.int64))
        assert record['reference_ids_sha256']==array_sha256(np.asarray(ri,np.int64))
    value.update(query_ids_sha256=array_sha256(np.asarray(qi,np.int64)),reference_ids_set_sha256=array_sha256(np.sort(np.asarray(ri,np.int64))))
    return value


def envelope(current, fixed):
    assert current['query_ids_sha256']==fixed['query_ids_sha256']
    assert current['reference_ids_set_sha256']==fixed['reference_ids_set_sha256']
    offsets=[0];ids=[];weights=[];select=[[],[]];cursor=0
    for q in range(len(current['offsets'])-1):
        for j,tr in enumerate([current,fixed]):
            a,b=tr['offsets'][q:q+2];select[j].extend(range(cursor,cursor+b-a))
            ids.extend(tr['ids'][a:b]);weights.extend(tr['weights'][a:b]*.5);cursor+=b-a
        offsets.append(cursor)
    out=dict(current);out.update(offsets=np.asarray(offsets,np.int64),ids=np.asarray(ids,np.int64),weights=np.asarray(weights,np.float64))
    return out,[np.asarray(v,np.int64) for v in select]


def dual_scores(qm,rm,qi,ri,current,fixed):
    from experiments.benchmark_20261019 import metrics,map_rank_tree
    union,selection=envelope(current,fixed)
    rank=map_rank_tree.exact_map_rank_tree(qm,rm,qi,ri,union,dense_candidate_fraction=.1)
    results={}
    for key,tr,ix in zip(['current','fixed_1m_targets'],[current,fixed],selection):
        selected=dict(rank)
        for field in ['rank_strictly_closer','rank_tie_count']:selected[field]=rank[field][ix]
        results[key]=metrics.score_exact(qm,rm,qi,ri,tr,scaled_fractions=(.0001,.001,.01),rank_result=selected)
    return results,rank['dispatch']


def qualify():
    from experiments.benchmark_20261019 import metrics,truth
    x=np.tile(np.eye(4,dtype=np.float32),(16,1));ids=np.arange(len(x),dtype=np.int64);qi=ids[:4];q=x[:4]
    current=truth.build_truth(q,x,qi,ids,'cosine',k=15,chunk_rows=7)
    fixed=truth.build_truth(q,x[:32],qi,ids[:32],'cosine',k=15,chunk_rows=7)
    fixed['reference_ids_set_sha256']=current['reference_ids_set_sha256']
    rm=np.repeat(np.array([[0.,0.],[1.,0.],[0.,1.],[1.,1.]]),16,axis=0);qm=rm[:4]
    both,dispatch=dual_scores(qm,rm,qi,ids,current,fixed)
    for label,tr in [('current',current),('fixed_1m_targets',fixed)]:
        oracle=metrics.score_exact(qm,rm,qi,ids,tr,scaled_fractions=(.0001,.001,.01),chunk_rows=7)
        for k,v in oracle.items():
            if isinstance(v,np.ndarray) and v.dtype.kind in 'iufb':np.testing.assert_allclose(both[label][k],v,rtol=0,atol=0,equal_nan=True)
    immutable(ROOT/'reports/density-score-qualification-v1.json',dict(status='complete',registration=bind(REG),complete_boundary_ties=True,self_exclusion=True,
        dual_target_envelope_matches_two_exhaustive_oracles=True,dispatch=dispatch,completed_utc=now()))


def context(ds,n,w):
    prp=ROOT/'data'/ds/f'density-projections-v2-n{n}/complete.json';pr=read(prp);m=pr['models'][f'n{n}-w{w}']
    erp=ROOT/'data'/ds/'evaluation-v1/complete.json';er=read(erp);q=np.load(checked(er['queries']))
    qm=np.load(checked(m['queries']));rm=np.load(checked(m['serving_coordinates']),mmap_mode='r')
    mapping=np.load(checked(pr['clean_to_serving']),mmap_mode='r')
    return prp,m,erp,er,q,qm,rm,mapping


def pilot(ds,n,w):
    n,w=int(n),int(w);t=time.monotonic();prp,m,erp,er,q,qm,rm,mapping=context(ds,n,w)
    a=er['query_ranges']['calibration'][0];pos=np.arange(a,a+256);source=sources.Source(ds);role=source.role('reference_clean',1000000)
    costp=ROOT/'reports'/f'cpu-density-cost-{ds}-v1.json';cost=read(costp);tr=bind_truth(np.load(checked(cost['truth'])),q['ids'][pos],role.ids)
    start=time.monotonic();results,dispatch=dual_scores(qm[pos],rm[mapping[:1000000]],q['ids'][pos],role.ids,tr,tr)
    seconds=time.monotonic()-start
    immutable(ROOT/'reports'/f'density-rank-cost-{ds}-n{n}-w{w}-v1.json',dict(status='complete',experiment_id='UC-U6-density-profiles-v1',registration=bind(REG),dataset=ds,training_n=n,width=w,
        projection=bind(prp),truth=cost['truth'],queries=256,references=1000000,rank_and_dual_score_seconds=seconds,dispatch=dispatch,
        calibration_only=True,quality_not_used_for_admission=True,elapsed_seconds=time.monotonic()-t,completed_utc=now()))
    source.close()


def admit(ds,n,w):
    n,w=int(n),int(w);p=ROOT/'reports'/f'density-rank-cost-{ds}-n{n}-w{w}-v1.json';pilot=read(p);assert pilot['status']=='complete'
    trp=ROOT/'data'/ds/'density-truth-v1/complete.json';tr=read(trp);records=[]
    for key,record in tr['records'].items():
        refs=record['references'];policy=record['policy'];bound=math.ceil(max(1,pilot['rank_and_dual_score_seconds'])*4*(refs/1e6)*math.log2(max(2,refs))/math.log2(1e6)*2.5+120)
        name=f'{ds}-n{n}-w{w}-{policy}-r{refs}';reg=ROOT/'registrations'/f'U6-density-score-{name}-v1.json'
        immutable(reg,dict(status='admitted_for_resource_checked_queue',created_utc=now(),parent=bind(REG),calibration=bind(p),truth=bind(trp),dataset=ds,training_n=n,width=w,policy=policy,references=refs,
            full_stage_wall_bound_seconds=bound,threads=4,memory_gib=32 if refs>16000000 else 12,disk_gib=.03,selection='Frozen complete roster; forecast uses time only. Live scheduler rejects any bound that cannot fit before the analysis deadline.'))
        enqueue(spec('18-density-score-'+name,MODULE+'.density_scores',['score',ds,n,w,policy,refs],threads=4,memory=32 if refs>16000000 else 12,seconds=bound,disk=.03,
            outputs=[ROOT/'density-scores'/(name+'.json')],card='U6',experiment='UC-U6-density-profiles-v1',registration=reg,sources=inputs()),
            [dict(path=str(ROOT/'reports/density-score-qualification-v1.json'),status='complete')])
        records.append(dict(id=name,wall_bound_seconds=bound,registration=bind(reg)))
    immutable(ROOT/'reports'/f'density-rank-admission-{ds}-n{n}-w{w}-v1.json',dict(status='complete',calibration=bind(p),stages=records,completed_utc=now()))


def summarize(result,families):
    from experiments.benchmark_20261019 import metrics
    result['inverse_budget']=profiles.inverse_budgets(result);result['inverse_targets']=profiles.TARGETS
    s=metrics._summary(result);s['zero_recovery_fraction']=(result['recall']==0).mean(0).tolist()
    s['recall_uncertainty']=profiles.mean_intervals(result['recall'],families)
    iv=result['inverse_budget'];s['inverse_budget']=dict(targets=profiles.TARGETS.tolist(),quantile_levels=[.1,.5,.9,.95,.99],
        quantiles=np.quantile(iv,[.1,.5,.9,.95,.99],axis=0).tolist(),unreachable_fraction=(iv<0).mean(0).tolist())
    return s


def map_density(rm,rank):
    count=len(rm);total=np.zeros(2,np.float64);squares=0.;keys=np.empty(count,np.uint64)
    for a in range(0,count,1000000):
        x=np.asarray(rm[a:a+1000000],np.float32).copy();x[x==0]=0 # canonical signed zero
        total+=x.sum(0,dtype=np.float64);squares+=np.square(x.astype(np.float64)).sum();keys[a:a+len(x)]=x.view(np.uint64).reshape(-1)
    radius=math.sqrt(max(0,squares/count-float(np.square(total/count).sum())))
    _,counts=np.unique(keys,return_counts=True)
    return dict(references=count,rms_radius=radius,unique_coordinates=len(counts),collision_rows=int(counts[counts>1].sum()),largest_exact_collision=int(counts.max()),
        query_map15_radius_over_reference_rms_quantiles=np.quantile(np.sqrt(rank['map_top15_distance_squared'][:,-1])/max(radius,1e-30),[0,.1,.5,.9,.99,1]).tolist())


def score(ds,n,w,policy,refs):
    n,w,refs=int(n),int(w),int(refs);t=time.monotonic();r=read(REG)
    for b in r['sources']:checked(b)
    prp,m,erp,er,q,qm,allmap,mapping=context(ds,n,w);source=sources.Source(ds);role=source.role('reference_'+policy,refs)
    trp=ROOT/'data'/ds/'density-truth-v1/complete.json';trr=read(trp);pos=np.asarray(trr['query_pack_positions'],np.int64);qi=q['ids'][pos];ri=role.ids
    currec=trr['records'][f'{policy}-{refs}'];base=trr['records'][f'{policy}-1000000']
    current=bind_truth(np.load(checked(currec['arrays'])),qi,ri,currec)
    fixed=bind_truth(np.load(checked(base['arrays'])),qi,ri[:1000000],base)
    original_target_reference_hash=fixed['reference_ids_set_sha256'];fixed['reference_ids_set_sha256']=current['reference_ids_set_sha256']
    rm=allmap[:refs] if policy=='serving' else allmap[mapping[:refs]]
    start=time.monotonic();results,dispatch=dual_scores(qm[pos],rm,qi,ri,current,fixed);rank_seconds=time.monotonic()-start
    top=results['current']['map_top15_reference_positions'];assert np.all(top>=0)
    unique,inv=np.unique(top,return_inverse=True);x=role[unique].astype(np.float64);lookup=inv.reshape(top.shape);distance=np.empty(top.shape,np.float64)
    for i in range(len(qi)):
        xx=x[lookup[i]];query=q['vectors'][pos[i]].astype(np.float64)
        distance[i]=1-np.clip(np.sum(xx*query,axis=1)/(np.linalg.norm(xx,axis=1)*np.linalg.norm(query)),-1,1)
    out=ROOT/'density-scores';out.mkdir(exist_ok=True);name=f'{ds}-n{n}-w{w}-{policy}-r{refs}';summaries={};artifacts={}
    for label,tr in [('current',current),('fixed_1m_targets',fixed)]:
        result=results[label];result['top15_source_distance_excess']=np.maximum(distance-tr['cutoff'][:,None],0)
        result['query_ids']=qi;result['query_pack_positions']=pos;summaries[label]=summarize(result,q['families'][pos])
        path=out/(name+'-'+label+'.npz');np.savez_compressed(path,**{k:v for k,v in result.items() if isinstance(v,np.ndarray)});artifacts[label]=bind(path)
    density=map_density(rm,results['current'])
    immutable(out/(name+'.json'),dict(status='complete',experiment_id=r['experiment_id'],registration=bind(REG),dataset=ds,training_n=n,width=w,update=650874,dimension=2,
        reference_policy=policy,reference_rows=refs,projection=bind(prp),model=m['model'],fit=m['fit'],truth=bind(trp),evaluation=bind(erp),
        per_query=artifacts,readouts=summaries,density=density,map_rank_seconds=rank_seconds,dispatch=dispatch,
        fixed_targets=dict(source_reference_rows=1000000,source_reference_set_sha256=original_target_reference_hash,competitor_reference_set_sha256=current['reference_ids_set_sha256'],interpretation='Recovery of fixed1M targets among nested R competitors; not global-R nearest-neighbor recall.'),
        source_distance_arithmetic='FP64 rowwise cosine on canonical FP32 source vectors minus the declared CPU FP64 truth cutoff; tiny reduction differences can remain.',
        selected_source_rows=len(unique),validity='Qualified exact dual-target ranks, stable IDs, complete fractional ties and finite populations.',
        mechanism='Current-target changes and fixed-target competition are separate readouts.',utility='Full scoped profiles; no universal density threshold inferred.',promotion='Not assessed.',
        elapsed_seconds=time.monotonic()-t,completed_utc=now()))
    source.close()


if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
