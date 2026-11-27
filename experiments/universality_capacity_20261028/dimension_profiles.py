"""Qualified16D rank profiles; direct comparison uses identical2D-panel IDs."""
from .common import *
from .jobs import spec,enqueue
from . import sources,observed_training,dimension_projections,reference_truth,evaluation_roles,main_fits,profiles
from .profiles import TARGETS,inverse_budgets,subset,mean_intervals
import numpy as np
import sys,time

REG=ROOT/'registrations/U4-quality-profiles-v1.json'


def register():
    from experiments.benchmark_20261019 import metrics,map_rank_tree,truth
    inputs=[__file__,profiles.__file__,sources.__file__,observed_training.__file__,metrics.__file__,map_rank_tree.__file__,truth.__file__]
    immutable(REG,dict(status='registered',experiment_id='UC-U4-quality-profiles-v1',created_utc=now(),campaign=bind(ROOT/'campaign.json'),sources=[bind(p) for p in inputs],
        inherited_profile_contract=bind(profiles.REG),projection=bind(dimension_projections.REG),
        question='Does changing only the native output dimension improve the fixed-fit quality/cost profile against the same clean1M reference population?',
        scope='A4M/width1024/seed42, dimensions2 versus16, in both spaces at Wshort/dose/Wlong. Same exact reference truth and query roles. Query uncertainty is conditional; no fit/draw replication or display claim.',
        qualification='16D spatial-tree exact ranks must match exhaustiveFP64 scoring on self-exclusion and coordinate-collision fixtures before production.',
        forecast=dict(each_score_seconds_bound=3600,host_gib=8,disk_gib=.03)))
    enqueue(spec('08-d16-rank-qualification',MODULE+'.dimension_profiles',['qualify'],threads=2,memory=2,seconds=300,disk=.001,
        outputs=[ROOT/'reports/d16-rank-qualification-v1.json'],card='U0',experiment='UC-U4-quality-profiles-v1',registration=REG,sources=inputs,category='preparation'))
    for ds in ['openalex','monet']:
        for u in [main_fits.SHORT,round(main_fits.SHORT*2),main_fits.LONG]:
            name=f'{ds}-n4000000-w1024-u{u}-clean-r1000000'
            enqueue(spec('16-d16-score-'+name,MODULE+'.dimension_profiles',['score',ds,4000000,1024,u,'clean',1000000],threads=4,memory=8,seconds=3600,disk=.03,
                outputs=[ROOT/'dimension-scores'/(name+'.json')],card='U4',experiment='UC-U4-quality-profiles-v1',registration=REG,sources=inputs),
                [dict(path=str(ROOT/'reports/d16-rank-qualification-v1.json'),status='complete'),dict(path=str(ROOT/'data'/ds/'dimension-projections-v1/complete.json'),status='complete'),dict(path=str(ROOT/'data'/ds/'truth-clean-v1/complete.json'),status='complete')])


def qualify():
    from experiments.benchmark_20261019 import metrics,map_rank_tree,truth
    rng=np.random.default_rng(271028);x=rng.normal(size=(512,8)).astype(np.float32);ids=np.arange(512,dtype=np.int64)
    z=rng.normal(size=(512,16));z[32:50]=z[:18]
    tr=truth.build_truth(x[:32],x,ids[:32],ids,'cosine',k=15,chunk_rows=79)
    direct=metrics.score_exact(z[:32],z,ids[:32],ids,tr,scaled_fractions=(.0001,.001,.01),chunk_rows=79)
    rank=map_rank_tree.exact_map_rank_tree(z[:32],z,ids[:32],ids,tr)
    fast=metrics.score_exact(z[:32],z,ids[:32],ids,tr,scaled_fractions=(.0001,.001,.01),rank_result=rank)
    for key in ['recall','coverage','rank_strictly_closer','rank_tie_count','map_top15_reference_positions','map_top15_distance_squared']:
        assert np.array_equal(direct[key],fast[key]),key
    immutable(ROOT/'reports/d16-rank-qualification-v1.json',dict(status='complete',registration=bind(REG),exact_exhaustive_parity=True,self_exclusion_and_collisions=True,completed_utc=now()))


def score(ds,n,w,u,policy,refs):
    t=time.monotonic();n,w,u,refs=map(int,[n,w,u,refs]);r=read(REG)
    for b in r['sources']:checked(b)
    from experiments.benchmark_20261019 import metrics,map_rank_tree
    from experiments.benchmark_20261019.truth import source_distances
    name=f'{ds}-n{n}-w{w}-u{u}-{policy}-r{refs}';out=ROOT/'dimension-scores';out.mkdir(exist_ok=True)
    erp=ROOT/'data'/ds/'evaluation-v1/complete.json';er=read(erp);q=np.load(checked(er['queries']))
    prp=ROOT/'data'/ds/'dimension-projections-v1/complete.json';pr=read(prp);model=pr['models'][f'w{w}-u{u}']
    tp=ROOT/'data'/ds/f'truth-{policy}-v1/complete.json';trr=read(tp);pos=np.asarray(trr['query_pack_positions'],np.int64)
    tr=observed_training.load_truth(trr['records'][str(refs)]['directory'])
    qm=np.load(checked(model['coordinates']['queries']))[pos]
    rm=np.load(checked(model['coordinates']['reference_'+policy]),mmap_mode='r')[:refs]
    source=sources.Source(ds);role=source.role('reference_'+policy,refs);qi=q['ids'][pos];ri=role.ids
    rank_start=time.monotonic();rank=map_rank_tree.exact_map_rank_tree(qm,rm,qi,ri,tr)
    result=metrics.score_exact(qm,rm,qi,ri,tr,scaled_fractions=(.0001,.001,.01),rank_result=rank)
    rank_seconds=time.monotonic()-rank_start
    top=result['map_top15_reference_positions'];assert np.all(top>=0)
    unique,inv=np.unique(top,return_inverse=True);x=role[unique];lookup=inv.reshape(top.shape);excess=np.empty(top.shape,np.float64)
    for i in range(len(qi)):
        d=source_distances(q['vectors'][pos[i]],x[lookup[i]],'cosine')
        excess[i]=np.maximum(d.astype(np.float64)-float(tr['cutoff'][i]),0)
    result['top15_source_distance_excess']=excess;result['inverse_budget']=inverse_budgets(result)
    result['inverse_targets']=TARGETS;result['query_ids']=qi;result['query_pack_positions']=pos
    arrpath=out/(name+'.npz');np.savez_compressed(arrpath,**{k:v for k,v in result.items() if isinstance(v,np.ndarray)})
    group_summaries={};groups={}
    for label,(a,b) in er['query_ranges'].items():
        ix=np.flatnonzero((pos>=a)&(pos<b))
        if len(ix):groups[label]=ix
    groups['dense_dev']=np.flatnonzero(np.isin(pos,q['dense_positions']))
    cohort_path=ROOT/'data'/ds/'source-regions-v1/complete.json';cohort=None
    if cohort_path.exists():
        cr=read(cohort_path)
        if cr['status']=='complete':cohort=np.load(checked(cr['artifacts']))['query_labels'][pos]
    for label,ix in groups.items():
        if not len(ix):continue
        sub=subset(result,ix);rec=sub['recall'];iv=sub['inverse_budget'];summary=metrics._summary(sub)
        summary['zero_recovery_fraction']=(rec==0).mean(0).tolist()
        summary['recall_uncertainty']=mean_intervals(rec,q['families'][pos[ix]])
        summary['inverse_budget']=dict(targets=TARGETS.tolist(),quantile_levels=[.1,.5,.9,.95,.99],
            quantiles=np.quantile(iv,[.1,.5,.9,.95,.99],axis=0).T.tolist(),unreachable_fraction=(iv<0).mean(0).tolist())
        if cohort is not None:
            summaries=metrics.score_cohorts(sub,cohort[ix],min_queries=30)
            summary['source_regions']=summaries
        group_summaries[label]=summary
    center=np.mean(rm,axis=0,dtype=np.float64);radius=float(np.sqrt(np.mean(np.sum((np.asarray(rm,dtype=np.float64)-center)**2,axis=1))))
    _,counts=np.unique(rm,axis=0,return_counts=True)
    density=dict(references=refs,rms_radius=radius,unique_coordinates=int(len(counts)),collision_rows=int(counts[counts>1].sum()),
        largest_exact_collision=int(counts.max()),query_map15_radius_over_reference_rms_quantiles=np.quantile(np.sqrt(result['map_top15_distance_squared'][:,-1])/max(radius,1e-30),[0,.1,.5,.9,.99,1]).tolist())
    immutable(out/(name+'.json'),dict(status='complete',experiment_id=r['experiment_id'],registration=bind(REG),dataset=ds,
        training_n=n,width=w,dimension=16,update=u,reference_policy=policy,reference_rows=refs,model=model['model'],fit=model['fit'],
        projection=bind(prp),truth=bind(tp),evaluation=bind(erp),per_query=bind(arrpath),groups=group_summaries,density=density,
        selected_source_rows_for_false_neighbor_diagnostics=len(unique),source_excess_arithmetic='Inherited CPU FP32 rowwise cosine minus CUDA FP32 truth cutoff, clipped at zero; arithmetic recorded separately.',
        source_cohorts=bind(cohort_path) if cohort is not None else None,map_rank_seconds=rank_seconds,
        validity='Exact rank/tie and source identity gates passed; full fractional coverage retained.',
        mechanism='Individual endpoint only; matched contrasts and learning curves are analyzed separately.',
        utility='Full scoped profile retained without a single composite score.',promotion='Not assessed in this exploratory batch.',
        elapsed_seconds=time.monotonic()-t,completed_utc=now()))
    source.close()


if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
