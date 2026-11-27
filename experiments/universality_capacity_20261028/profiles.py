"""Exact low-dimensional quality, tail, density and inverse-budget profiles."""
from .common import *
from .jobs import spec,enqueue
from . import sources,observed_training,projections,reference_truth,evaluation_roles,main_fits
import numpy as np
import sys,time

REG=ROOT/'registrations/U2-quality-profiles-v1.json'
TARGETS=np.array([.1,.25,.5,.75,.9])
FLAT={'truth_ids','truth_weights','rank_strictly_closer','rank_tie_count','rank_min_one_based','rank_max_one_based'}


def inverse_budgets(result):
    nq=len(result['coverage']);out=np.empty((nq,len(TARGETS)),np.int64)
    for q in range(nq):
        lo,hi=result['truth_offsets'][q:q+2];g=result['rank_strictly_closer'][lo:hi];ties=result['rank_tie_count'][lo:hi];w=result['truth_weights'][lo:hi]
        good=g>=0;g,ties,w=g[good],ties[good],w[good];nr=int(result['eligible_reference_count'][q])
        for j,target in enumerate(TARGETS):
            if w.sum()/15+1e-12<target:out[q,j]=-1;continue
            a,b=0,nr
            while a<b:
                mid=(a+b)//2;recall=float(np.dot(w,np.clip((mid-g)/ties,0,1))/15)
                if recall+1e-12>=target:b=mid
                else:a=mid+1
            out[q,j]=a
    return out


def subset(result,idx):
    idx=np.asarray(idx,np.int64);nq=len(result['coverage'])
    parts=[np.arange(result['truth_offsets'][q],result['truth_offsets'][q+1]) for q in idx]
    flat=np.concatenate(parts) if len(parts) else np.empty(0,np.int64)
    value={}
    for k,v in result.items():
        if k=='truth_offsets':value[k]=np.r_[0,np.cumsum([len(p) for p in parts])].astype(np.int64)
        elif k in FLAT:value[k]=v[flat]
        elif isinstance(v,np.ndarray) and v.ndim>0 and len(v)==nq:value[k]=v[idx]
        else:value[k]=v
    return value


def mean_intervals(values,groups,replicates=2000):
    values=np.asarray(values,np.float64);_,inv=np.unique(groups,return_inverse=True);units=int(inv.max())+1
    sums=np.zeros((units,values.shape[1]));np.add.at(sums,inv,values);counts=np.bincount(inv,minlength=units)
    rng=np.random.default_rng(271028);draws=[]
    for begin in range(0,replicates,50):
        ix=rng.integers(0,units,(min(50,replicates-begin),units))
        draws.append(sums[ix].sum(1)/counts[ix].sum(1)[:,None])
    return dict(mean=values.mean(0).tolist(),ci95_percentile=np.quantile(np.concatenate(draws),[.025,.975],axis=0).T.tolist(),
        families=units,replicates=replicates,scope='Conditional family bootstrap for these fixed fits and query role; not fit/draw variability or simultaneous intervals.')


def register():
    from experiments.benchmark_20261019 import metrics,map_rank_tree,truth
    inputs=[__file__,sources.__file__,observed_training.__file__,metrics.__file__,map_rank_tree.__file__,truth.__file__]
    immutable(REG,dict(status='registered',experiment_id='UC-U2-quality-profiles-v1',created_utc=now(),
        campaign=bind(ROOT/'campaign.json'),evaluation=bind(evaluation_roles.REG),projections=bind(projections.REG),truth=bind(reference_truth.REG),sources=[bind(p) for p in inputs],
        metric_contract='Qualified exact FP64 map ranks via spatial-tree pruning with exact reranking. Full source/map cutoff ties retained fractionally. B15/B250/B2000 and 0.01/0.1/1 percent budgets, coverage/excluded/eligible-missed decomposition, p05/p50/p95 recovery and zero fractions. Tied ranks are intervals, never silently averaged.',
        inverse_budget='Smallest integer inspection budget whose fractional expected recovery reaches 10/25/50/75/90 percent, found by monotone binary search over exact rank intervals. -1 explicitly denotes an unreachable target.',
        false_neighbors='Stable-ID-selected map top15: source cosine distance minus the exact source15 cutoff, clipped at zero. Compute bounded selected source gathers using the qualified reader and inherited CPU FP32 rowwise cosine arithmetic; source truth remains declared CUDA FP32. Record arithmetic distinction.',
        uncertainty='2000 family bootstrap resamples, seed271028, conditional on fixed models/roles. Main preregistered model contrasts receive separate paired intervals. No simultaneous-inference or fit-robustness claim.',
        cohorts='Separate dev/fitted-A/fitted-B/fitted-C/calibration populations. Fixed1024 dev density subset. Optional source-region summaries use only the frozen calibration-defined region assignment; absence never blocks core scoring.',
        forecast=dict(each_score_cpu_core_hours_bound=2.5,host_gib=8,disk_gib=.03),
        scope='Exploratory profiles, not promotion. Reference-clean and serving populations have different estimands. Work-limited or invalid comparisons remain unresolved.'))
    enqueue(spec('08-profile-qualification',MODULE+'.profiles',['qualify'],threads=2,memory=2,seconds=300,disk=.001,
        outputs=[ROOT/'reports/profile-qualification-v1.json'],card='U0',experiment='UC-U2-quality-profiles-v1',registration=REG,sources=inputs,category='preparation'))
    for ds in ['openalex','monet']:
        for n in [1000000,4000000]:
            updates=sorted(set([main_fits.SHORT,round(main_fits.SHORT*n/2000000),main_fits.LONG]))
            for w in [1024,2048]:
                for u in updates:
                    for policy in ['clean','serving']:
                        for refs in [1000000,4000000]:
                            name=f'{ds}-n{n}-w{w}-u{u}-{policy}-r{refs}'
                            enqueue(spec('16-score-'+name,MODULE+'.profiles',['score',ds,n,w,u,policy,refs],threads=4,memory=8,seconds=1800,disk=.03,
                                outputs=[ROOT/'scores'/(name+'.json')],card='U2',experiment='UC-U2-quality-profiles-v1',registration=REG,sources=inputs),
                                [dict(path=str(ROOT/'reports/profile-qualification-v1.json'),status='complete'),
                                 dict(path=str(ROOT/'data'/ds/f'projections-n{n}-v1/complete.json'),status='complete'),
                                 dict(path=str(ROOT/'data'/ds/f'truth-{policy}-v1/complete.json'),status='complete')])


def qualify():
    r=dict(coverage=np.ones(2),truth_offsets=np.array([0,1,2]),rank_strictly_closer=np.array([0,10]),
        rank_tie_count=np.array([32,1]),truth_weights=np.array([15.,15.]),eligible_reference_count=np.array([32,32]))
    a=inverse_budgets(r);assert np.array_equal(a[0],np.ceil(32*TARGETS).astype(np.int64));assert np.all(a[1]==11)
    r['truth_ids']=np.array([10,11]);s=subset(r,[1]);assert np.array_equal(s['truth_offsets'],[0,1]) and s['truth_ids'][0]==11
    ci=mean_intervals(np.ones((8,6)),np.repeat(np.arange(4),2),replicates=100)
    assert np.all(np.asarray(ci['ci95_percentile'])==1)
    immutable(ROOT/'reports/profile-qualification-v1.json',dict(status='complete',registration=bind(REG),
        exact_tied_inverse_budget=True,query_and_flat_truth_subset_alignment=True,family_bootstrap_constant_control=True,completed_utc=now()))


def score(ds,n,w,u,policy,refs):
    t=time.monotonic();n,w,u,refs=map(int,[n,w,u,refs]);r=read(REG)
    for b in r['sources']:checked(b)
    from experiments.benchmark_20261019 import metrics,map_rank_tree
    from experiments.benchmark_20261019.truth import source_distances
    name=f'{ds}-n{n}-w{w}-u{u}-{policy}-r{refs}';out=ROOT/'scores';out.mkdir(exist_ok=True)
    erp=ROOT/'data'/ds/'evaluation-v1/complete.json';er=read(erp);q=np.load(checked(er['queries']))
    prp=ROOT/'data'/ds/f'projections-n{n}-v1/complete.json';pr=read(prp);model=pr['models'][f'w{w}-u{u}']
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
        training_n=n,width=w,update=u,reference_policy=policy,reference_rows=refs,model=model['model'],fit=model['fit'],
        projection=bind(prp),truth=bind(tp),evaluation=bind(erp),per_query=bind(arrpath),groups=group_summaries,density=density,
        selected_source_rows_for_false_neighbor_diagnostics=len(unique),source_excess_arithmetic='Inherited CPU FP32 rowwise cosine minus CUDA FP32 truth cutoff, clipped at zero; arithmetic recorded separately.',
        source_cohorts=bind(cohort_path) if cohort is not None else None,map_rank_seconds=rank_seconds,
        validity='Exact rank/tie and source identity gates passed; full fractional coverage retained.',
        mechanism='Individual endpoint only; matched contrasts and learning curves are analyzed separately.',
        utility='Full scoped profile retained without a single composite score.',promotion='Not assessed in this exploratory batch.',
        elapsed_seconds=time.monotonic()-t,completed_utc=now()))
    source.close()


if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
