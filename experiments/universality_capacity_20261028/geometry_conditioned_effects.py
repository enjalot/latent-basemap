"""Prospective width/dimension effect profiles within frozen source strata."""
from .common import *
from .jobs import spec,enqueue
from . import contrasts,profiles,local_dimension,support_distance
import numpy as np
import sys,time

REG=ROOT/'registrations/U4-U5-geometry-conditioned-effects-v1.json'


def paths(ds,block):
    if block=='dimension':return [contrasts.score_path(ds,4000000,1024,650874,'clean',1000000,d) for d in [2,16]]
    if block=='large':return [contrasts.score_path(ds,1000000,2048,323102,'clean',1000000),ROOT/'large-scores'/f'{ds}-n1000000-w4096-u323102-clean-r1000000.json']
    raise ValueError(block)


def register():
    from experiments.benchmark_20261019 import metrics
    assert not REG.exists();files=[__file__,contrasts.__file__,profiles.__file__,local_dimension.__file__,support_distance.__file__,metrics.__file__]
    for ds in ['monet','openalex']:
        for block in ['dimension','large']:assert not paths(ds,block)[1].exists(),'Continuation must precede new endpoint quality outcomes'
    immutable(REG,dict(status='registered',experiment_id='UC-U4-U5-geometry-conditioned-effects-v1',created_utc=now(),campaign=bind(ROOT/'campaign.json'),sources=[bind(p) for p in files],
        question='Do native output dimension and additional network width help the same frozen source-geometry and support-distance groups?',
        hypotheses='If the 2D output restriction particularly harms geometrically complex neighborhoods, native16D may improve recovery more in higher local-dimension strata. A wider2D body may show a different pattern. Alternatively, both effects may track support distance, density or estimator scale, without isolating an intrinsic-dimension mechanism.',
        exposed_evidence='Core2D, local-dimension, support-distance and warning outcomes were exposed. Both native16D fit outcomes and both large-width endpoint quality outcomes are still unavailable at registration. This continuation is exploratory; source covariates are selected for an explicit plan question, not fresh confirmation.',
        roster='Both spaces independently. Native16D minus2D: small1024body,A4M,650874successfulupdates; extra width:4096minus2048,A1M,323102updates. All4096development queries and clean1M references. No averaging these two different support/work interventions into a shared effect.',
        strata='Reuse all six frozen local-dimension labelings (8192/16384 references by k15/64/256), both A1M/A4M support-distance quartile labelings, and all64 source regions. Calibration-only cutpoints and existing undefined labels stay unchanged. Every group retains count/coverage; groups under30queries retain no profile interval. No selected scale or favorable group.',
        estimands='For every group: both complete endpoint profiles and paired changes in all six recovery/zero axes, five mean inverse budgets and mean source-distance excess. Also high-minus-low quartile difference of the paired effect for all eight quartile labelings and all these axes. Regional extremes remain descriptive, not a new selected-group gate.',
        uncertainty='2000query-family resamples,seed271028. Within-stratum mean effects use the established conditional family bootstrap. High-minus-low effects jointly resample all development families, preserving any family shared across strata and both model outcomes; missing empty-bootstrap cells stop that interaction. No calibration-cut, reference-panel, fit/draw or simultaneous uncertainty.',
        identifiability='Native16D adds14350output parameters to the same small body and source/support/work recipe; actual adaptive sample paths can differ. The large comparison keeps support/work/output dimension fixed. Local dimension and support distance are observational source covariates; an interaction cannot prove causal intrinsic complexity. Different support/work blocks are interpreted separately.',
        controls='Common query/target/budget frame, source labels/evaluation/family identities, inherited calibration cutpoints, same-model zero-effect and shared-family high-low constant controls.',
        resources=dict(jobs=4,each_seconds=1200,threads=2,memory_gib=6,disk_gib=.025,max_cpu_core_hours_with_controllers=4.1,new_gpu_hours=0,new_storage_gib=.11),
        stopping='Each block depends only on its own completed producer profiles and frozen source strata. No new fit, source search, scale selection, confirmation or extension. Invalid identities/controls stop that block; uncompleted producer comparisons remain unresolved.',promotion='Not assessed.'))
    for ds in ['monet','openalex']:
        for block in ['dimension','large']:
            deps=paths(ds,block)+[ROOT/'reports'/f'local-dimension-profiles-{ds}-v1.json',ROOT/'reports'/f'support-distance-profiles-{ds}-v1.json',ROOT/'data'/ds/'source-regions-v1/complete.json']
            enqueue(spec('19v-geometry-conditioned-'+ds+'-'+block,MODULE+'.geometry_conditioned_effects',['run',ds,block],threads=2,memory=6,seconds=1200,disk=.025,
                outputs=[ROOT/'reports'/f'geometry-conditioned-effect-{ds}-{block}-v1.json'],card='U4' if block=='dimension' else 'U2',experiment='UC-U4-U5-geometry-conditioned-effects-v1',registration=REG,sources=files),
                [dict(path=str(p),status='complete') for p in deps])


def high_minus_low(values,families,labels,replicates=2000):
    """Whole-development family resamples preserve cross-stratum dependencies."""
    unique,inv=np.unique(families,return_inverse=True);rng=np.random.default_rng(271028)
    weights=rng.multinomial(len(unique),np.full(len(unique),1/len(unique)),size=replicates);means=[];draws=[]
    for level in [0,3]:
        mask=labels==level;assert mask.sum()>=30
        counts=np.bincount(inv[mask],minlength=len(unique));sums=np.zeros((len(unique),values.shape[1]));np.add.at(sums,inv[mask],values[mask])
        den=weights@counts;assert np.all(den>0),'Empty stratum in joint family bootstrap'
        means.append(values[mask].mean(0));draws.append((weights@sums)/den[:,None])
    return dict(mean=(means[1]-means[0]).tolist(),ci95_percentile=np.quantile(draws[1]-draws[0],[.025,.975],axis=0).T.tolist(),families=len(unique),replicates=replicates,
                scope='Joint whole-development family resampling for high-minus-low paired model effects; fixed source labels and fitted models.')


def qualify():
    labels=np.tile([0,3],40);families=np.repeat(np.arange(40),2);values=np.where(labels[:,None]==0,np.array([2.,0.]),np.array([5.,0.]))
    a=high_minus_low(values,families,labels,64);np.testing.assert_allclose(a['mean'],[3,0],rtol=0,atol=0);np.testing.assert_allclose(a['ci95_percentile'],[[3,3],[0,0]],rtol=0,atol=0)
    a=high_minus_low(np.zeros_like(values),families,labels,64);assert np.all(np.asarray(a['ci95_percentile'])==0)
    return dict(shared_family_constant_difference=True,identical_model_zero_effect=True)


def run(ds,block):
    from experiments.benchmark_20261019 import metrics
    from threadpoolctl import threadpool_limits
    started=time.monotonic()
    for b in read(REG)['sources']:checked(b)
    controls=qualify();pp=paths(ds,block);records,raw=contrasts.loaded(pp)
    lp=ROOT/'reports'/f'local-dimension-profiles-{ds}-v1.json';lr=read(lp);lid=np.load(checked(lr['strata']));pos=lid['query_pack_positions'];ids=lid['query_ids'];families=lid['families']
    assert len(ids)==4096;arrays=[profiles.subset(v,pos) for v in raw]
    assert all(np.array_equal(v['query_ids'],ids) for v in arrays)
    dp=ROOT/'reports'/f'support-distance-profiles-{ds}-v1.json';dr=read(dp);dist=np.load(checked(dr['per_query']))
    assert np.array_equal(dist['query_ids'],ids) and np.array_equal(dist['families'],families)
    rp=ROOT/'data'/ds/'source-regions-v1/complete.json';rr=read(rp);assert records[0]['evaluation']==records[1]['evaluation']==rr['evaluation']
    er=read(checked(rr['evaluation']));q=np.load(checked(er['queries']))
    assert np.array_equal(ids,q['ids'][pos]) and np.array_equal(families,q['families'][pos])
    assert np.array_equal(pos,np.arange(*er['query_ranges']['dev']))
    strata={k:lid[k] for k in lid.files if k.startswith('n')};strata.update({k:dist[k] for k in ['support1000000','support4000000']})
    strata['source_region']=np.load(checked(rr['artifacts']))['query_labels'][pos]
    value=np.stack([contrasts.features(a) for a in arrays],axis=1);delta=value[:,1]-value[:,0]
    names=['recall:'+str(v) for v in arrays[0]['budget_labels']]+['zero:'+str(v) for v in arrays[0]['budget_labels']]+['inverse:'+str(v) for v in profiles.TARGETS]+['mean_top15_source_excess']
    results={};interactions={}
    def effect(ci):return {key:dict(mean_change=float(ci['mean'][i]),ci95_percentile=ci['ci95_percentile'][i]) for i,key in enumerate(names)}
    with threadpool_limits(limits=2):
        for key,labels in dict(all_queries=np.zeros(len(ids),np.int8),**strata).items():
            levels=[0] if key=='all_queries' else range(64) if key=='source_region' else [-1,0,1,2,3]
            groups={}
            for level in levels:
                ix=np.flatnonzero(labels==level);entry=dict(queries=len(ix),query_fraction=len(ix)/len(ids),reported=len(ix)>=30)
                if len(ix)>=30:
                    endpoints=[]
                    for arr in arrays:
                        sub=profiles.subset(arr,ix);s=metrics._summary(sub);s['zero_recovery_fraction']=(sub['recall']==0).mean(0).tolist();s['recall_uncertainty']=profiles.mean_intervals(sub['recall'],families[ix])
                        s['inverse_budget']=dict(targets=profiles.TARGETS.tolist(),quantile_levels=[.1,.5,.9,.95,.99],matrix_orientation='quantile_by_target',quantiles=np.quantile(sub['inverse_budget'],[.1,.5,.9,.95,.99],axis=0).tolist());endpoints.append(s)
                    entry.update(endpoint_profiles=endpoints,paired_effect=effect(profiles.mean_intervals(delta[ix],families[ix])))
                groups[str(level)]=entry
            assert sum(g['queries'] for g in groups.values())==len(ids);results[key]=groups
            if key not in ['all_queries','source_region']:
                ok=all(np.count_nonzero(labels==level)>=30 for level in [0,3]);interactions[key]=dict(reported=ok)
                if ok:interactions[key].update(high_minus_low_effect=effect(high_minus_low(delta,families,labels)))
    ap=ROOT/'reports'/f'geometry-conditioned-effect-{ds}-{block}-v1.npz';np.savez_compressed(ap,query_ids=ids,families=families,query_pack_positions=pos,endpoint_features=value,paired_change=delta,**strata)
    immutable(ROOT/'reports'/f'geometry-conditioned-effect-{ds}-{block}-v1.json',dict(status='complete',experiment_id='UC-U4-U5-geometry-conditioned-effects-v1',registration=bind(REG),dataset=ds,block=block,
        profile_inputs=[bind(p) for p in pp],source_label_inputs=[bind(lp),bind(dp),bind(rp)],per_query=bind(ap),feature_order=names,results=results,quartile_interactions=interactions,controls=controls,
        validity='Common targets, dev IDs/families, evaluation roles and unchanged calibration-defined labels verified. Whole-family interaction controls passed.',
        mechanism='Conditional effect heterogeneity across source covariates; no causal intrinsic-dimension, source-coverage or full-capacity-limit identification.',
        utility='Both full endpoint profiles, all source strata and all paired profile changes remain visible. Width and native dimension have distinct support/work contexts.',promotion='Not assessed.',
        uncertainty='Conditional2000query-family intervals; within-stratum effects and joint whole-development high-minus-low interactions. No fit/draw, calibration-cut, reference-panel or simultaneous guarantee.',
        elapsed_seconds=time.monotonic()-started,completed_utc=now()))


if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
