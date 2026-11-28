"""Whole-source profiles for fixed shared-frame taper, with and without windows."""
from .common import *
from . import seam_taper as study
from .hierarchy_evaluate import measured_score
from .hierarchy_score_ids_v3 import canonical_subtruth
from .hierarchy_seams import features,summary
from experiments.universality_capacity_20261028 import profiles,observed_training,sources
from experiments.benchmark_20261019 import truth
import numpy as np
import time


def score(ds,population,model):
    start=time.monotonic();r=study.registry();assert population in study.POPULATIONS and model in study.MODELS
    out=study.directory(ds);projection=read(out/'projection.json');a=np.load(checked(projection['arrays']))
    fixed=population=='262144-fixed65536';tier=262144 if fixed else int(population)
    restricted=model.endswith('_window');kind=model.split('_')[0]
    qm=a['queries_'+kind];rm=a['reference_'+kind][:tier]
    qi=np.asarray(a['query_ids'],np.int64);ri=np.asarray(a['reference_ids'][:tier],np.int64)
    qo=a['query_owner'];ro=a['reference_owner'][:tier];families=a['query_families'][:4096]
    directory=study.parent.directory(ds)/('truth-fixed65536-at-262144' if fixed else f'truth-clean-{tier}')
    tr=observed_training.load_truth(directory);pilot=np.arange(4096,4352);positions=np.arange(4096)
    tick=time.monotonic();measured_score(qm[pilot],rm,qi[pilot],ri,canonical_subtruth(tr,pilot,qi[pilot]),qo[pilot],ro,restricted)
    pilot_seconds=time.monotonic()-tick;forecast=4*pilot_seconds*16+60;bound=study.score_seconds(population,model)
    tag=population+'-'+model
    immutable(out/(tag+'-cost-admission.json'),dict(status='admitted' if forecast<bound-(time.monotonic()-start) else 'resource_limited',
        registration=bind(study.REG),calibration_queries=256,pilot_seconds=pilot_seconds,forecast_remaining_seconds=forecast,stage_bound_seconds=bound,created_utc=now()))
    assert forecast<bound-(time.monotonic()-start)
    use=canonical_subtruth(tr,positions,qi[positions]);tick=time.monotonic()
    value=measured_score(qm[positions],rm,qi[positions],ri,use,qo[positions],ro,restricted);rank_seconds=time.monotonic()-tick
    source=sources.Source(ds);role=source.role('reference_clean',tier);assert np.array_equal(role.ids,ri)
    q,pos,ev=study.parent.atlas.query_pack(ds,study.parent.PARENT_REGISTRY());qx=q['vectors'][pos[:4096]]
    top=value['map_top15_reference_positions'];assert (top>=0).all();unique,inv=np.unique(top,return_inverse=True)
    x=role[unique];lookup=inv.reshape(top.shape);excess=np.empty(top.shape,np.float64)
    for i in range(4096):
        d=truth.source_distances(qx[i],x[lookup[i]],'cosine');excess[i]=np.maximum(np.asarray(d,np.float64)-float(use['cutoff'][i]),0)
    boundary=a['overview_margin'][:4096]<study.BANDWIDTH;last=a['overview_last_margin'][:4096]<study.BANDWIDTH
    value.update(query_ids=qi[:4096],query_families=families,query_owner=qo[:4096],boundary=boundary,last_boundary=last,
        original_source_boundary=a['query_boundary_margin'][:4096]<.1,top15_source_distance_excess=excess,inverse_budget=profiles.inverse_budgets(value))
    assert np.allclose(value['excluded_mass'][:,None]+value['eligible_but_missed']+value['recall'],1,atol=1e-12,rtol=0)
    if not restricted:assert np.allclose(value['coverage'],1,atol=1e-12,rtol=0)
    groups={}
    for name,ix in [('all',positions),('overview_boundary',np.flatnonzero(boundary)),('overview_interior',np.flatnonzero(~boundary)),('last_split_boundary',np.flatnonzero(last))]:
        if len(ix)>=30:
            v=summary(profiles.subset(value,ix));v['overview_window_cohorts']=v.pop('source_window_cohorts');groups[name]=v
    densities=[]
    for label in (range(16) if restricted else [-1]):
        ix=np.flatnonzero(ro==label) if restricted else np.arange(len(rm));z=np.asarray(rm[ix],np.float64)
        _,counts=np.unique(z,axis=0,return_counts=True)
        densities.append(dict(window=int(label),rows=len(z),rms_radius=float(np.sqrt(np.square(z-z.mean(0)).sum(1).mean())),
            unique_coordinates=len(counts),collision_rows=int(counts[counts>1].sum()),largest_collision=int(counts.max())))
    path=out/(tag+'.npz');np.savez_compressed(path,**{k:v for k,v in value.items() if isinstance(v,np.ndarray)})
    immutable(out/(tag+'.json'),dict(status='complete',registration=bind(study.REG),dataset=ds,population=population,model=model,
        queries=4096,references=tier,projection=bind(out/'projection.json'),per_query=bind(path),truth_manifest=bind(directory/'truth.json'),
        groups=groups,density=densities,rank_seconds=rank_seconds,source_pca_verified_rows=source.verified_rows,
        candidate_scope='Only the frozen overview owner window; full source mass retained.' if restricted else 'All references in the explicit shared root frame; no window filtering.',
        validity='Canonical identities, exact source/map ties, qualified rowwise taper and complete mass decomposition.',
        mechanism='The taper changes positions, not window membership or source truth. The aligned control accounts for shared-frame arithmetic before attributing changes to taper.',
        utility='Quality/coverage/tails/density must be weighed against separately measured path jumps and disclosed placement cost.',promotion='Not assessed',
        elapsed_seconds=time.monotonic()-start,completed_utc=now()))
    source.close()


def compare(ds,population):
    study.registry();out=study.directory(ds);old=study.parent.directory(ds)
    def current(model):return out/(population+'-'+model+'.json')
    pairs=[('taper_global',current('aligned_all'),current('tapered_all')),
           ('taper_window',current('aligned_window'),current('tapered_window')),
           ('aligned_vs_overview',old/(population+'-root_all.json'),current('aligned_all')),
           ('tapered_vs_overview',old/(population+'-root_all.json'),current('tapered_all')),
           ('frame_arithmetic_control',old/(population+'-local_window.json'),current('aligned_window')),
           ('candidate_filter_aligned',current('aligned_all'),current('aligned_window')),
           ('candidate_filter_tapered',current('tapered_all'),current('tapered_window'))]
    comparisons=[]
    for name,bp,ap in pairs:
        br,ar=read(bp),read(ap);b,a=[dict(np.load(checked(v['per_query']))) for v in (br,ar)]
        for key in ('query_ids','query_families','truth_offsets','truth_ids','truth_weights','budget_labels'):
            assert np.array_equal(b[key],a[key]),key
        if name in ('taper_global','taper_window','frame_arithmetic_control'):
            assert np.array_equal(b['coverage'],a['coverage']) and np.array_equal(b['eligible_reference_count'],a['eligible_reference_count'])
        c=profiles.mean_intervals(features(a)-features(b),a['query_families']);ci=np.asarray(c['ci95_percentile'])
        comparisons.append(dict(name=name,before=bind(bp),after=bind(ap),paired=c,
            useful_frontier=dict(useful_B15=bool(ci[0,0]>.005),B2000_guard=bool(ci[2,0]>=-.005),zero_B15_guard=bool(ci[6,1]<=.01))))
    immutable(out/(population+'-contrasts.json'),dict(status='complete',registration=bind(study.REG),dataset=ds,population=population,
        comparisons=comparisons,feature_order=['recall:'+str(v) for v in a['budget_labels']]+['zero:'+str(v) for v in a['budget_labels']]+['coverage','mean_source_excess']+['unreachable:'+str(v) for v in profiles.TARGETS]+['loaded_candidates'],
        scope='Paired conditional2000 query-family intervals at fixed fits/roles; pointwise, not simultaneous or fit/draw variability. Shared frame and candidate filtering are separate contrasts.',completed_utc=now()))


def density(ds):
    study.registry();out=study.directory(ds);comparisons=[]
    for model in study.MODELS:
        paths=[out/(pop+'-'+model+'.json') for pop in study.POPULATIONS]
        records=[read(p) for p in paths];small,current,fixed=[dict(np.load(checked(r['per_query']))) for r in records]
        for key in ('query_ids','query_families','truth_offsets','truth_ids','truth_weights'):
            assert np.array_equal(small[key],fixed[key]),key
        assert np.array_equal(small['coverage'],fixed['coverage'])
        assert np.all(fixed['rank_strictly_closer']>=small['rank_strictly_closer'])
        assert np.all(fixed['rank_tie_count']>=small['rank_tie_count'])
        assert np.all(fixed['recall'][:,:3]<=small['recall'][:,:3]+1e-12)
        for b,a,name,bp,ap in [(small,fixed,'fixed_target_competition',paths[0],paths[2]),(fixed,current,'target_change',paths[2],paths[1])]:
            comparisons.append(dict(model=model,name=name,before=bind(bp),after=bind(ap),paired=profiles.mean_intervals(features(a)-features(b),a['query_families'])))
    immutable(out/'density-contrasts.json',dict(status='complete',registration=bind(study.REG),dataset=ds,comparisons=comparisons,
        fixed_target_monotonicity=True,scope='The same frozen coordinates under growing competition; changing source targets and changing reference counts remain separate.',completed_utc=now()))


def movement(ds):
    r=study.registry();out=study.directory(ds);pr=read(out/'projection.json');a=np.load(checked(pr['arrays']))
    root=np.load(checked(read(checked(r['inputs'][ds]['global_fit']))['coordinates'])).astype(np.float64)
    rms=float(np.sqrt(np.square(root-root.mean(0)).sum(1).mean()))
    q,old,new=[a['queries_'+key][:4096].astype(np.float64) for key in ('root','aligned','tapered')]
    values=np.c_[np.linalg.norm(old-q,axis=1),np.linalg.norm(new-q,axis=1),np.linalg.norm(new-old,axis=1)]/rms
    alpha=a['queries_alpha'][:4096];assert np.allclose(values[:,1],alpha*values[:,0],atol=1e-6,rtol=1e-5)
    boundary=a['overview_margin'][:4096]<study.BANDWIDTH;groups={}
    for name,ix in [('all',np.arange(4096)),('overview_boundary',np.flatnonzero(boundary)),('overview_interior',np.flatnonzero(~boundary))]:
        if len(ix)>=30:groups[name]=dict(queries=len(ix),mean_intervals=profiles.mean_intervals(values[ix],a['query_families'][:4096][ix]),
            quantiles=np.quantile(values[ix],[.1,.5,.9,.95,.99],axis=0).T.tolist(),alpha_quantiles=np.quantile(alpha[ix],[.1,.5,.9,.95,.99]).tolist())
    path=out/'movement.npz';np.savez_compressed(path,query_ids=a['query_ids'][:4096],query_families=a['query_families'][:4096],displacement=values,alpha=alpha,overview_boundary=boundary)
    immutable(out/'movement.json',dict(status='complete',registration=bind(study.REG),dataset=ds,projection=bind(out/'projection.json'),per_query=bind(path),groups=groups,
        metric_order=['aligned_to_root_over_root_rms','tapered_to_root_over_root_rms','new_version_to_aligned_over_root_rms'],quantiles=[.1,.5,.9,.95,.99],
        scope='Residual shrinkage is guaranteed by construction. Utility requires the quality profiles and sampled source-path behavior; this alone does not establish seam success. New map-version drift differs from coordinate persistence under subsequent arrivals.',completed_utc=now()))
