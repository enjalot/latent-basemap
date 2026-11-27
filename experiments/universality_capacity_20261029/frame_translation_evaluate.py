"""Whole-source profiles for fixed chart translations, with and without windows."""
from .common import *
from . import frame_translation as study
from .hierarchy_evaluate import measured_score
from .hierarchy_score_ids_v3 import canonical_subtruth
from .hierarchy_seams import features,summary
from experiments.universality_capacity_20261028 import profiles,observed_training,sources
from experiments.benchmark_20261019 import truth
import numpy as np
import time


def compare(ds,population):
    r=study.registry();out=study.directory(ds);comparisons=[];missing=[]
    for arm in study.ARMS:
        for scope in ('all','window'):
            candidate=out/(population+'-'+arm+'_'+scope+'.json')
            if not candidate.exists():
                missing.append(dict(name=arm+'_'+scope,path=str(candidate),status='unresolved_unavailable_profile'));continue
            before=r['inputs'][ds]['baselines'][population]['aligned_'+scope];after=bind(candidate)
            br,ar=[read(checked(p)) for p in (before,after)];b,a=[dict(np.load(checked(v['per_query']))) for v in (br,ar)]
            assert br['truth_manifest']==ar['truth_manifest']
            for key in ('query_ids','query_families','query_owner','truth_offsets','truth_ids','truth_weights','budget_labels','coverage','eligible_reference_count'):
                assert np.array_equal(b[key],a[key]),key
            delta=features(a)-features(b);cohorts={'all':np.arange(4096),'boundary':np.flatnonzero(a['boundary']),
                'interior':np.flatnonzero(~a['boundary']),'last_split_boundary':np.flatnonzero(a['last_boundary'])}
            cohorts.update({f'window_{label}':np.flatnonzero(a['query_owner']==label) for label in range(16)})
            groups={key:profiles.mean_intervals(delta[ix],a['query_families'][ix]) for key,ix in cohorts.items() if len(ix)>=30}
            ci=np.asarray(groups['all']['ci95_percentile'])
            comparisons.append(dict(name=arm+'_'+scope,before=before,after=after,groups=groups,
                useful_frontier=dict(useful_B15=bool(ci[0,0]>.005),B2000_guard=bool(ci[2,0]>=-.005),zero_B15_guard=bool(ci[6,1]<=.01)),
                max_absolute_per_query_recall_change=float(np.max(np.abs(a['recall']-b['recall']))),
                arithmetic_scope='Within-chart translation preserves real-arithmetic ranks; any measured window difference records FP32 coordinate arithmetic.' if scope=='window' else 'Different chart offsets change inter-chart competition in the explicit shared overview frame.'))
    immutable(out/(population+'-contrasts.json'),dict(status='complete',registration=bind(study.REG),dataset=ds,population=population,
        comparisons=comparisons,missing_comparisons=missing,completeness='partial' if missing else 'complete',
        selection='Registered pairs with complete input artifacts only; no result-quality selection. Waits for every scoring attempt terminal receipt.',
        scope='Paired2000 family intervals conditional on the frozen fits and exposed4096query role; not simultaneous or fit/draw variation.',completed_utc=now()))


def same_point(ds):
    from basemap.run_controller import require_active_lease
    require_active_lease();start=time.monotonic();r=study.registry();out=study.directory(ds);pre=read(out/'prepare.json');fit=read(out/'fit.json')
    old=np.load(checked(read(checked(pre['inherited']['projection']))['arrays']))
    roster=np.load(checked(pre['roster']));tree=np.load(checked(read(checked(pre['inherited']['preparation']))['router']))
    aligned=np.load(checked(pre['aligned_training']));offsets=np.load(checked(fit['offsets']))
    owner=old['query_owner'];alternate,edge,distance=study.math.nearest_adjacent(old['queries_global'],owner,roster['edges'],roster['segments'])
    q,pos,ev=study.parent.atlas.query_pack(ds,study.parent.PARENT_REGISTRY());qx=q['vectors'][pos];qi=q['ids'][pos]
    assert np.array_equal(qi,old['query_ids']);source,role,x=study.parent.atlas.support(ds)
    def lookup(ix):return study.parent.atlas.local_search(x,np.ascontiguousarray(qx[ix]),role.ids,np.ascontiguousarray(qi[ix]),tree['training_owner'],alternate[ix])
    pilot=np.arange(4096,4352);timings=[]
    for repeat in range(2):
        tick=time.monotonic();nn,dd=lookup(pilot);timings.append(time.monotonic()-tick)
        if repeat:assert np.array_equal(nn,previous[0]) and np.array_equal(dd,previous[1])
        previous=(nn,dd)
    forecast=4*timings[1]*len(qi)/256+60
    immutable(out/'same-point-cost-admission.json',dict(status='admitted' if forecast<600-(time.monotonic()-start) else 'resource_limited',
        registration=bind(study.REG),calibration_queries=256,cold_seconds=timings[0],warm_seconds=timings[1],
        forecast_remaining_seconds=forecast,stage_seconds=600,created_utc=now()))
    assert forecast<600-(time.monotonic()-start)
    nn,dd=lookup(np.arange(len(qi)));adjacent=study.geometry.interpolation(aligned,nn,dd)
    for ix in (np.arange(31,-1,-1),np.array([0])):
        a,b=lookup(ix);assert np.array_equal(adjacent[ix],study.geometry.interpolation(aligned,a,b))
    baseline=old['queries_local_aligned'];sibling=old['queries_sibling_aligned'];names=('aligned',*study.ARMS);residual=[]
    for name in names:
        if name=='aligned':owned,left,right=baseline,adjacent,sibling
        else:
            owned=study.math.translate(baseline,owner,offsets[name]);left=study.math.translate(adjacent,alternate,offsets[name]);right=study.math.translate(sibling,owner^1,offsets[name])
        residual.append(np.stack([np.linalg.norm(owned.astype(np.float64)-v.astype(np.float64),axis=1)/pre['root_rms'] for v in (left,right)],axis=1))
    residual=np.stack(residual,axis=1)[:4096];families=old['query_families'][:4096];boundary=old['overview_query_boundary_margin'][:4096]<.1
    groups={};comparisons=[]
    for label,ix in [('all',np.arange(4096)),('boundary',np.flatnonzero(boundary)),('interior',np.flatnonzero(~boundary))]:
        if len(ix)<30:continue
        value=residual[ix].reshape(len(ix),-1)
        groups[label]=dict(mean_distance=profiles.mean_intervals(value,families[ix]),mean_squared_distance=profiles.mean_intervals(value**2,families[ix]),
            distance_quantiles=np.quantile(value,[.05,.1,.5,.9,.95,.99],axis=0).T.tolist())
        for j,name in enumerate(names[1:],1):
            delta=np.c_[residual[ix,j]-residual[ix,0],residual[ix,j]**2-residual[ix,0]**2]
            comparisons.append(dict(cohort=label,arm=name,paired=profiles.mean_intervals(delta,families[ix])))
    path=out/'same-point.npz';np.savez_compressed(path,query_ids=qi[:4096],query_families=families,owner=owner[:4096],alternate=alternate[:4096],
        adjacent_edge=edge[:4096],overview_segment_distance_squared=distance[:4096],residual=residual,boundary=boundary,
        alternate_coordinates=adjacent,alternate_neighbors=nn,alternate_distances=dd)
    immutable(out/'same-point.json',dict(status='complete',registration=bind(study.REG),dataset=ds,fit=bind(out/'fit.json'),per_query=bind(path),
        method_order=names,view_order=['nearest_adjacent_chart','original_sibling_chart'],groups=groups,comparisons=comparisons,
        paired_feature_order=['adjacent_distance','sibling_distance','adjacent_squared_distance','sibling_squared_distance'],
        summary_feature_order=[a+'_'+b for a in names for b in ('adjacent','sibling')],quantile_levels=[.05,.1,.5,.9,.95,.99],
        alternate_edge_counts=np.bincount(edge[:4096],minlength=len(roster['edges'])).tolist(),
        scope='Same-point alternative-chart placement is diagnostic extrapolation, not added visible membership. Nearest adjacent boundary is chosen using only the unchanged overview. Uncertainty conditions on fixed frames/queries; tail quantiles are descriptive. Not a continuous-camera or topology guarantee.',
        source_verified_rows=source.verified_rows,elapsed_seconds=time.monotonic()-start,completed_utc=now()))
    source.close()


def trajectory(ds):
    start=time.monotonic();r=study.registry();out=study.directory(ds);pre=read(out/'prepare.json');fit=read(out/'fit.json');offset=np.load(checked(fit['offsets']))
    inherited=read(checked(pre['inherited']['trajectory']));old=np.load(checked(inherited['per_path']))
    owner=old['owners'];base=old['coordinates'][1];coords=[old['coordinates'][0],base]
    for arm in study.ARMS:coords.append(study.math.translate(base.reshape(-1,2),owner.reshape(-1),offset[arm]).reshape(base.shape))
    coords=np.stack(coords);rms=pre['root_rms'];assert rms==inherited['root_rms']
    jumps=np.linalg.norm(np.diff(coords.astype(np.float64),axis=2),axis=3)/rms;crossed=old['crossed'];maxima=jumps.max(2).T
    jitter=float(np.max(np.abs(jumps[2:,~crossed]-jumps[1,~crossed]))) if (~crossed).any() else 0.
    assert jitter<1e-5,'Translation arithmetic altered within-chart motion beyond the registered allowance'
    crossing={}
    for name,mask in [('crossing_steps',crossed),('within_window_steps',~crossed)]:
        crossing[name]=dict(steps=int(mask.sum()),jump_quantiles=np.quantile(jumps[:,mask],[.1,.5,.9,.95,.99],axis=1).T.tolist() if mask.any() else None)
    path=out/'trajectory.npz';np.savez_compressed(path,coordinates=coords,owners=owner,jumps=jumps,crossed=crossed,
        endpoint_ids=old['endpoint_ids'],path_clusters=old['path_clusters'],lambdas=old['lambdas'])
    immutable(out/'trajectory.json',dict(status='complete',registration=bind(study.REG),dataset=ds,inherited_paths=pre['inherited']['trajectory'],fit=bind(out/'fit.json'),per_path=bind(path),
        coordinate_order=['root','aligned',*study.ARMS],paths_total=64,paths_crossing_any=int(crossed.any(1).sum()),root_rms=rms,
        max_step_jump=profiles.mean_intervals(maxima,old['path_clusters']),
        comparisons=[dict(arm=arm,paired=profiles.mean_intervals(maxima[:,j+2:j+3]-maxima[:,1:2],old['path_clusters'])) for j,arm in enumerate(study.ARMS)],
        max_jump_quantiles=np.quantile(maxima,[.1,.5,.9,.95,.99],axis=0).T.tolist(),crossing=crossing,
        within_chart_fp32_jump_max_abs_change=jitter,scope=inherited['scope']+' Training-endpoint paths are reused, not a fresh confirmation roster. Constant chart offsets preserve within-chart motion in real arithmetic; inter-chart jumps may change in either direction.',
        elapsed_seconds=time.monotonic()-start,completed_utc=now()))


def movement(ds):
    r=study.registry();out=study.directory(ds);pre=read(out/'prepare.json');new=np.load(checked(read(out/'projection.json')['arrays']))
    old=np.load(checked(read(checked(pre['inherited']['taper_projection']))['arrays']));base=old['queries_aligned'][:4096].astype(np.float64);root=old['queries_root'][:4096].astype(np.float64)
    values=[];labels=[]
    for arm in study.ARMS:
        z=new['queries_'+arm][:4096].astype(np.float64);values.extend([np.linalg.norm(z-base,axis=1),np.linalg.norm(z-root,axis=1)]);labels.extend([arm+'_version_movement',arm+'_root_residual'])
    values=np.stack(values,axis=1)/pre['root_rms'];families=new['query_families'][:4096]
    path=out/'movement.npz';np.savez_compressed(path,query_ids=new['query_ids'][:4096],query_families=families,values=values)
    immutable(out/'movement.json',dict(status='complete',registration=bind(study.REG),dataset=ds,projection=bind(out/'projection.json'),per_query=bind(path),
        metric_order=labels,mean_intervals=profiles.mean_intervals(values,families),quantile_levels=[.05,.1,.5,.9,.95,.99],
        quantiles=np.quantile(values,[.05,.1,.5,.9,.95,.99],axis=0).T.tolist(),
        scope='Movement from the old aligned version and residual to the retained overview, normalized by frozen root training RMS. Translation fitting creates a new version; later independent arrivals do not move previous coordinates.',completed_utc=now()))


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
        validity='Canonical identities, exact source/map ties, qualified fixed chart translations and complete mass decomposition.',
        mechanism='Only chart translations change. Window membership, source truth, fitted shapes and scales stay fixed. FP32 translation rounding is measured explicitly; exact within-chart distance preservation is a real-arithmetic property.',
        utility='Quality/coverage/tails/density must be weighed against separately measured path jumps and disclosed placement cost.',promotion='Not assessed',
        elapsed_seconds=time.monotonic()-start,completed_utc=now()))
    source.close()


def density(ds):
    study.registry();out=study.directory(ds);comparisons=[];missing=[]
    for model in study.MODELS:
        paths=[out/(pop+'-'+model+'.json') for pop in study.POPULATIONS]
        absent=[str(p) for p in paths if not p.exists()]
        if absent:
            missing.append(dict(model=model,missing_profiles=absent,status='unresolved_unavailable_profile'));continue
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
        fixed_target_monotonicity=True,missing_models=missing,completeness='partial' if missing else 'complete',
        selection='Complete input artifacts only, never outcome quality. Missing comparisons remain unresolved.',
        scope='The same frozen coordinates under growing competition; changing source targets and changing reference counts remain separate.',completed_utc=now()))

