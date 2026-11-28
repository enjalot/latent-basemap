"""Fixed-window quality, sequential support effects, crowding and seams."""
from .common import *
from . import local_support as study,finer_atlas_evaluate as exact
from .window_population_evaluate import groups,add_metadata,pair,feature_names
from .hierarchy_score_ids_v3 import canonical_subtruth
from .hierarchy_seams import features
from experiments.universality_capacity_20261028 import profiles,observed_training,sources
from experiments.benchmark_20261019 import truth
import numpy as np
import time


def metadata(ds):
    r=study.registry();out=study.directory(ds);pre=read(out/'prepare.json');role=np.load(checked(pre['roles']));state=np.load(checked(pre['state']))
    root=np.load(checked(read(checked(r['inputs'][ds]['root_projection']))['arrays']));cohort=np.load(checked(read(checked(r['inputs'][ds]['cohort_projection']))['arrays']))
    return r,out,pre,role,state,root,cohort


def score(ds,pop,model):
    start=time.monotonic();r,out,pre,role,state,root,cohort=metadata(ds);dim=int(model[1]);variant=model[3:];assert model in study.MODELS and pop in study.POPULATIONS
    projection=bind(out/f'projection-d{dim}.json');p=read(checked(projection));a=np.load(checked(p['arrays']));tag=pop+'-'+model;n=1000000 if pop=='1000000' else 4000000
    qm,rm=a['queries_'+variant],a['reference_'+variant][:n];qi=np.asarray(role['query_ids'],np.int64);ri=np.asarray(role['reference_ids'][:n],np.int64);qo,ro=root['query_owner'],root['reference_owner'][:n];positions=role['selected_positions']
    tk='small_truth' if pop=='1000000' else 'fixed_truth' if pop.endswith('fixed1000000') else 'current_truth';tp=checked(r['inputs'][ds][tk]);tr=observed_training.load_truth(tp.parent)
    assert tr['query_ids_sha256']==truth.array_sha256(qi) and tr['reference_ids_sha256']==truth.array_sha256(ri)
    cal=np.arange(4096,5120);witness=np.array([cal[qo[cal]==i][0] for i in range(16)],np.int64);pilot=np.unique(np.r_[np.arange(4096,4352),witness]);tick=time.monotonic()
    vcal=exact.partitioned_score(qm[pilot],rm,qi[pilot],ri,canonical_subtruth(tr,pilot,qi[pilot]),qo[pilot],ro);elapsed=time.monotonic()-tick;ix=np.searchsorted(pilot,witness)
    oracle=exact.independent_oracle(qm[witness],rm,qi[witness],ri,canonical_subtruth(tr,witness,qi[witness]),qo[witness],ro,profiles.subset(vcal,ix))
    forecast=4*elapsed*len(positions)/len(pilot)+60;bound=600 if pop=='1000000' else 1800
    immutable(out/(tag+'-cost.json'),dict(status='admitted' if forecast<bound-(time.monotonic()-start) else 'resource_limited',registration=bind(study.REG),pilot_rows=len(pilot),pilot_seconds=elapsed,full_reference_calibration_oracle=oracle,forecast_remaining_seconds=forecast,bound_seconds=bound,formula='4*calibration-pilot-time*1024/pilotrows+60; first256cal plus first per16owner',created_utc=now()));assert forecast<bound-(time.monotonic()-start)
    use=canonical_subtruth(tr,positions,qi[positions]);tick=time.monotonic();v=exact.partitioned_score(qm[positions],rm,qi[positions],ri,use,qo[positions],ro);rank_s=time.monotonic()-tick
    source=sources.Source(ds);reference=source.role('reference_clean',n);assert np.array_equal(reference.ids,ri);q,pos,_=study.atlas.query_pack(ds,study.atlas.registry());qx=q['vectors'][pos[positions]]
    top=v['map_top15_reference_positions'];assert (top>=0).all();unique,inverse=np.unique(top,return_inverse=True);x=reference[unique];lookup=inverse.reshape(top.shape);excess=np.empty(top.shape,np.float64)
    for i in range(len(positions)):excess[i]=np.maximum(np.asarray(truth.source_distances(qx[i],x[lookup[i]],'cosine'),np.float64)-float(use['cutoff'][i]),0)
    v.update(top15_source_distance_excess=excess,inverse_budget=profiles.inverse_budgets(v));add_metadata(v,role,positions,cohort);assert np.array_equal(v['query_owner'],qo[positions])
    oldp=read(checked(r['inputs'][ds]['baseline_profiles'][pop][f'd{dim}']));oldv=dict(np.load(checked(oldp['per_query'])));pair(oldv,v);assert np.array_equal(v['eligible_reference_count'],oldv['eligible_reference_count'])
    density=[]
    for label in range(16):
        z=np.asarray(rm[ro==label],np.float64);_,counts=np.unique(z,axis=0,return_counts=True)
        density.append(dict(window=label,rows=len(z),rms_radius=float(np.sqrt(np.square(z-z.mean(0)).sum(1).mean())),unique_coordinates=len(counts),collision_rows=int(counts[counts>1].sum()),largest_collision=int(counts.max())))
    path=out/(tag+'.npz');np.savez_compressed(path,**{k:val for k,val in v.items() if isinstance(val,np.ndarray)})
    immutable(out/(tag+'.json'),dict(status='complete',registration=bind(study.REG),dataset=ds,population=pop,model=model,queries=len(positions),references=n,projection=projection,per_query=bind(path),truth_manifest=bind(tp),groups=groups(v),density=density,calibration_oracle=oracle,rank_seconds=rank_s,
        validity='Exact inherited targets/roles/16window membership. Qualified exhaustive FP64 map ranks and full-reference calibration oracle. Full coverage and payload exactly equal old-support baseline.',
        mechanism='Sequential new-support geometry at old-anchor density, then denser anchors within same new geometry. Same32step attraction, not complete fit/index factorial or equal compute.',utility='Full six-budget/tail/coverage/inverse/source-excess/density/cohort profiles.',uncertainty='2000family conditional bootstrap on1024exposed families/fixed fits; no simultaneous or fit/draw inference.',promotion='Not assessed',source_pca_verified_rows=source.verified_rows,elapsed_seconds=time.monotonic()-start,completed_utc=now()));source.close()


def attempt(ds,pop,model):
    study.registry();out=study.directory(ds);dim=int(model[1]);p=out/f'projection-d{dim}.json'
    if p.exists():score(ds,pop,model);result=dict(scientific_status='complete',profile=bind(out/(pop+'-'+model+'.json')))
    else:result=dict(scientific_status='unresolved',reason='No valid projection after bounded independent dimension attempt')
    immutable(out/(pop+'-'+model+'-attempt.json'),dict(status='complete',registration=bind(study.REG),**result,completed_utc=now()))


def load_cells(ds,pop):
    r=study.registry();out=study.directory(ds);data={};bindings={}
    paths={f'd{dim}_old':checked(r['inputs'][ds]['baseline_profiles'][pop][f'd{dim}']) for dim in (2,3)};paths.update({m:out/(pop+'-'+m+'.json') for m in study.MODELS})
    for m,p in paths.items():
        if p.exists():v=read(p);data[m]=dict(np.load(checked(v['per_query'])));bindings[m]=bind(p)
    return data,bindings


def compare(ds,pop):
    study.registry();out=study.directory(ds);data,bindings=load_cells(ds,pop);comparisons=[];missing=[];contrasts=[]
    for dim in (2,3):
        for a,b,name in [('old','fixed','fitted_support_at_fixed_anchors'),('fixed','dense','anchor_density_in_new_geometry'),('old','dense','combined_support_system')]:contrasts.append((f'd{dim}_{name}',{f'd{dim}_{a}':-1,f'd{dim}_{b}':1}))
    for variant in ('old','fixed','dense'):contrasts.append(('dimension_'+variant,{f'd2_{variant}':-1,f'd3_{variant}':1}))
    contrasts += [('dimension_interaction_'+variant,{'d2_old':1,'d3_old':-1,f'd2_{variant}':-1,f'd3_{variant}':1}) for variant in ('fixed','dense')]
    for name,coefs in contrasts:
        absent=[m for m in coefs if m not in data]
        if absent:missing.append(dict(name=name,missing_models=absent));continue
        first=data[next(iter(coefs))]
        for m in coefs:pair(first,data[m])
        delta=sum(c*features(data[m]) for m,c in coefs.items());families=first['query_families'];cohorts=dict(all=np.arange(len(families)),original_source_boundary=np.flatnonzero(first['boundary']),original_source_interior=np.flatnonzero(~first['boundary']),overview_boundary=np.flatnonzero(first['overview_boundary']),overview_interior=np.flatnonzero(~first['overview_boundary']))
        cohorts.update({f'overview_window_{i}':np.flatnonzero(first['query_owner']==i) for i in range(16)});gs={k:profiles.mean_intervals(delta[ix],families[ix]) for k,ix in cohorts.items() if len(ix)>=30};ci=np.asarray(gs['all']['ci95_percentile'])
        comparisons.append(dict(name=name,coefficients=coefs,inputs={m:bindings[m] for m in coefs},groups=gs,useful_frontier=None if 'interaction' in name else dict(useful_B15=bool(ci[0,0]>.005),B2000_guard=bool(ci[2,0]>=-.005),zero_B15_guard=bool(ci[6,1]<=.01))))
    immutable(out/(pop+'-contrasts.json'),dict(status='complete',registration=bind(study.REG),dataset=ds,population=pop,comparisons=comparisons,unavailable=missing,feature_names=feature_names(next(iter(data.values()))),scientific_status='partial' if missing else 'complete',scope='Same16candidate windows and coverage. Sequential support/index decomposition, fixedoldbaseline reused exactly; incompletefactorial, conditionalfixedfit intervals, no promotion.',completed_utc=now()))


def density(ds):
    study.registry();out=study.directory(ds);cells=[load_cells(ds,pop) for pop in study.POPULATIONS];comparisons=[];missing=[]
    for m in study.MODELS:
        if any(m not in d for d,b in cells):missing.append(dict(model=m));continue
        small,current,fixed=[d[m] for d,b in cells];paths=[b[m] for d,b in cells];pair(small,fixed,same_budgets=False)
        assert np.all(fixed['rank_strictly_closer']>=small['rank_strictly_closer']) and np.all(fixed['rank_tie_count']>=small['rank_tie_count']) and np.all(fixed['recall'][:,:3]<=small['recall'][:,:3]+1e-12);pair(fixed,current,same_truth=False,same_coverage=False)
        for a,b,name,pa,pb in ((small,fixed,'fixed1m_target_competition',paths[0],paths[2]),(fixed,current,'changed_source_targets',paths[2],paths[1]),(small,current,'total_population_change',paths[0],paths[1])):comparisons.append(dict(model=m,name=name,before=pa,after=pb,paired=profiles.mean_intervals(features(b)-features(a),b['query_families'])))
    immutable(out/'density-contrasts.json',dict(status='complete',registration=bind(study.REG),dataset=ds,comparisons=comparisons,unavailable=missing,scientific_status='partial' if missing else 'complete',scope='Frozen map versions; fixed-old-target competition separated from source-target replacement; no refitting on arrivals.',completed_utc=now()))


def movement(ds,dim):
    dim=int(dim);r,out,pre,role,state,root,cohort=metadata(ds);p=out/f'projection-d{dim}.json'
    if not p.exists():immutable(out/f'movement-d{dim}.json',dict(status='complete',scientific_status='unresolved',registration=bind(study.REG),reason='No dimension projection',completed_utc=now()));return
    a=np.load(checked(read(p)['arrays']));old=np.load(checked(read(checked(r['inputs'][ds][f'old_projection_d{dim}']))['arrays']));oldfit=np.load(checked(read(checked(r['inputs'][ds][f'old_fit_d{dim}']))['coordinates']));parent=state['root_training'][:study.SMALL];rms=float(np.sqrt(np.square(parent.astype(np.float64)-parent.mean(0)).sum(1).mean()));parent=parent if dim==2 else np.c_[parent,np.zeros(len(parent),np.float32)]
    _,transforms=study.geometry.align_charts(oldfit,parent,state['training_owner'][:study.SMALL]);oldz=study.base.apply_transform(old['queries_attraction'],root['query_owner'],transforms);rootq=root['queries_global'];rootq=rootq if dim==2 else np.c_[rootq,np.zeros(len(rootq),np.float32)];selected=role['selected_positions'];names=[];values=[]
    for variant in study.VARIANTS:
        z=a['queries_'+variant+'_aligned'];sibling=a['queries_'+variant+'_sibling_aligned']
        for label,val in [('root_child',np.linalg.norm(z-rootq,axis=1)),('sibling_disagreement',np.linalg.norm(z-sibling,axis=1)),('version_movement',np.linalg.norm(z-oldz,axis=1))]:names.append(variant+'_'+label);values.append(val[selected]/rms)
    names.append('anchor_density_movement');values.append(np.linalg.norm(a['queries_dense_aligned']-a['queries_fixed_aligned'],axis=1)[selected]/rms);v=np.stack(values,axis=1);path=out/f'movement-d{dim}.npz';np.savez_compressed(path,values=v,query_ids=role['query_ids'][selected],families=role['query_families'][selected],**{'old_alignment_'+k:val for k,val in transforms.items()})
    immutable(out/f'movement-d{dim}.json',dict(status='complete',scientific_status='complete',registration=bind(study.REG),dataset=ds,dimensions=dim,metric_order=names,per_query=bind(path),root_rms=rms,mean_intervals=profiles.mean_intervals(v,role['query_families'][selected]),quantiles=np.quantile(v,[0,.1,.5,.9,.95,.99,1],axis=0).tolist(),scope='Same16windows/siblings; old/new alignments both fitted on common original65536 training rows only. Version change differs from arrival drift. 3D uses rootz0 gauge; not continuous or semantic seam guarantees.',completed_utc=now()))
