"""H31 quality, density and movement with explicit array lifetimes."""
from .common import *
from . import local_affine_v2 as study, finer_atlas_evaluate as exact, hierarchical_frames
from .window_population_evaluate import groups,add_metadata,pair,feature_names
from .hierarchy_score_ids_v3 import canonical_subtruth
from .hierarchy_seams import features
from experiments.universality_capacity_20261028 import profiles,observed_training,sources
from experiments.benchmark_20261019 import truth
import numpy as np
import time,sys


def score_arrays(ds,pop,model,qm,rm,projection,bound,stage_start):
    start=time.monotonic();r,inp,out,pre,state,role,rp,cohort,q,pos=study.context(ds)
    assert pop in study.POPULATIONS and model in study.MODELS
    n=1000000 if pop=='1000000' else 4000000
    assert qm.shape==(5120,3) and rm.shape==(n,3)
    qi=np.asarray(role['query_ids'],np.int64);ri=np.asarray(role['reference_ids'][:n],np.int64)
    qo,ro=rp['query_owner'],rp['reference_owner'][:n];selected=role['selected_positions']
    tk='small_truth' if pop=='1000000' else 'fixed_truth' if pop.endswith('fixed1000000') else 'current_truth'
    tp=checked(inp[tk]);tr=observed_training.load_truth(tp.parent)
    assert tr['query_ids_sha256']==truth.array_sha256(qi) and tr['reference_ids_sha256']==truth.array_sha256(ri)
    cal=np.arange(4096,5120);witness=np.array([cal[qo[cal]==i][0] for i in range(16)],np.int64)
    pilot=np.unique(np.r_[np.arange(4096,4352),witness]);tick=time.monotonic()
    vcal=exact.partitioned_score(qm[pilot],rm,qi[pilot],ri,canonical_subtruth(tr,pilot,qi[pilot]),qo[pilot],ro)
    elapsed=time.monotonic()-tick;ix=np.searchsorted(pilot,witness)
    oracle=exact.independent_oracle(qm[witness],rm,qi[witness],ri,canonical_subtruth(tr,witness,qi[witness]),qo[witness],ro,profiles.subset(vcal,ix))
    forecast=4*elapsed*len(selected)/len(pilot)+45;remaining=bound-(time.monotonic()-stage_start);tag=pop+'-'+model
    admitted=forecast<remaining
    immutable(out/(tag+'-cost.json'),dict(status='admitted' if admitted else 'resource_limited',registration=bind(study.REG),
        pilot_rows=len(pilot),pilot_seconds=elapsed,all16_owner_oracle=oracle,forecast_remaining_seconds=forecast,
        available_seconds=remaining,formula='4*calibrationpilot*1024/pilotrows+45; remaining bound belongs to complete stage',created_utc=now()))
    if not admitted:return False
    use=canonical_subtruth(tr,selected,qi[selected]);tick=time.monotonic()
    v=exact.partitioned_score(qm[selected],rm,qi[selected],ri,use,qo[selected],ro);rank_seconds=time.monotonic()-tick
    source=sources.Source(ds);ref=source.role('reference_clean',n);assert np.array_equal(ref.ids,ri)
    top=v['map_top15_reference_positions'];assert (top>=0).all();unique,inverse=np.unique(top,return_inverse=True)
    x=ref[unique];lookup=inverse.reshape(top.shape);excess=np.empty(top.shape,np.float64)
    for i in range(len(selected)):
        distance=truth.source_distances(q['vectors'][pos[selected[i]]],x[lookup[i]],'cosine')
        excess[i]=np.maximum(np.asarray(distance,np.float64)-float(use['cutoff'][i]),0)
    v.update(top15_source_distance_excess=excess,inverse_budget=profiles.inverse_budgets(v))
    add_metadata(v,role,selected,cohort);assert np.array_equal(v['query_owner'],qo[selected])
    baseline=read(checked(inp['baseline_profiles'][pop]));old=dict(np.load(checked(baseline['per_query'])))
    pair(old,v);assert np.array_equal(v['eligible_reference_count'],old['eligible_reference_count'])
    density=[]
    for label in range(16):
        z=rm[ro==label].astype(np.float64);_,counts=np.unique(z,axis=0,return_counts=True)
        density.append(dict(window=label,rows=len(z),rms_radius=float(np.sqrt(np.square(z-z.mean(0)).sum(1).mean())),
            unique_coordinates=len(counts),collision_rows=int(counts[counts>1].sum()),largest_collision=int(counts.max())))
    path=out/(tag+'.npz');np.savez_compressed(path,**{k:x for k,x in v.items() if isinstance(x,np.ndarray)})
    immutable(out/(tag+'.json'),dict(status='complete',registration=bind(study.REG),dataset=ds,population=pop,model=model,
        queries=len(selected),references=n,projection=projection,per_query=bind(path),truth_manifest=bind(tp),groups=groups(v),
        density=density,calibration_oracle=oracle,rank_seconds=rank_seconds,
        validity='Exact inherited sourceFP32targets/roles/windows/full denominator; all16owner dense coordinate-rank oracles and matched baseline candidate counts/coverage.',
        mechanism='Fixed native3Dlayout and15source neighbors; new input-dependent local affine weights versus exact original barycentric weights and inherited32step attraction.',
        utility='All6budgets, tails, zero recovery, coverage, inverse reachability, source excess, density/collisions and originalcohorts.',
        uncertainty='Conditional2000family bootstrap on1024 exposed families and fixed maps; no fit/draw or simultaneous inference.',
        promotion='Not assessed',source_pca_verified_rows=source.verified_rows,elapsed_seconds=time.monotonic()-start,completed_utc=now()))
    source.close();return True


def score_small(ds):
    start=time.monotonic();study.registry();out=study.directory(ds)
    if not (out/'small-projection.json').exists():study.unresolved(out,'small-score-attempt.json','No valid1Mprojection');return
    p=out/'small-projection.json';a=np.load(checked(read(p)['arrays']));done=[]
    for model in study.MODELS:done.append(score_arrays(ds,'1000000',model,a['queries_'+model],a['reference_'+model],bind(p),600,start))
    immutable(out/'small-score-attempt.json',dict(status='complete',scientific_status='complete' if all(done) else 'partial',
        registration=bind(study.REG),elapsed_seconds=time.monotonic()-start,completed_utc=now()))


def compare(ds):
    r=study.registry();out=study.directory(ds);all_data={};all_bindings={};records=[];missing=[]
    for pop in study.POPULATIONS:
        paths=dict(teacher=checked(r['inputs'][ds]['baseline_profiles'][pop]))
        paths.update({m:out/(pop+'-'+m+'.json') for m in study.MODELS})
        data={m:dict(np.load(checked(read(p)['per_query']))) for m,p in paths.items() if p.exists()}
        bindings={m:bind(paths[m]) for m in data};all_data[pop]=data;all_bindings[pop]=bindings
        for before,after,name in (('bary','affine','affine_minus_bary'),('teacher','affine','affine_minus_attraction'),('teacher','bary','bary_minus_attraction')):
            if before not in data or after not in data:missing.append(dict(population=pop,comparison=name));continue
            a,b=data[before],data[after];pair(a,b);delta=features(b)-features(a);families=a['query_families']
            cohorts=dict(all=np.arange(len(families)),original_source_boundary=np.flatnonzero(a['boundary']),
                original_source_interior=np.flatnonzero(~a['boundary']),overview_boundary=np.flatnonzero(a['overview_boundary']),
                overview_interior=np.flatnonzero(~a['overview_boundary']))
            cohorts.update({f'window_{i}':np.flatnonzero(a['query_owner']==i) for i in range(16)})
            gs={k:profiles.mean_intervals(delta[ix],families[ix]) for k,ix in cohorts.items() if len(ix)>=30};ci=np.array(gs['all']['ci95_percentile'])
            records.append(dict(population=pop,name=name,before=bindings[before],after=bindings[after],groups=gs,
                registered_utility=dict(useful_B15=bool(ci[0,0]>.005),B2000_guard=bool(ci[2,0]>=-.005),zero_B15_guard=bool(ci[6,1]<=.01))))
    density=[]
    for model in study.MODELS:
        if any(model not in all_data[pop] for pop in study.POPULATIONS):continue
        small,current,fixed=[all_data[p][model] for p in study.POPULATIONS];paths=[all_bindings[p][model] for p in study.POPULATIONS]
        pair(small,fixed,same_budgets=False)
        assert np.all(fixed['rank_strictly_closer']>=small['rank_strictly_closer']) and np.all(fixed['rank_tie_count']>=small['rank_tie_count'])
        assert np.all(fixed['recall'][:,:3]<=small['recall'][:,:3]+1e-12)
        pair(fixed,current,same_truth=False,same_coverage=False)
        for a,b,name,pa,pb in ((small,fixed,'fixed1m_competition',paths[0],paths[2]),(fixed,current,'target_replacement',paths[2],paths[1]),(small,current,'total_density',paths[0],paths[1])):
            density.append(dict(model=model,name=name,before=pa,after=pb,paired=profiles.mean_intervals(features(b)-features(a),b['query_families'])))
    immutable(out/'contrasts.json',dict(status='complete',scientific_status='partial' if missing else 'complete',registration=bind(study.REG),
        dataset=ds,comparisons=records,density_comparisons=density,unavailable=missing,
        scope='Fixed native geometry/support, source neighborhood and windows. Contrasts identify these three insertion rules; no objective training, new graph, population refit or family rejection.',completed_utc=now()))


def movement(ds):
    r,inp,out,pre,state,role,rp,cohort,q,pos=study.context(ds)
    if not (out/'small-projection.json').exists():study.unresolved(out,'movement.json','No validquery coordinates');return
    a=np.load(checked(read(out/'small-projection.json')['arrays']))
    with np.load(checked(inp['teacher_arrays'])) as old:
        transform={k:old['alignment_'+k] for k in ('rotation','scale','translation')}
        teacher=old['queries_dense_aligned']
    owner=rp['query_owner'];selected=role['selected_positions'];families=role['query_families'][selected]
    root=np.c_[rp['queries_global'],np.zeros(5120,np.float32)].astype(np.float64)
    rms=float(read(checked(inp['teacher_movement']))['root_rms']);records=[];arrays=dict(query_ids=role['query_ids'][selected],families=families)
    cohorts=dict(all=np.arange(len(selected)),original_source_boundary=np.flatnonzero(cohort['query_boundary_margin'][selected]<.1),
        original_source_interior=np.flatnonzero(cohort['query_boundary_margin'][selected]>=.1),
        overview_boundary=np.flatnonzero(cohort['overview_query_boundary_margin'][selected]<.1),
        overview_interior=np.flatnonzero(cohort['overview_query_boundary_margin'][selected]>=.1))
    for model in study.MODELS:
        z=study.teacher.base.apply_transform(a['queries_'+model],owner,transform).astype(np.float64)
        sibling=study.teacher.base.apply_transform(a['queries_'+model+'_sibling'],owner^1,transform).astype(np.float64)
        values=np.stack([np.linalg.norm(z-root,axis=1),np.linalg.norm(z-sibling,axis=1),np.linalg.norm(z-teacher,axis=1)],1)[selected]/rms
        arrays[model]=values;records.append(dict(model=model,groups=hierarchical_frames.summarize(values,families,cohorts)))
    arrays['affine_minus_bary']=arrays['affine']-arrays['bary'];p=out/'movement.npz';np.savez_compressed(p,**arrays)
    immutable(out/'movement.json',dict(status='complete',scientific_status='complete',registration=bind(study.REG),dataset=ds,
        metric_order=['root_child','sibling_disagreement','version_movement_from_attraction'],root_rms=rms,per_query=bind(p),models=records,
        affine_minus_bary=hierarchical_frames.summarize(arrays['affine_minus_bary'],families,cohorts),
        scope='Exact old native16window frame and rootRMS; sampled same-point sibling discrepancies and insertion-version changes, not continuous seams or arrival drift.',completed_utc=now()))


if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
