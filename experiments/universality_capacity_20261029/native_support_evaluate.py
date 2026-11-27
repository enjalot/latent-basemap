"""Population, density and movement profiles for frozen support-size maps."""
from .common import *
from . import native_support as study,hierarchy_atlas as atlas,hierarchy_math as geometry
from .hierarchy_evaluate import measured_score
from .hierarchy_score_ids_v3 import canonical_subtruth
from .hierarchy_seams import summary,features
from experiments.universality_capacity_20261028 import sources,observed_training,profiles
from experiments.benchmark_20261019 import truth,metrics
import numpy as np
import time


def score(ds,population,model):
    start=time.monotonic();r=study.registry();out=study.directory(ds)
    assert population in study.POPULATIONS and model in study.fit_models(population)
    dim=int(model[1]);variant=model[3:];pr=read(out/'projection.json');a=np.load(checked(pr['arrays']))
    fitted=population=='fitted_common65536';fixed=population=='4000000-fixed1000000'
    if fitted:
        roledata=np.load(checked(read(out/'prepare.json')['roles']))
        fp=checked(r['inputs'][ds][f'small_d{dim}']) if variant=='small' else out/f'fit-d{dim}.json'
        rm=np.load(checked(read(fp)['coordinates']))[:study.SMALL];qm=rm[:512]
        ri=np.asarray(roledata['training_ids'][:study.SMALL],np.int64);qi=ri[:512]
        families=roledata['training_families'][:512];tier=study.SMALL
        pre=read(checked(r['inputs'][ds]['preparation']));qo=np.load(checked(pre['router']))['training_owner'][:512]
        trpath=atlas.directory(ds)/'truth-fitted';positions=np.arange(512);pilot_pos=np.arange(64)
    else:
        tier=4000000 if fixed else int(population)
        qm=a['queries_'+model];rm=a['reference_'+model][:tier]
        qi=np.asarray(a['query_ids'],np.int64);ri=np.asarray(a['reference_ids'][:tier],np.int64)
        families=a['query_families'][:4096];qo=a['query_source_cohort']
        trpath=checked(pr['fixed_truth']).parent if fixed else out/f'truth-{tier}'
        positions=np.arange(4096);pilot_pos=np.arange(4096,4352)
    tr=observed_training.load_truth(trpath);ro=np.zeros(len(ri),np.int8)
    pilot=canonical_subtruth(tr,pilot_pos,qi[pilot_pos]);tick=time.monotonic()
    measured_score(qm[pilot_pos],rm,qi[pilot_pos],ri,pilot,qo[pilot_pos],ro,False)
    pilot_seconds=time.monotonic()-tick;forecast=4*pilot_seconds*len(positions)/len(pilot_pos)+60
    bound=study.seconds(population);tag=population+'-'+model
    immutable(out/(tag+'-cost-admission.json'),dict(status='admitted' if forecast<bound-(time.monotonic()-start) else 'resource_limited',
        registration=bind(study.REG),pilot_role='fitted64' if fitted else 'calibration256',pilot_seconds=pilot_seconds,
        stage_bound_seconds=bound,forecast_remaining_seconds=forecast,created_utc=now()))
    assert forecast<bound-(time.monotonic()-start)
    use=canonical_subtruth(tr,positions,qi[positions]);tick=time.monotonic()
    value=measured_score(qm[positions],rm,qi[positions],ri,use,qo[positions],ro,False)
    rank_seconds=time.monotonic()-tick
    source=sources.Source(ds);role=source.role('train_A_1000000',tier) if fitted else source.role('reference_clean',tier)
    assert np.array_equal(role.ids,ri)
    top=value['map_top15_reference_positions'];assert (top>=0).all()
    unique,inv=np.unique(top,return_inverse=True);x=role[unique];lookup=inv.reshape(top.shape)
    if fitted:qx=role[positions]
    else:
        q,pos,ev=atlas.query_pack(ds,atlas.registry());qx=q['vectors'][pos[:4096]]
    excess=np.empty(top.shape,np.float64)
    for i in range(len(positions)):
        d=truth.source_distances(qx[i],x[lookup[i]],'cosine');excess[i]=np.maximum(np.asarray(d,np.float64)-float(use['cutoff'][i]),0)
    value.update(query_ids=qi[positions],query_families=families,query_owner=qo[positions],
                 top15_source_distance_excess=excess,inverse_budget=profiles.inverse_budgets(value))
    assert np.allclose(value['coverage'],1,atol=1e-12,rtol=0)
    path=out/(tag+'.npz');np.savez_compressed(path,**{k:v for k,v in value.items() if isinstance(v,np.ndarray)})
    result=summary(value);z=np.asarray(rm,np.float64);_,counts=np.unique(z,axis=0,return_counts=True)
    density=dict(rows=len(z),dimensions=dim,rms_radius=float(np.sqrt(np.square(z-z.mean(0)).sum(1).mean())),
                 unique_coordinates=len(counts),collision_rows=int(counts[counts>1].sum()),largest_collision=int(counts.max()))
    immutable(out/(tag+'.json'),dict(status='complete',registration=bind(study.REG),dataset=ds,population=population,model=model,
        dimension=dim,training_rows=study.SMALL if variant=='small' else study.LARGE,
        insertion_anchors=None if fitted else study.LARGE if variant=='large_all_anchors' else study.SMALL,
        projection=bind(out/'projection.json'),truth_manifest=bind(trpath/'truth.json'),per_query=bind(path),groups=dict(all=result),density=density,
        source_cohort_scope='Fixed original source-tree16 cohorts; no reference filtering or hierarchy routing in this global-map experiment.',
        fitted_scope='Common original512 training queries against original65536 training references, direct fitted coordinates and self exclusion. Not an unseen insertion estimate.' if fitted else None,
        validity='Qualified exact source/map ranks, unchanged identities/roles, full target mass and canonical stable IDs; old-map parity verified by projection.',
        mechanism='Declared fitted-support, insertion-index and output-dimension factors; no changes to model fitting based on evaluation outcomes.',
        utility='Fixed-map quality/tails/density up to4M clean references. No claim of global topology preservation or neural inference equivalence.',promotion='Not assessed',
        rank_seconds=rank_seconds,source_pca_verified_rows=source.verified_rows,elapsed_seconds=time.monotonic()-start,completed_utc=now()))
    source.close()


def pair_list(population):
    if population=='fitted_common65536':
        return [('d2_small','d3_small','dimension_small'),
                ('d2_large_all_anchors','d3_large_all_anchors','dimension_large'),
                ('d2_small','d2_large_all_anchors','fitted_support_2d'),
                ('d3_small','d3_large_all_anchors','fitted_support_3d')]
    pairs=[('d2_'+v,'d3_'+v,'dimension_'+v) for v in study.VARIANTS]
    for dim in (2,3):
        pairs += [(f'd{dim}_small',f'd{dim}_large_fixed_anchors',f'fitted_support_fixed_index_{dim}d'),
                  (f'd{dim}_large_fixed_anchors',f'd{dim}_large_all_anchors',f'anchor_density_fixed_geometry_{dim}d')]
    return pairs


def compare(ds,population):
    study.registry();out=study.directory(ds);results=[]
    for before,after,name in pair_list(population):
        paths=[out/(population+'-'+m+'.json') for m in (before,after)]
        records=[read(p) for p in paths];b,a=[dict(np.load(checked(v['per_query']))) for v in records]
        assert records[0]['truth_manifest']==records[1]['truth_manifest']
        for key in ('query_ids','query_families','truth_offsets','truth_ids','truth_weights','budget_labels','coverage','eligible_reference_count'):
            assert np.array_equal(a[key],b[key]),key
        c=profiles.mean_intervals(features(a)-features(b),a['query_families']);bounds=np.asarray(c['ci95_percentile'])
        results.append(dict(name=name,before=bind(paths[0]),after=bind(paths[1]),paired=c,
            useful_frontier=dict(useful_B15=bool(bounds[0,0]>.005),B2000_guard=bool(bounds[2,0]>=-.005),zero_B15_guard=bool(bounds[6,1]<=.01))))
    immutable(out/(population+'-contrasts.json'),dict(status='complete',registration=bind(study.REG),dataset=ds,population=population,
        comparisons=results,feature_order=['recall:'+str(v) for v in a['budget_labels']]+['zero:'+str(v) for v in a['budget_labels']]+['coverage','mean_source_excess']+['unreachable:'+str(v) for v in profiles.TARGETS]+['loaded_candidates'],
        uncertainty='Conditional2000 paired family-bootstrap intervals for fixed fits and exposed roles. Pointwise, not simultaneous; no seed/draw or cross-dataset inference.',
        completed_utc=now()))


def density(ds):
    study.registry();out=study.directory(ds);comparisons=[]
    for model in study.MODELS:
        paths=[out/(p+'-'+model+'.json') for p in study.POPULATIONS[:3]]
        # File order above is small/current-large/fixed-large.
        records=[read(p) for p in paths];small,current,fixed=[dict(np.load(checked(v['per_query']))) for v in records]
        for key in ('query_ids','query_families','truth_offsets','truth_ids','truth_weights'):
            assert np.array_equal(small[key],fixed[key]),key
        assert np.array_equal(small['coverage'],fixed['coverage'])
        assert np.all(fixed['rank_strictly_closer']>=small['rank_strictly_closer'])
        assert np.all(fixed['rank_tie_count']>=small['rank_tie_count'])
        assert np.all(fixed['recall'][:,:3]<=small['recall'][:,:3]+1e-12)
        for b,a,name,bp,ap in [(small,fixed,'fixed_target_competition',paths[0],paths[2]),(fixed,current,'target_change',paths[2],paths[1])]:
            comparisons.append(dict(model=model,name=name,before=bind(bp),after=bind(ap),
                paired=profiles.mean_intervals(features(a)-features(b),a['query_families'])))
    immutable(out/'density-contrasts.json',dict(status='complete',registration=bind(study.REG),dataset=ds,comparisons=comparisons,
        fixed_target_monotonicity=True,coverage_unchanged=True,
        interpretation='Fixed1M targets under4M candidates isolate added competition. Fractional budgets also grow. At4M the current-versus-fixed target contrast changes only which source relationships are measured.',completed_utc=now()))


def movement(ds):
    r=study.registry();out=study.directory(ds);pr=read(out/'projection.json');a=np.load(checked(pr['arrays']));z,_=study.layouts(ds,r)
    arrays=dict(query_ids=a['query_ids'][:4096],query_families=a['query_families'][:4096]);records={}
    for dim in (2,3):
        old=z[(dim,'small')].astype(np.float64);new=z[(dim,'large')].astype(np.float64)
        aligned,t=geometry.align_charts(new[:study.SMALL],old,np.zeros(study.SMALL,np.int64))
        old_rms=float(np.sqrt(np.square(old-old.mean(0)).sum(1).mean()));new_rms=float(np.sqrt(np.square(new-new.mean(0)).sum(1).mean()))
        oldq=a[f'queries_d{dim}_small'][:4096].astype(np.float64)
        fixed=a[f'queries_d{dim}_large_fixed_anchors'][:4096].astype(np.float64)
        full=a[f'queries_d{dim}_large_all_anchors'][:4096].astype(np.float64)
        def align(v):return t['scale'][0]*v@t['rotation'][0]+t['translation'][0]
        values=np.c_[np.linalg.norm(align(fixed)-oldq,axis=1)/old_rms,
                     np.linalg.norm(align(full)-oldq,axis=1)/old_rms,np.linalg.norm(full-fixed,axis=1)/new_rms]
        arrays[f'd{dim}_displacement']=values
        records[str(dim)]=dict(mean_intervals=profiles.mean_intervals(values,a['query_families'][:4096]),
            quantiles=np.quantile(values,[.1,.5,.9,.95,.99],axis=0).T.tolist(),
            common_training_alignment_residual_quantiles=np.quantile(np.linalg.norm(aligned-old,axis=1)/old_rms,[.1,.5,.9,.95,.99]).tolist(),
            small_training_rms=old_rms,large_training_rms=new_rms,
            transform={k:v.tolist() for k,v in t.items()})
    np.savez_compressed(out/'movement.npz',**arrays)
    immutable(out/'movement.json',dict(status='complete',registration=bind(study.REG),dataset=ds,projection=bind(out/'projection.json'),
        per_query=bind(out/'movement.npz'),dimensions=records,
        metric_order=['new_geometry_old_anchors_vs_old_map_over_old_rms','new_geometry_all_anchors_vs_old_map_over_old_rms','new_index_vs_old_index_over_new_rms'],
        quantiles=[.1,.5,.9,.95,.99],scope='Map-version and insertion-index changes, with training-only similarity alignment. Each individual map remains frozen under arrivals; these are not local seam or perceptual pass metrics.',completed_utc=now()))
