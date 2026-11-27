"""Full-source profiles for independent fixed-anchor placement rules."""
from .common import *
from . import anchor_dimension as study
from .hierarchy_evaluate import measured_score
from .hierarchy_score_ids_v3 import canonical_subtruth
from .hierarchy_seams import features,summary
from experiments.universality_capacity_20261028 import profiles,observed_training,sources
from experiments.benchmark_20261019 import truth
import numpy as np
import time


def compare(ds,partition,population):
    r=study.registry();out=study.directory(ds,partition)
    bindings=dict(r['inputs'][ds]['baseline_profiles'][population])
    bindings['d3_attraction']=bind(out/(population+'-attraction.json'))
    records=[read(checked(bindings[name])) for name in study.ORDER]
    values=[dict(np.load(checked(v['per_query']))) for v in records]
    for record,value in zip(records[1:],values[1:]):
        assert record['truth_manifest']==records[0]['truth_manifest']
        for key in ('query_ids','query_families','query_owner','truth_offsets','truth_ids','truth_weights','budget_labels','coverage','eligible_reference_count'):
            assert np.array_equal(value[key],values[0][key]),key
    v=values[0];families=v['query_families'];boundary=v['boundary']
    cohorts={'all':np.arange(len(families)),'source_boundary':np.flatnonzero(boundary),'source_interior':np.flatnonzero(~boundary)}
    cohorts.update({f'source_window_{label}':np.flatnonzero(v['query_owner']==label) for label in range(16)})
    tensor=np.stack([features(v) for v in values]);comparisons=[]
    for name,coefficients in study.CONTRASTS.items():
        delta=np.einsum('m,mqf->qf',np.asarray(coefficients),tensor,optimize=False)
        groups={key:profiles.mean_intervals(delta[ix],families[ix]) for key,ix in cohorts.items() if len(ix)>=30}
        ci=np.asarray(groups['all']['ci95_percentile'])
        comparisons.append(dict(name=name,coefficients=coefficients,groups=groups,
            useful_frontier=None if name=='dimension_objective_interaction' else dict(
                useful_B15=bool(ci[0,0]>.005),B2000_guard=bool(ci[2,0]>=-.005),zero_B15_guard=bool(ci[6,1]<=.01))))
    immutable(out/(population+'-factorial.json'),dict(status='complete',registration=bind(study.REG),dataset=ds,partition=partition,
        population=population,model_order=study.ORDER,inputs=bindings,comparisons=comparisons,
        feature_order=['recall_'+str(x) for x in v['budget_labels']]+['zero_'+str(x) for x in v['budget_labels']]+['coverage','mean_source_excess']+
            ['unreachable_'+str(x) for x in profiles.TARGETS]+['loaded_candidates'],
        validity='Exact identities, families, targets, windows, coverage and eligible counts across all four cells; numerical3D and old2D parity qualification required.',
        mechanism='Conditional effect of dimension, point-placement objective and their interaction; source windows/anchors fixed. Inherited dimensional fits differ in geometry, scale and optimization stream.',
        utility='Every endpoint retains absolute six-budget/tail/density/coverage profile. Interaction alone is not a usefulness or convergence gate.',
        promotion='Not assessed',scope=r['uncertainty'],completed_utc=now()))


def score(ds,partition,population,model):
    start=time.monotonic();study.registry();assert population in study.POPULATIONS and model in study.MODELS
    out=study.directory(ds,partition);pr=read(out/'projection.json');a=np.load(checked(pr['arrays']))
    fixed=population=='262144-fixed65536';tier=262144 if fixed else int(population)
    qm=a['queries_'+model];rm=a['reference_'+model][:tier]
    qi=np.asarray(a['query_ids'],np.int64);ri=np.asarray(a['reference_ids'][:tier],np.int64)
    qo=a['query_owner'];ro=a['reference_owner'][:tier];families=a['query_families'][:4096]
    if fixed:trpath=study.parent(ds,partition)/('truth-fixed65536-at-262144-id-v3' if partition=='source' else 'truth-fixed65536-at-262144')
    else:trpath=study.parent(ds,partition)/f'truth-clean-{tier}'
    tr=observed_training.load_truth(trpath);pilot=np.arange(4096,4352);positions=np.arange(4096)
    tick=time.monotonic();measured_score(qm[pilot],rm,qi[pilot],ri,canonical_subtruth(tr,pilot,qi[pilot]),qo[pilot],ro,True)
    pilot_seconds=time.monotonic()-tick;forecast=4*pilot_seconds*16+60;bound=study.score_seconds(population);tag=population+'-'+model
    immutable(out/(tag+'-cost-admission.json'),dict(status='admitted' if forecast<bound-(time.monotonic()-start) else 'resource_limited',
        registration=bind(study.REG),pilot_seconds=pilot_seconds,forecast_remaining_seconds=forecast,stage_bound_seconds=bound,created_utc=now()))
    assert forecast<bound-(time.monotonic()-start)
    use=canonical_subtruth(tr,positions,qi[positions]);tick=time.monotonic()
    value=measured_score(qm[positions],rm,qi[positions],ri,use,qo[positions],ro,True);rank_seconds=time.monotonic()-tick
    source=sources.Source(ds);role=source.role('reference_clean',tier);assert np.array_equal(role.ids,ri)
    q,pos,ev=study.atlas.query_pack(ds,study.atlas.registry());qx=q['vectors'][pos[:4096]]
    top=value['map_top15_reference_positions'];assert (top>=0).all();unique,inv=np.unique(top,return_inverse=True)
    x=role[unique];lookup=inv.reshape(top.shape);excess=np.empty(top.shape,np.float64)
    for i in range(4096):
        d=truth.source_distances(qx[i],x[lookup[i]],'cosine');excess[i]=np.maximum(np.asarray(d,np.float64)-float(use['cutoff'][i]),0)
    boundary=a['query_boundary_margin'][:4096]<.1
    value.update(query_ids=qi[:4096],query_families=families,query_owner=qo[:4096],boundary=boundary,
        top15_source_distance_excess=excess,inverse_budget=profiles.inverse_budgets(value))
    assert np.allclose(value['excluded_mass'][:,None]+value['eligible_but_missed']+value['recall'],1,atol=1e-12,rtol=0)
    cohorts=[('all',positions),('original_source_boundary',np.flatnonzero(boundary)),('original_source_interior',np.flatnonzero(~boundary))]
    if partition=='overview':
        ob=a['overview_query_boundary_margin'][:4096]<.1;value['overview_boundary']=ob
        cohorts += [('overview_boundary',np.flatnonzero(ob)),('overview_interior',np.flatnonzero(~ob))]
    groups={}
    for name,ix in cohorts:
        if len(ix)>=30:
            s=summary(profiles.subset(value,ix))
            if partition=='overview':s['overview_window_cohorts']=s.pop('source_window_cohorts')
            groups[name]=s
    densities=[]
    for label in range(16):
        z=np.asarray(rm[ro==label],np.float64);_,counts=np.unique(z,axis=0,return_counts=True)
        densities.append(dict(window=label,rows=len(z),rms_radius=float(np.sqrt(np.square(z-z.mean(0)).sum(1).mean())),
            unique_coordinates=len(counts),collision_rows=int(counts[counts>1].sum()),largest_collision=int(counts.max())))
    path=out/(tag+'.npz');np.savez_compressed(path,**{k:v for k,v in value.items() if isinstance(v,np.ndarray)})
    immutable(out/(tag+'.json'),dict(status='complete',registration=bind(study.REG),dataset=ds,partition=partition,population=population,model=model,dimensions=3,
        queries=4096,references=tier,projection=bind(out/'projection.json'),per_query=bind(path),truth_manifest=bind(trpath/'truth.json'),
        groups=groups,density=densities,rank_seconds=rank_seconds,source_pca_verified_rows=source.verified_rows,
        validity='Qualified fixed-anchor objective and exact ranks/identities/ties; complete source mass and immutable training coordinates.',
        mechanism='Point placement changes; local fits, source anchors/weights, candidate windows and source targets stay fixed within each contrast.',
        utility='Full ranking/tail/coverage/density profile, with separate optimizer, movement and complete serving-cost diagnostics.',promotion='Not assessed',
        elapsed_seconds=time.monotonic()-start,completed_utc=now()))
    source.close()


def density(ds,partition):
    study.registry();out=study.directory(ds,partition);comparisons=[]
    for model in study.MODELS:
        paths=[out/(pop+'-'+model+'.json') for pop in study.POPULATIONS]
        records=[read(p) for p in paths];small,current,fixed=[dict(np.load(checked(r['per_query']))) for r in records]
        for key in ('query_ids','query_families','truth_offsets','truth_ids','truth_weights','coverage'):assert np.array_equal(small[key],fixed[key]),key
        assert np.all(fixed['rank_strictly_closer']>=small['rank_strictly_closer']) and np.all(fixed['rank_tie_count']>=small['rank_tie_count'])
        assert np.all(fixed['recall'][:,:3]<=small['recall'][:,:3]+1e-12)
        for b,a,name,bp,ap in [(small,fixed,'fixed_target_competition',paths[0],paths[2]),(fixed,current,'target_change',paths[2],paths[1])]:
            comparisons.append(dict(model=model,name=name,before=bind(bp),after=bind(ap),paired=profiles.mean_intervals(features(a)-features(b),a['query_families'])))
    immutable(out/'density-contrasts.json',dict(status='complete',registration=bind(study.REG),dataset=ds,partition=partition,
        comparisons=comparisons,fixed_target_monotonicity=True,completed_utc=now()))


def movement(ds,partition):
    study.registry();out=study.directory(ds,partition);pre=read(out/'prepare.json');pr=read(out/'projection.json');a=np.load(checked(pr['arrays']))
    old=np.load(checked(read(checked(pre['inherited']['projection']))['arrays']));state=np.load(checked(pre['serving_state']))
    radius=state['chart_rms'][a['query_owner'][:4096]];base=old['queries_local'][:4096].astype(np.float64)
    values=np.stack([np.linalg.norm(a['queries_'+m][:4096].astype(np.float64)-base,axis=1)/radius for m in study.MODELS],axis=1)
    path=out/'movement.npz';np.savez_compressed(path,query_ids=a['query_ids'][:4096],query_families=a['query_families'][:4096],displacement=values)
    immutable(out/'movement.json',dict(status='complete',registration=bind(study.REG),dataset=ds,partition=partition,per_query=bind(path),
        metric_order=list(study.MODELS),normalization='Each point owner chart training RMS radius, not concatenated local frames.',
        mean_intervals=profiles.mean_intervals(values,a['query_families'][:4096]),quantiles=np.quantile(values,[.1,.5,.9,.95,.99],axis=0).T.tolist(),
        optimizer_development={m:study.statistics(a['optimizer_'+m][:4096]) for m in study.MODELS},
        interpretation='Switching the placement rule creates a new map version. Training coordinates remain fixed; independent arrivals into the new version do not move old coordinates.',completed_utc=now()))
