"""Matched2D/3D atlas factorial, density and parent/child diagnostics."""
from .common import *
from . import overview_detail_dimension as study
from .window_population_evaluate import groups,add_metadata,pair,feature_names
from .window_population_partition_score_v2 import partitioned_score as measured_score
from .hierarchy_score_ids_v3 import canonical_subtruth
from .hierarchy_seams import summary,features
from experiments.universality_capacity_20261028 import profiles,observed_training,sources
from experiments.benchmark_20261019 import truth
import numpy as np
import time

def role_metadata(ds):
    r = study.registry(); out = study.directory(ds); pre = read(out/'prepare.json')
    role = np.load(checked(pre['roles'])); selected = role['selected_positions']
    old = np.load(checked(read(checked(r['inputs'][ds]['projection']))['arrays']))
    return r, pre, role, selected, old


def score(ds, population, model):
    start = time.monotonic(); r, pre, role, positions, old = role_metadata(ds)
    assert population in study.POPULATIONS and model in study.MODELS
    out = study.directory(ds); pr = read(out/'projection.json'); a = np.load(checked(pr['arrays']))
    n = study.SMALL if population == '262144' else study.LARGE
    key = study.KEYS[model]; qm = a['queries_'+key]; rm = a['reference_'+key][:n]
    qi = np.asarray(a['query_ids'], np.int64); ri = np.asarray(a['reference_ids'][:n], np.int64)
    qo, ro = a['query_owner'], a['reference_owner'][:n]
    truth_key = 'fixed_truth' if population.endswith('fixed262144') else 'small_truth' if population == '262144' else 'current_truth'
    trpath = checked(pre[truth_key]); tr = observed_training.load_truth(trpath.parent)
    assert tr['query_ids_sha256'] == truth.array_sha256(qi)
    assert tr['reference_ids_sha256'] == truth.array_sha256(ri)
    assert tr['reference_ids_set_sha256'] == truth.array_sha256(np.sort(ri))
    pilot = np.arange(4096, 4352); tick = time.monotonic()
    measured_score(qm[pilot], rm, qi[pilot], ri, canonical_subtruth(tr, pilot, qi[pilot]), qo[pilot], ro, True)
    pilot_seconds = time.monotonic()-tick
    forecast = 4*pilot_seconds*len(positions)/len(pilot)+60
    bound = study.score_seconds(population); tag = population+'-'+model
    immutable(out/(tag+'-cost.json'), dict(status='admitted' if forecast < bound-(time.monotonic()-start) else 'resource_limited',
        registration=bind(study.REG), calibration_rows=len(pilot), pilot_seconds=pilot_seconds,
        forecast_remaining_seconds=forecast, bound_seconds=bound,
        formula='4*calibration256 elapsed*1024/256+60', created_utc=now()))
    assert forecast < bound-(time.monotonic()-start)
    use = canonical_subtruth(tr, positions, qi[positions]); tick = time.monotonic()
    value = measured_score(qm[positions], rm, qi[positions], ri, use, qo[positions], ro, True)
    rank_seconds = time.monotonic()-tick
    source = sources.Source(ds); reference = source.role('reference_clean', n)
    assert np.array_equal(reference.ids, ri)
    q, pos, _ = study.atlas.query_pack(ds, study.atlas.registry()); qx = q['vectors'][pos[positions]]
    top = value['map_top15_reference_positions']; assert (top >= 0).all()
    unique, inv = np.unique(top, return_inverse=True); x = reference[unique]; lookup = inv.reshape(top.shape)
    excess = np.empty(top.shape, np.float64)
    for i in range(len(positions)):
        d = truth.source_distances(qx[i], x[lookup[i]], 'cosine')
        excess[i] = np.maximum(np.asarray(d, np.float64)-float(use['cutoff'][i]), 0)
    value.update(top15_source_distance_excess=excess, inverse_budget=profiles.inverse_budgets(value))
    add_metadata(value, role, positions, old)
    assert np.array_equal(value['query_owner'], qo[positions])
    assert np.allclose(value['excluded_mass'][:, None]+value['eligible_but_missed']+value['recall'], 1, atol=1e-12, rtol=0)
    density = []
    for label in range(16):
        z = np.asarray(rm[ro == label], np.float64); _, counts = np.unique(z, axis=0, return_counts=True)
        assert len(z) > 15
        density.append(dict(window=label, rows=len(z), rms_radius=float(np.sqrt(np.square(z-z.mean(0)).sum(1).mean())),
            unique_coordinates=len(counts), collision_rows=int(counts[counts > 1].sum()), largest_collision=int(counts.max())))
    path = out/(tag+'.npz'); np.savez_compressed(path, **{k: v for k, v in value.items() if isinstance(v, np.ndarray)})
    immutable(out/(tag+'.json'), dict(status='complete', registration=bind(study.REG), dataset=ds,
        population=population, model=model, queries=len(positions), references=n, projection=bind(out/'projection.json'),
        per_query=bind(path), truth_manifest=bind(trpath), groups=groups(value), density=density, rank_seconds=rank_seconds,
        validity='Frozen identities, same exact coordinates at old points, qualified exhaustive source anchors and exact FP64 restricted map ranks with complete fractional target mass.',
        mechanism='Native3D local geometry under identical overview owners/source anchors, paired with retained2Dcontrols; dimension and arrival effects remain separate.',
        utility='Quality, tails, coverage, candidate payload, source-distance excess and density; coordinate-generation cost is separate from the inherited complete-serving benchmark.',
        uncertainty='Conditional2000family intervals for exactly1024 exposed density-development queries, one fixed atlas per dataset; not fit/draw variability or simultaneous intervals.',
        promotion='Not assessed', source_pca_verified_rows=source.verified_rows,
        elapsed_seconds=time.monotonic()-start, completed_utc=now()))
    source.close()


def inputs(ds,population):
    r=study.registry();out=study.directory(ds)
    return dict(r['inputs'][ds]['controls'][population],
        d3_barycenter=dict(path=str(out/(population+'-local_bary.json'))),
        d3_attraction=dict(path=str(out/(population+'-local_attraction.json'))))


def values(ds,population):
    bindings=inputs(ds,population);available={};actual={}
    for name,b in bindings.items():
        path=Path(b['path'])
        if not path.exists():continue
        if 'sha256' in b:checked(b)
        record=read(path);assert record['status']=='complete'
        available[name]=dict(np.load(checked(record['per_query'])));actual[name]=bind(path)
    first=next(iter(available.values()))
    for v in available.values():
        pair(first,v)
        assert np.array_equal(v['eligible_reference_count'],first['eligible_reference_count'])
    return available,actual


def compare(ds,population):
    r=study.registry();out=study.directory(ds);data,bindings=values(ds,population);comparisons=[];missing=[]
    base=data['d2_barycenter'];families=base['query_families'];cohorts=dict(all=np.arange(len(families)),
        original_source_boundary=np.flatnonzero(base['boundary']),original_source_interior=np.flatnonzero(~base['boundary']),
        overview_boundary=np.flatnonzero(base['overview_boundary']),overview_interior=np.flatnonzero(~base['overview_boundary']))
    cohorts.update({f'overview_window_{label}':np.flatnonzero(base['query_owner']==label) for label in range(16)})
    for name,coefficients in study.CONTRASTS.items():
        needed=[model for model,c in zip(study.ORDER,coefficients) if c]
        absent=[model for model in needed if model not in data]
        if absent:missing.append(dict(name=name,missing_models=absent));continue
        delta=sum(c*features(data[model]) for model,c in zip(study.ORDER,coefficients) if c)
        groups={name:profiles.mean_intervals(delta[ix],families[ix]) for name,ix in cohorts.items() if len(ix)>=30}
        ci=np.asarray(groups['all']['ci95_percentile'])
        comparisons.append(dict(name=name,coefficients=coefficients,groups=groups,
            useful_frontier=None if name=='dimension_objective_interaction' else dict(useful_B15=bool(ci[0,0]>.005),B2000_guard=bool(ci[2,0]>=-.005),zero_B15_guard=bool(ci[6,1]<=.01))))
    immutable(out/(population+'-factorial.json'),dict(status='complete',registration=bind(study.REG),dataset=ds,population=population,
        inputs=bindings,model_order=study.ORDER,comparisons=comparisons,unavailable=missing,feature_names=feature_names(base),
        scientific_status='partial' if missing else 'complete',validity='Exactquery/family/target/budget/owner/coverage/eligiblecount identities. All1M2Dcoordinates reconstructed exactly before3Dprofiles.',
        mechanism='Dimension and arrival-objective effects conditional on native2D/3Dfits at the same graphs/owners/anchors. Fitstream,scale andcompute differ; no representation-only attribution or optimizer convergence claim.',
        utility='Absolute fullprofiles, tails, coverage, density, sourceexcess, cohorts and measured insertion costs remain separate from the factorial.',
        promotion='Not assessed',uncertainty='Conditional2000family intervals,1024exposed densitydevelopment queries; not fit/draw variability or simultaneous intervals.',completed_utc=now()))


def density(ds):
    study.registry();out=study.directory(ds);comparisons=[];missing=[]
    cells=[values(ds,pop) for pop in study.POPULATIONS]
    for model in study.ORDER:
        if any(model not in v for v,b in cells):missing.append(dict(model=model));continue
        small,current,fixed=[v[model] for v,b in cells];paths=[b[model] for v,b in cells]
        pair(small,fixed,same_budgets=False)
        assert np.all(fixed['rank_strictly_closer']>=small['rank_strictly_closer'])
        assert np.all(fixed['rank_tie_count']>=small['rank_tie_count'])
        assert np.all(fixed['recall'][:,:3]<=small['recall'][:,:3]+1e-12)
        assert np.all(fixed['eligible_reference_count']>=small['eligible_reference_count'])
        pair(fixed,current,same_truth=False,same_coverage=False)
        pair(small,current,same_truth=False,same_coverage=False,same_budgets=False)
        for b,a,label,bp,ap in ((small,fixed,'fixed262144_target_competition',paths[0],paths[2]),
            (fixed,current,'changed_source_targets',paths[2],paths[1]),(small,current,'total_population_change',paths[0],paths[1])):
            comparisons.append(dict(model=model,name=label,before=bp,after=ap,paired=profiles.mean_intervals(features(a)-features(b),a['query_families'])))
    immutable(out/'density-contrasts.json',dict(status='complete',registration=bind(study.REG),dataset=ds,comparisons=comparisons,unavailable=missing,
        scientific_status='partial' if missing else 'complete',feature_names=feature_names(cells[0][0]['d2_barycenter']),
        fixed_target_coverage_and_fixed_budget_monotonicity=True,scope='Same1024queries/fixedmaps. Original262Ktargets under1Mcompetition vschangedcurrenttargets. Scaledbudgets grow; monotonicity is onlyB15/B250/B2000.',completed_utc=now()))


def movement(ds):
    r=study.registry();out=study.directory(ds);inp=r['inputs'][ds];pr=read(out/'projection.json');a=np.load(checked(pr['arrays']))
    old=np.load(checked(read(checked(inp['population_projection']))['arrays']));pre=read(out/'prepare.json');roles=np.load(checked(pre['roles']));ix=roles['selected_positions']
    root=np.load(checked(read(checked(inp['global_fit']))['coordinates'])).astype(np.float64)
    root_rms=np.sqrt(np.square(root-root.mean(0)).sum(1).mean());assert root_rms>0
    radius=np.load(checked(pre['serving_state']))['chart_rms'][a['query_owner'][ix]]
    names=[];columns=[]
    for dim in (2,3):
        target=old['queries_global'][ix].astype(np.float64)
        if dim==3:target=np.column_stack([target,np.zeros(len(ix))])
        for mode in ('barycenter','attraction'):
            z=a[f'queries_d{dim}_{mode}_aligned'][ix].astype(np.float64)
            sibling=a[f'queries_d{dim}_{mode}_sibling_aligned'][ix].astype(np.float64)
            names += [f'd{dim}_{mode}_root_child',f'd{dim}_{mode}_sibling']
            columns += [np.linalg.norm(z-target,axis=1)/root_rms,np.linalg.norm(z-sibling,axis=1)/root_rms]
    names += ['d3_attraction_version_displacement_over_chart_rms','d3_barycenter_absolute_height_over_root_rms','d3_attraction_absolute_height_over_root_rms']
    columns += [np.linalg.norm(a['queries_attraction'][ix].astype(np.float64)-a['queries_local'][ix],axis=1)/radius,
        np.abs(a['queries_d3_barycenter_aligned'][ix,2])/root_rms,np.abs(a['queries_d3_attraction_aligned'][ix,2])/root_rms]
    matrix=np.stack(columns,axis=1);families=a['query_families'][ix];dimdelta=matrix[:,4:8]-matrix[:,:4]
    path=out/'movement.npz';np.savez_compressed(path,query_ids=a['query_ids'][ix],query_families=families,metrics=matrix,dimension_deltas=dimdelta)
    immutable(out/'movement.json',dict(status='complete',registration=bind(study.REG),dataset=ds,per_query=bind(path),metric_order=names,
        mean_intervals=profiles.mean_intervals(matrix,families),quantiles=np.quantile(matrix,[.1,.5,.9,.95,.99],axis=0).T.tolist(),
        dimension_delta_order=['barycenter_root_child','barycenter_sibling','attraction_root_child','attraction_sibling'],dimension_deltas=profiles.mean_intervals(dimdelta,families),
        optimizer_development=study.arrival.statistics(a['optimizer_attraction'][ix]),
        scope='Training-only similarity alignment to fixed2Doverview,embeddedz=0for3D. Parent/child and original sibling disagreement are diagnostics,not comparable interchart rankings or continuouspan/semanticseam claims. Out-of-plane orientation is a chosen numerical gauge. Mapversionmovement is distinct from invariantoldcoordinates when more arrivals enter.',completed_utc=now()))
