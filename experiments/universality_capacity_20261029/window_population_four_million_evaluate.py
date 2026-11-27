"""H14 fixed-atlas population profiles and controlled 2D/3D comparisons."""
from .common import *
from . import window_population_four_million as study
from .window_population_evaluate import groups,add_metadata,pair,feature_names
from .window_population_partition_score_v2 import partitioned_score as measured_score
from .hierarchy_score_ids_v3 import canonical_subtruth
from .hierarchy_seams import features
from experiments.universality_capacity_20261028 import profiles,observed_training,sources
from experiments.benchmark_20261019 import truth
import numpy as np
import time


def role_metadata(ds):
    r=study.registry();out=study.directory(ds);pre=read(out/'prepare.json')
    role=np.load(checked(pre['roles']));selected=role['selected_positions']
    old=np.load(checked(read(checked(r['inputs'][ds]['old_overview_projection']))['arrays']))
    return r,pre,role,selected,old


def reuse(ds):
    start=time.monotonic();r,pre,role,selected,old=role_metadata(ds);out=study.directory(ds);records=[]
    bindings={('1000000',model):b for model,b in r['inputs'][ds]['old_local_profiles'].items()}
    bindings.update({(pop,model):b for pop,models in r['inputs'][ds]['global_profiles'].items() for model,b in models.items()})
    for (population,model),binding in bindings.items():
        record=read(checked(binding));assert record['status']=='complete'
        value=dict(np.load(checked(record['per_query'])))
        if model.startswith('global_'):
            assert np.array_equal(value['query_ids'],role['query_ids'][:4096])
            assert np.array_equal(value['query_families'],role['query_families'][:4096])
            value=profiles.subset(value,selected)
        assert np.array_equal(value['query_ids'],role['query_ids'][selected])
        assert np.array_equal(value['query_families'],role['query_families'][selected])
        assert np.array_equal(value['inverse_budget'],profiles.inverse_budgets(value))
        add_metadata(value,role,selected,old)
        tk='small_truth' if population=='1000000' else 'fixed_truth' if population.endswith('fixed1000000') else 'current_truth'
        source_path=checked(pre[tk]);full=observed_training.load_truth(source_path.parent)
        subset=canonical_subtruth(full,selected,role['query_ids'][selected])
        for k in ('offsets','ids','weights'):assert np.array_equal(value['truth_'+k],subset[k]),k
        tag=population+'-'+model;path=out/(tag+'.npz')
        np.savez_compressed(path,**{k:v for k,v in value.items() if isinstance(v,np.ndarray)})
        immutable(out/(tag+'.json'),dict(status='complete',registration=bind(study.REG),dataset=ds,population=population,model=model,
            queries=len(selected),references=study.SMALL if population=='1000000' else study.LARGE,
            inherited_profile=binding,inherited_rank_seconds=record.get('rank_seconds'),new_rank_seconds=0,
            per_query=bind(path),groups=groups(value),density=record['density'],truth_manifest=bind(source_path),
            scope='Exact identity/target checked subset of retained sufficient statistics. Existing local 1M profiles already use these1024families. Global context profiles subset4096→1024. Global reference-coordinate cache was explicitly retired; this derives profiles without revalidating/recreating those bytes.',
            promotion='Not assessed',completed_utc=now()))
        records.append(bind(out/(tag+'.json')))
    immutable(out/'baseline-subsets.json',dict(status='complete',registration=bind(study.REG),dataset=ds,profiles=records,
        exact_identity_and_flat_target_subset=True,inverse_budgets_recomputed_exact=True,elapsed_seconds=time.monotonic()-start,completed_utc=now()))


def score_attempt(ds,population,model):
    r=study.registry();out=study.directory(ds);p=out/f'projection-d{study.dimension(model)}.json'
    receipt=ROOT/'jobs'/f'42-window4m-project-{ds}-{study.dimension(model)}'/'receipt.json'
    assert receipt.exists()
    if p.exists() and read(p).get('status')=='complete':
        score(ds,population,model);result=dict(scientific_status='complete',profile=bind(out/(population+'-'+model+'.json')))
    else:
        result=dict(scientific_status='unresolved',reason='Projection attempt has no valid output; independent dimension remains eligible.',projection_attempt=bind(receipt))
    immutable(out/(population+'-'+model+'-attempt.json'),dict(status='complete',registration=bind(study.REG),dataset=ds,population=population,model=model,**result,completed_utc=now()))

def score(ds, population, model):
    start = time.monotonic(); r, pre, role, positions, old = role_metadata(ds)
    assert population in study.POPULATIONS and model in study.D2+study.D3
    out = study.directory(ds); projection_path=out/f'projection-d{study.dimension(model)}.json'; pr = read(projection_path); a = np.load(checked(pr['arrays']))
    n = study.LARGE
    key = study.KEYS[model]; qm = a['queries_'+key]; rm = a['reference_'+key][:n]
    qi = np.asarray(role['query_ids'], np.int64); ri = np.asarray(role['reference_ids'][:n], np.int64)
    qo, ro = a['query_owner'], a['reference_owner'][:n]
    truth_key = 'fixed_truth' if population.endswith('fixed1000000') else 'small_truth' if population == '1000000' else 'current_truth'
    trpath = checked(pre[truth_key]); tr = observed_training.load_truth(trpath.parent)
    assert tr['query_ids_sha256'] == truth.array_sha256(qi)
    assert tr['reference_ids_sha256'] == truth.array_sha256(ri)
    assert tr['reference_ids_set_sha256'] == truth.array_sha256(np.sort(ri))
    pilot = np.arange(4096, 4352); tick = time.monotonic()
    measured_score(qm[pilot], rm, qi[pilot], ri, canonical_subtruth(tr, pilot, qi[pilot]), qo[pilot], ro, True)
    pilot_seconds = time.monotonic()-tick
    forecast = 4*pilot_seconds*len(positions)/len(pilot)+60
    bound = r['score_seconds']; tag = population+'-'+model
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
        population=population, model=model, queries=len(positions), references=n, projection=bind(projection_path), reference_ids_sha256=pr['reference_ids_sha256'], reference_owner_sha256=pr['reference_owner_sha256'],
        per_query=bind(path), truth_manifest=bind(trpath), groups=groups(value), density=density, rank_seconds=rank_seconds,
        validity='Frozen identities, same exact coordinates at old points, qualified exhaustive source anchors and exact FP64 restricted map ranks with complete fractional target mass.',
        mechanism='Fixed atlas under four-million-point competition. Same overview/windows/support; local dimension, anchors and arrival objective have matched controls.',
        utility='Quality, tails, coverage, candidate payload, source-distance excess and density; coordinate-generation cost is separate from the inherited complete-serving benchmark.',
        uncertainty='Conditional2000family intervals for exactly1024 exposed density-development queries, one fixed atlas per dataset; not fit/draw variability or simultaneous intervals.',
        promotion='Not assessed', source_pca_verified_rows=source.verified_rows,
        elapsed_seconds=time.monotonic()-start, completed_utc=now()))
    source.close()


def available(ds,population):
    out=study.directory(ds);data={};bindings={};records={}
    for model in (*study.D2,*study.D3,'global_d2','global_d3'):
        path=out/(population+'-'+model+'.json')
        if not path.exists():continue
        record=read(path);assert record['status']=='complete'
        data[model]=dict(np.load(checked(record['per_query'])));bindings[model]=bind(path);records[model]=record
    return data,bindings,records


def compare(ds,population):
    r=study.registry();out=study.directory(ds);data,bindings,records=available(ds,population);comparisons=[];missing=[]
    pairs=[('global_d2','overview_window','window_filter'),('overview_window','local_anchor_overview','restricted_anchor_insertion'),
        ('local_anchor_overview','local_bary','local_geometry'),('local_bary','local_attraction','arrival_objective_2d'),
        ('overview_window','local_attraction','local_system_2d'),('d3_barycenter','d3_attraction','arrival_objective_3d'),
        ('local_bary','d3_barycenter','dimension_barycenter'),('local_attraction','d3_attraction','dimension_attraction'),
        ('local_bary','d3_attraction','dimension_and_arrival')]
    contrasts=[(name,{before:-1,after:1}) for before,after,name in pairs]
    contrasts.append(('dimension_objective_interaction',dict(local_bary=1,local_attraction=-1,d3_barycenter=-1,d3_attraction=1)))
    for name,coefs in contrasts:
        absent=[model for model in coefs if model not in data]
        if absent:missing.append(dict(name=name,missing_models=absent));continue
        first=data[next(iter(coefs))]
        for model in coefs:
            pair(first,data[model],same_coverage=name!='window_filter')
            if name!='window_filter':assert np.array_equal(first['eligible_reference_count'],data[model]['eligible_reference_count'])
        if any(model in study.D3 for model in coefs) and any(model in study.D2 for model in coefs):
            ps=[read(out/f'projection-d{dim}.json') for dim in (2,3)]
            for key in ('reference_ids_sha256','reference_owner_sha256'):assert ps[0][key]==ps[1][key],key
        delta=sum(c*features(data[model]) for model,c in coefs.items());families=first['query_families']
        cohorts=dict(all=np.arange(len(families)),original_source_boundary=np.flatnonzero(first['boundary']),
            original_source_interior=np.flatnonzero(~first['boundary']),overview_boundary=np.flatnonzero(first['overview_boundary']),overview_interior=np.flatnonzero(~first['overview_boundary']))
        cohorts.update({f'overview_window_{label}':np.flatnonzero(first['query_owner']==label) for label in range(16)})
        group={label:profiles.mean_intervals(delta[ix],families[ix]) for label,ix in cohorts.items() if len(ix)>=30}
        ci=np.asarray(group['all']['ci95_percentile'])
        comparisons.append(dict(name=name,coefficients=coefs,inputs={m:bindings[m] for m in coefs},groups=group,
            useful_frontier=None if name=='dimension_objective_interaction' else dict(useful_B15=bool(ci[0,0]>.005),B2000_guard=bool(ci[2,0]>=-.005),zero_B15_guard=bool(ci[6,1]<=.01))))
    base=data['global_d2']
    immutable(out/(population+'-contrasts.json'),dict(status='complete',registration=bind(study.REG),dataset=ds,population=population,
        inputs=bindings,comparisons=comparisons,unavailable=missing,feature_names=feature_names(base),scientific_status='partial' if missing else 'complete',
        validity='Exact query/family/target/budget/owner and appropriate coverage/eligible-count identities; cross-dimensional full-reference owner and ID hashes match.',
        mechanism='Fixed layouts with larger unseen populations; anchor restriction, local geometry, arrival objective and dimension are declared separate contrasts. Native2D/3D fits differ in stream,scale and compute.',
        uncertainty='Conditional2000family intervals;1024exposed development families per dataset, not fit/draw variability or simultaneous intervals.',
        utility='Full profile including tails/coverage/cost remains necessary. Global3D is retained context, not a controlled local-system contrast.',promotion='Not assessed',completed_utc=now()))


def density(ds):
    study.registry();out=study.directory(ds);comparisons=[];missing=[];cells=[available(ds,pop) for pop in study.POPULATIONS]
    for model in (*study.D2,*study.D3,'global_d2','global_d3'):
        if any(model not in data for data,bindings,records in cells):missing.append(dict(model=model));continue
        small,current,fixed=[data[model] for data,bindings,records in cells];paths=[bindings[model] for data,bindings,records in cells]
        pair(small,fixed,same_budgets=False)
        assert np.all(fixed['rank_strictly_closer']>=small['rank_strictly_closer'])
        assert np.all(fixed['rank_tie_count']>=small['rank_tie_count'])
        assert np.all(fixed['recall'][:,:3]<=small['recall'][:,:3]+1e-12)
        assert np.all(fixed['eligible_reference_count']>=small['eligible_reference_count'])
        pair(fixed,current,same_truth=False,same_coverage=False)
        pair(small,current,same_truth=False,same_coverage=False,same_budgets=False)
        for b,a,label,bp,ap in ((small,fixed,'fixed1m_target_competition',paths[0],paths[2]),(fixed,current,'changed_source_targets',paths[2],paths[1]),(small,current,'total_population_change',paths[0],paths[1])):
            comparisons.append(dict(model=model,name=label,before=bp,after=ap,paired=profiles.mean_intervals(features(a)-features(b),a['query_families'])))
    immutable(out/'density-contrasts.json',dict(status='complete',registration=bind(study.REG),dataset=ds,comparisons=comparisons,unavailable=missing,
        scientific_status='partial' if missing else 'complete',feature_names=feature_names(cells[0][0]['global_d2']),
        fixed_target_coverage_preserved_and_fixed_budget_monotonicity='verified for every available model',
        scope='Same1024families/fixedmaps. Original1Mtargets under4Mcompetition separate from changedcurrent4Mtargets. Fractional-population budgets grow; monotonicity is asserted only atB15/B250/B2000.',promotion='Not assessed',completed_utc=now()))
