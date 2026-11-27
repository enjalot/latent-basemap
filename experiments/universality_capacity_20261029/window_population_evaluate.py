"""Matched density-role profiles; fixed-target competition and local controls."""
from .common import *
from . import window_population as study
from .hierarchy_evaluate import measured_score
from .hierarchy_score_ids_v3 import canonical_subtruth
from .hierarchy_seams import summary, features
from experiments.universality_capacity_20261028 import profiles, observed_training, sources
from experiments.benchmark_20261019 import truth
import numpy as np
import time


def groups(value):
    cohorts = dict(all=np.arange(len(value['query_ids'])),
        original_source_boundary=np.flatnonzero(value['boundary']),
        original_source_interior=np.flatnonzero(~value['boundary']),
        overview_boundary=np.flatnonzero(value['overview_boundary']),
        overview_interior=np.flatnonzero(~value['overview_boundary']))
    result = {}
    for name, ix in cohorts.items():
        if len(ix) < 30: continue
        v = summary(profiles.subset(value, ix))
        v['overview_window_cohorts'] = v.pop('source_window_cohorts')
        result[name] = v
    return result


def role_metadata(ds):
    r = study.registry(); out = study.directory(ds); pre = read(out/'prepare.json')
    role = np.load(checked(pre['roles'])); selected = role['selected_positions']
    old = np.load(checked(read(checked(r['inputs'][ds]['projection']))['arrays']))
    return r, pre, role, selected, old


def add_metadata(value, role, selected, old):
    value.update(query_ids=role['query_ids'][selected], query_families=role['query_families'][selected],
        query_pack_positions=role['query_positions'][selected], query_owner=old['query_owner'][selected],
        boundary=old['query_boundary_margin'][selected] < .1,
        overview_boundary=old['overview_query_boundary_margin'][selected] < .1)
    return value


def reuse(ds):
    """Subset inherited sufficient statistics, including flattened target ranks."""
    start = time.monotonic(); r, pre, role, selected, old = role_metadata(ds); out = study.directory(ds); records = []
    for tag, binding in r['inputs'][ds]['baseline_profiles'].items():
        record = read(checked(binding)); original = dict(np.load(checked(record['per_query'])))
        assert np.array_equal(original['query_ids'], role['query_ids'][:4096])
        assert np.array_equal(original['query_families'], role['query_families'][:4096])
        value = profiles.subset(original, selected)
        assert np.array_equal(value['query_ids'], role['query_ids'][selected])
        assert np.array_equal(value['inverse_budget'], profiles.inverse_budgets(value))
        add_metadata(value, role, selected, old)
        population, model = tag.split('-', 1)
        source_path = checked(pre['small_truth'] if population == '262144' else pre['current_truth'])
        full = observed_training.load_truth(source_path.parent)
        subset = canonical_subtruth(full, selected, role['query_ids'][selected])
        for k in ('offsets', 'ids', 'weights'): assert np.array_equal(value['truth_'+k], subset[k]), k
        path = out/(tag+'.npz'); np.savez_compressed(path, **{k: v for k, v in value.items() if isinstance(v, np.ndarray)})
        immutable(out/(tag+'.json'), dict(status='complete', registration=bind(study.REG), dataset=ds,
            population=population, model=model, queries=len(selected), references=int(population),
            inherited_profile=binding, inherited_rank_seconds=record.get('rank_seconds'),
            per_query=bind(path), groups=groups(value), density=record['density'], truth_manifest=bind(source_path),
            scope='Exact subset of retained per-query statistics to the prospectively frozen density role. Original score/coordinates unchanged; original source-window cohort labels replaced only in this derived copy by the frozen overview owner for matched summaries.',
            new_rank_seconds=0, promotion='Not assessed', completed_utc=now()))
        records.append(bind(out/(tag+'.json')))
    immutable(out/'baseline-subsets.json', dict(status='complete', registration=bind(study.REG), dataset=ds,
        profiles=records, exact_identity_and_flat_target_subset=True, inverse_budgets_recomputed_exact=True,
        elapsed_seconds=time.monotonic()-start, completed_utc=now()))


def score(ds, population, model):
    start = time.monotonic(); r, pre, role, positions, old = role_metadata(ds)
    assert population in study.POPULATIONS and model in study.MODELS
    assert population != '262144' or model == 'local_bary'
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
        mechanism='Candidate population changes without refitting. Within a population, declared restriction/anchor/geometry/arrival factors have matched controls.',
        utility='Quality, tails, coverage, candidate payload, source-distance excess and density; coordinate-generation cost is separate from the inherited complete-serving benchmark.',
        uncertainty='Conditional2000family intervals for exactly1024 exposed density-development queries, one fixed atlas per dataset; not fit/draw variability or simultaneous intervals.',
        promotion='Not assessed', source_pca_verified_rows=source.verified_rows,
        elapsed_seconds=time.monotonic()-start, completed_utc=now()))
    source.close()


def feature_names(a):
    return ['recall:'+str(v) for v in a['budget_labels']]+['zero:'+str(v) for v in a['budget_labels']]+[
        'coverage', 'mean_source_excess']+['unreachable:'+str(v) for v in profiles.TARGETS]+['loaded_candidates']


def pair(before, after, same_truth=True, same_coverage=True, same_budgets=True):
    keys = ['query_ids', 'query_families', 'query_pack_positions', 'query_owner', 'boundary', 'overview_boundary']
    if same_truth: keys += ['truth_offsets', 'truth_ids', 'truth_weights']
    if same_coverage: keys += ['coverage']
    if same_budgets: keys += ['budget_labels']
    for k in keys: assert np.array_equal(before[k], after[k]), k


def compare(ds, population):
    study.registry(); out = study.directory(ds); comparisons = []; missing = []; names = None
    candidates = [('overview_window', 'local_anchor_overview', 'restricted_anchor_insertion'),
                  ('local_anchor_overview', 'local_bary', 'local_geometry'),
                  ('local_bary', 'local_attraction', 'arrival_objective'),
                  ('overview_window', 'local_attraction', 'local_system')]
    if population != '1000000-fixed262144': candidates = [('overview_all', 'overview_window', 'window_filter'), *candidates]
    for bm, am, label in candidates:
        paths = [out/(population+'-'+m+'.json') for m in (bm, am)]
        absent = [str(p) for p in paths if not p.exists()]
        if absent: missing.append(dict(name=label, absent=absent)); continue
        records = [read(p) for p in paths]; before, after = [dict(np.load(checked(v['per_query']))) for v in records]
        pair(before, after, same_coverage=label != 'window_filter')
        if label != 'window_filter': assert np.array_equal(before['eligible_reference_count'], after['eligible_reference_count'])
        c = profiles.mean_intervals(features(after)-features(before), after['query_families']); ci = np.asarray(c['ci95_percentile'])
        comparisons.append(dict(name=label, before=bind(paths[0]), after=bind(paths[1]), paired=c,
            useful_frontier=dict(useful_B15=bool(ci[0, 0] > .005), B2000_guard=bool(ci[2, 0] >= -.005), zero_B15_guard=bool(ci[6, 1] <= .01))))
        names = feature_names(after)
    immutable(out/(population+'-contrasts.json'), dict(status='complete', registration=bind(study.REG), dataset=ds,
        population=population, comparisons=comparisons, unavailable=missing, feature_names=names,
        scientific_status='partial' if missing else 'complete',
        scope='Available matched pairs only, selected solely by artifact availability after terminal score attempts. Missing pairs remain unresolved. No unrestricted-root fixed262144-target profile was admitted.',
        completed_utc=now()))


def density(ds):
    study.registry(); out = study.directory(ds); comparisons = []; missing = []; names = None
    for model in study.MODELS:
        paths = [out/(p+'-'+model+'.json') for p in study.POPULATIONS]
        absent = [str(p) for p in paths if not p.exists()]
        if absent: missing.append(dict(model=model, absent=absent)); continue
        small, current, fixed = [dict(np.load(checked(read(p)['per_query']))) for p in paths]
        pair(small, fixed, same_budgets=False)
        assert np.all(fixed['rank_strictly_closer'] >= small['rank_strictly_closer'])
        assert np.all(fixed['rank_tie_count'] >= small['rank_tie_count'])
        assert np.all(fixed['recall'][:, :3] <= small['recall'][:, :3]+1e-12)
        assert np.all(fixed['eligible_reference_count'] >= small['eligible_reference_count'])
        pair(fixed, current, same_truth=False, same_coverage=False)
        pair(small, current, same_truth=False, same_coverage=False, same_budgets=False)
        for b, a, label, bp, ap in ((small, fixed, 'fixed262144_target_competition', paths[0], paths[2]),
                                    (fixed, current, 'changed_source_targets', paths[2], paths[1]),
                                    (small, current, 'total_population_change', paths[0], paths[1])):
            comparisons.append(dict(model=model, name=label, before=bind(bp), after=bind(ap),
                paired=profiles.mean_intervals(features(a)-features(b), a['query_families'])))
        names = feature_names(current)
    immutable(out/'density-contrasts.json', dict(status='complete', registration=bind(study.REG), dataset=ds,
        comparisons=comparisons, unavailable=missing, feature_names=names,
        scientific_status='partial' if missing else 'complete',
        fixed_target_coverage_preserved_and_fixed_budget_monotonicity='verified for each available model',
        scope='Same frozen map and query families. Original262144targets under1Mcompetition are separate from changedcurrent1Mtargets. Scaled budgets change absolute size; monotonicity is asserted only for B15/B250/B2000.',
        completed_utc=now()))
