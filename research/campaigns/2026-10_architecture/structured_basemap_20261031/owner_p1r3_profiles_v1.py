"""The original 98 R3 profiles, with full ties and the registered tail units.

Saved point maps are the only model inputs. The five execution groups partition
the frozen roster; they do not choose endpoints or change any scientific gate.
"""
from pathlib import Path
import gc
import math
import sys
import time
import traceback
import numpy as np
from threadpoolctl import threadpool_limits, threadpool_info
from experiments.benchmark_20261019.truth import array_sha256
from .durable_common import bind, checked, read, write
from .owner_p1r3_fit_v1 import resolve_producers
from .owner_r4_truth_v1 import CanonicalRows, bundle
from .owner_r4_profiles_v1 import unbundle
from .architecture_truth_v1 import canonical_block, ordered_distances, complete_truth_identity
from .architecture_profiles_v1 import point_window_rank, score_from_rank


def array(binding, mmap=None):
    return np.load(checked(binding), mmap_mode=mmap, allow_pickle=False)


def inverse_budgets(profile):
    """Exact minimum integer budgets for the original five source-mass targets."""
    counts = profile['eligible_reference_count']
    result = np.full((len(counts), 5), np.inf, np.float64)
    for row, count in enumerate(counts):
        lo, hi = profile['truth_offsets'][row:row + 2]
        strict = profile['rank_strictly_closer'][lo:hi]
        valid = strict >= 0
        s = strict[valid]
        t = profile['rank_tie_count'][lo:hi][valid]
        w = profile['truth_weights'][lo:hi][valid]
        def mass(budget):
            return float(np.sum(w * np.clip((budget - s) / t, 0, 1), dtype=np.float64)) if len(w) else 0.
        for col, target in enumerate((1.5, 3.75, 7.5, 11.25, 13.5)):
            if mass(int(count)) < target:
                continue
            low, high = 0, int(count)
            while low < high:
                middle = (low + high) // 2
                if mass(middle) >= target:
                    high = middle
                else:
                    low = middle + 1
            if mass(low) < target or (low and mass(low - 1) >= target):
                raise AssertionError('Minimum integer recovery budget is inconsistent')
            result[row, col] = low
    return result


def number(value):
    value = float(value)
    if math.isnan(value):
        return None
    if math.isinf(value):
        return 'positive_infinity' if value > 0 else 'negative_infinity'
    return value


def distribution(values):
    values = np.asarray(values, np.float64)
    if values.ndim != 1:
        raise ValueError('One scalar per query is required')
    defined = values[~np.isnan(values)]
    finite = values[np.isfinite(values)]
    ordered = np.sort(defined)
    n = len(values)
    def mean(v):
        if not len(v) or (np.isposinf(v).any() and np.isneginf(v).any()):
            return None
        if np.isposinf(v).any():
            return 'positive_infinity'
        if np.isneginf(v).any():
            return 'negative_infinity'
        return math.fsum(float(x) for x in v) / len(v)
    quantiles = {str(p): number(ordered[math.ceil(p * len(ordered)) - 1]) if len(ordered) else None
                 for p in (.01, .05, .10, .50, .95, .99)}
    return dict(queries=n, defined=len(defined), undefined=n - len(defined), finite=len(finite),
        positive_infinity=int(np.isposinf(values).sum()), negative_infinity=int(np.isneginf(values).sum()),
        natural_mean=mean(defined) if len(defined) == n else None,
        conditional_defined_mean=mean(defined), conditional_finite_mean=mean(finite),
        defined_quantiles=quantiles, minimum=number(ordered[0]) if len(ordered) else None,
        maximum=number(ordered[-1]) if len(ordered) else None,
        conditional_finite_median=number(np.sort(finite)[math.ceil(.5 * len(finite)) - 1]) if len(finite) else None,
        finite_fraction_all_queries=len(finite) / n if n else None,
        quantile_scope='Empirical inverse CDF among defined values, including infinities; undefined counts retained.')


def source_excess(qsource, rsource, profile, truth):
    """Squared source distances of the map list; never source-rerank retrieval."""
    n = len(profile['coverage'])
    base = np.asarray(truth['source_top15_mean_squared_distance'], np.float64)
    if base.shape != (n,) or not np.isfinite(base).all() or np.any(base < 0):
        raise ValueError('Original full-fractional source15 baseline required')
    observed = np.full(n, np.nan, np.float64)
    returned = np.zeros(n, np.int64)
    for row in range(n):
        positions = profile['map_top15_reference_positions'][row]
        ids = profile['map_top15_reference_ids'][row]
        legal = positions >= 0
        positions, ids = positions[legal], ids[legal]
        returned[row] = len(positions)
        if len(positions) != 15:
            continue
        query = canonical_block(qsource, np.asarray([row], np.int64), 768)
        reference = canonical_block(rsource, positions, 768)
        distances = ordered_distances(query, reference)[0]
        if not np.isfinite(distances).all() or np.any(distances < 0):
            raise ValueError('Nonfinite or negative ordered squared source distance')
        order = np.lexsort((ids, distances))
        observed[row] = float(np.sum(distances[order], dtype=np.float64) / 15)
    ratio = np.full(n, np.nan, np.float64)
    valid = (base > 0) & np.isfinite(observed)
    ratio[valid] = observed[valid] / base[valid]
    return dict(map_top15_source_mean_squared_distance=observed,
        source_top15_mean_squared_distance=base.copy(), map_top15_source_excess=observed - base,
        map_top15_source_mean_ratio=ratio, map_top15_returned_count=returned,
        source_ratio_zero_denominator=base == 0)


def summarize(profile, families):
    n = len(families)
    masks = {'all': np.ones(n, bool)}
    masks.update({'source_radius_q' + str(i + 1): profile['source_radius_quartile'] == i for i in range(4)})
    if 'support_distance_quartile' in profile:
        masks.update({'support_distance_q' + str(i + 1): profile['support_distance_quartile'] == i for i in range(4)})
    masks.update({'family_size_' + label: profile['family_size_bin'] == i for i, label in
                  enumerate(('singleton1', 'small2to4', 'medium5to16', 'large17plus'))})
    if 'own_leaf' in profile:
        masks.update({'own_leaf_' + str(i): profile['own_leaf'] == i for i in range(15, 31)})
    result = {}
    for name, mask in masks.items():
        groups = len(np.unique(families[mask]))
        result[name] = dict(queries=int(mask.sum()), distinct_query_families=groups,
            interval_interpretation_supported=groups >= 30,
            scalar={k: distribution(profile[k][mask]) for k in
                    ('coverage', 'excluded_mass', 'eligible_reference_count', 'map_top15_source_excess',
                     'map_top15_source_mean_ratio', 'map_top15_returned_count')},
            per_budget={k: [distribution(profile[k][mask, col]) for col in range(6)] for k in
                        ('recall', 'conditional_recall', 'eligible_but_missed', 'zero_recovery')},
            inverse={str(target): distribution(profile['inverse_budget_10_25_50_75_90'][mask, col])
                     for col, target in enumerate((10, 25, 50, 75, 90))})
    return result


def selected(definition, spec):
    coords, route = definition['coordinates'], definition['routing']
    if spec['group'] == 'global':
        return route is None
    if spec['group'] == 'routes':
        return coords == 'inherited3Droot' and route is not None and route['updates'] == spec['endpoint']
    if spec['group'] == 'heads':
        return isinstance(coords, dict) and coords['head'] == spec['arm']
    raise ValueError('Unknown original roster execution group')


def run(spec, out):
    roster = read(checked(spec['consumer_roster']))
    science = read(checked(spec['scientific']))
    base = read(checked(spec['base_result']))['result']
    cohorts = read(checked(spec['cohorts_result']))['result']
    route = read(checked(spec['route_result']))['result'] if spec.get('route_result') else None
    head = read(checked(spec['head_result']))['result'] if spec.get('head_result') else None
    definitions = [d for d in roster['profiles'] if selected(d, spec)]
    if len(definitions) != {'global': 2, 'routes': 16, 'heads': 32}[spec['group']]:
        raise ValueError('Original roster group is incomplete')
    if head is not None and 'endpoints' not in head:
        return dict(profiles={}, unresolved={d['profile_id']: dict(reason=head,
                    status='undefined_original_hard_tree_prerequisite') for d in definitions},
                    scientific_rejection=False, original_roster=spec['consumer_roster'])
    records, costs = {}, {}
    started = time.monotonic()
    for panel in ('clean', 'fitted'):
        entries = [d for d in definitions if d['panel'] == panel]
        qrole, rrole = entries[0]['query_role'], entries[0]['reference_role']
        qn, rn = entries[0]['queries'], entries[0]['references']
        qr, rr = base['roles'][qrole], base['roles'][rrole]
        qi, qf, ri, rf = [array(r[k]) for r, k in ((qr, 'ids'), (qr, 'families'), (rr, 'ids'), (rr, 'families'))]
        if len(qi) != qn or len(ri) != rn:
            raise ValueError('Exact original full query and reference panels required')
        truth_binding = science['data']['truth_reuse'][panel]
        truth = unbundle(truth_binding)
        if truth.get('scope') != 'current_reference' or truth.get('complete_truth_identity') != complete_truth_identity(truth):
            raise ValueError('Complete original source truth identity required')
        for key, values in [('query_ids_sha256', qi), ('reference_ids_ordered_sha256', ri),
                            ('query_families_sha256', qf), ('reference_families_sha256', rf)]:
            if truth[key] != array_sha256(np.asarray(values, np.int64)):
                raise ValueError('Source truth population identity differs: ' + key)
        cohort = cohorts['panels'][panel]
        if cohort['truth'] != truth_binding or cohort['source_query'] != qr['canonical'] or cohort['source_reference'] != rr['canonical']:
            raise ValueError('Source cohort identity differs from profile')
        ca = {k: array(b) for k, b in cohort['arrays'].items()}
        if not np.array_equal(ca['query_ids'], qi) or not np.array_equal(ca['query_families'], qf):
            raise ValueError('Source cohort row order differs')
        qsource, rsource = CanonicalRows(qr['canonical'], qn), CanonicalRows(rr['canonical'], rn)
        try:
            for definition in entries:
                name = definition['profile_id']
                maps, paths = [], []
                try:
                    start = time.monotonic()
                    qc = rc = None
                    membership = None
                    qualified = True
                    if definition['routing'] is not None:
                        arm = definition['routing']['arm']
                        if route['updates'] != definition['routing']['updates']:
                            raise ValueError('Wrong saved routing endpoint')
                        membership = {r: route['arms'][arm]['roles'][r]['path'] for r in (qrole, rrole)}
                        paths = [array(membership[r], 'r') for r in (qrole, rrole)]
                        qc, rc = [np.asarray(v[:, definition['depth'] - 1]) for v in paths]
                    if definition['coordinates'] == 'inherited3Droot':
                        map_bindings = [r['root'] for r in (qr, rr)]
                        maps = [array(b, 'r') for b in map_bindings]
                        qm, rm = maps
                    else:
                        coord = definition['coordinates']
                        endpoint = head['endpoints'][str(coord['updates'])]
                        key = 'raw' if coord['graph'] == 'original' else 'compiled'
                        qualified = bool(endpoint['compiled_qualified']) and key == 'compiled'
                        map_bindings = [endpoint['roles'][r][key] for r in (qrole, rrole)]
                        maps = [array(b, 'r') for b in map_bindings]
                        qm, rm = [v[:, definition['depth'] - 1] for v in maps]
                    rank = point_window_rank(qm, rm, qi, ri, truth, query_families=qf,
                        reference_families=rf, query_charts=qc, reference_charts=rc)
                    rank_seconds = time.monotonic() - start
                    tail_start = time.monotonic()
                    profile = score_from_rank(qi, ri, truth, rank, query_families=qf,
                        reference_families=rf, query_charts=qc, reference_charts=rc,
                        truth_scope='current_reference', budget_rounding_rule='ceil')
                    if profile['budgets'].tolist() != definition['budgets']:
                        raise ValueError('Original full-reference budgets differ')
                    profile.update(inverse_budget_10_25_50_75_90=inverse_budgets(profile),
                        zero_recovery=profile['recall'] == 0, coverage_below_half=profile['coverage'] < .5,
                        query_ids=qi, query_families=qf, **source_excess(qsource, rsource, profile, truth))
                    for key in ('source_radius_quartile', 'support_distance_quartile', 'full_family_size',
                                'family_size_bin', 'nearest_legal_training_distance_squared'):
                        if key in ca:
                            profile[key] = ca[key]
                    if paths:
                        profile['own_leaf'] = np.array(paths[0][:, 3], copy=True)
                    summary = dict(profile_id=name, definition=definition, populations=summarize(profile, qf),
                        complete_source_truth_identity=truth['complete_truth_identity'],
                        units='Squared canonical768 source L2; ordered FP64 distances; no cosine or square-root substitution.',
                        inverse_policy='Minimum integer budget at source-mass fractions10/25/50/75/90%; unreachable is+inf.',
                        means='Natural query means use math.fsum/n. Undefined and infinite counts retained; conditional means labelled.',
                        uncertainty='Descriptive only; the original32768 shared family bootstrap and18decision multiplicity remain separate.',
                        common_boundary_cohort='Original final-control common mask is attached by the later routing-mechanism/cohort consumer.',
                        decision_eligible=qualified and panel == 'clean')
                    folder = out / 'retained' / name
                    folder.mkdir()
                    write(folder / 'profile.json', bundle(folder / 'profile.npz', profile))
                    write(folder / 'summary.json', summary)
                    records[name] = dict(profile=bind(folder / 'profile.json'), summary=bind(folder / 'summary.json'),
                        definition=definition, source_truth=truth_binding, query_map=map_bindings[0],
                        reference_map=map_bindings[1], membership=membership,
                        decision_eligible=qualified and panel == 'clean')
                    costs[name] = dict(rank_seconds=rank_seconds, tails_and_publication_seconds=time.monotonic() - tail_start)
                    write(out / 'progress.json', dict(completed_profiles=list(records), required_profiles=len(definitions),
                        elapsed_seconds=time.monotonic() - started))
                    del profile, summary, rank, qm, rm, qc, rc
                finally:
                    for value in maps + paths:
                        value._mmap.close()
                    gc.collect()
        finally:
            qsource.close()
            rsource.close()
    return dict(profiles=records, unresolved={}, costs=costs, original_roster=spec['consumer_roster'],
        scientific=spec['scientific'], cohort_source=spec['cohorts_result'], group=spec['group'],
        scientific_comparison_complete=False, scope='Original full populations, original source truth, actual saved point maps and exact ties. Mechanism, common-boundary cohorts, uncertainty, collision/navigation and application consumers remain independent required work.')


def main(path):
    spec = read(path)
    out = Path(spec['output'])
    (out / 'retained').mkdir(parents=True, exist_ok=True)
    (out / 'scratch').mkdir(exist_ok=True)
    started = time.monotonic()
    guard = threadpool_limits(1)
    try:
        if any(v['num_threads'] != 1 for v in threadpool_info()):
            raise RuntimeError('Single-thread BLAS is required')
        resolve_producers(spec)
        result = run(spec, out)
        write(out / 'result.json', dict(status='complete', result=result, elapsed_seconds=time.monotonic() - started))
    except BaseException as exc:
        write(out / 'result.json', dict(status='failed', error=str(exc), traceback=traceback.format_exc(),
            scientific_rejection=False, elapsed_seconds=time.monotonic() - started))
        raise


if __name__ == '__main__':
    main(sys.argv[1])
