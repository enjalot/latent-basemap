"""All original M3 full-reference panels and descriptive cohort/tail profiles."""
from pathlib import Path
import gc
import math
import sys
import time
import traceback
from .durable_common import bind, checked, read, write
from .owner_m3_final_projection_v1 import completed

BUDGETS = (15, 250, 2000, 100, 1000, 10000)
QUANTILES = (0., .01, .05, .1, .5, .9, .95, .99, 1.)


def serial(value):
    if math.isnan(float(value)):
        return 'undefined'
    if math.isinf(float(value)):
        return '+infinity' if value > 0 else '-infinity'
    return float(value)


def description(values, np):
    values = np.asarray(values, np.float64)
    finite = np.isfinite(values)
    result = dict(N=len(values), finite=int(finite.sum()), undefined=int(np.isnan(values).sum()),
                  positive_infinity=int(np.isposinf(values).sum()), negative_infinity=int(np.isneginf(values).sum()))
    if not len(values):
        return dict(result, status='unmeasured', mean=None, quantiles=None)
    invalid = np.isnan(values).any() or (np.isposinf(values).any() and np.isneginf(values).any())
    mean = float('nan') if invalid else math.fsum(float(v) for v in values)/len(values)
    indices = np.maximum(0, np.ceil(len(values)*np.asarray(QUANTILES)).astype(np.int64)-1)
    qs = np.full(len(QUANTILES), np.nan) if np.isnan(values).any() else np.sort(values)[indices]
    result.update(status='defined' if not invalid else 'undefined', mean=serial(mean),
                  quantile_probabilities=list(QUANTILES), quantiles=[serial(v) for v in qs])
    if not finite.all():
        result['finite_conditional'] = description(values[finite], np) if finite.any() else dict(N=0, status='unmeasured')
    return result


def columns(profile, inverse, excess, np):
    arrays = [profile['recall'], (profile['recall'] == 0).astype(np.float64),
        profile['coverage'][:, None], profile['excluded_mass'][:, None],
        profile['conditional_recall'], profile['eligible_but_missed'],
        excess['source_excess'], excess['source_excess_normalized'], inverse['inverse_budgets'],
        profile['eligible_reference_count'][:, None], (profile['coverage'] == 0).astype(np.float64)[:, None]]
    names = []
    for field, width in [('recall',6), ('zero_recall',6), ('coverage',1), ('excluded',1),
                         ('conditional_recall',6), ('within_view_loss',6), ('source_excess',6),
                         ('normalized_source_excess',6), ('inverse_budget',5), ('payload',1), ('zero_coverage',1)]:
        names.extend(field+':'+str(i) for i in range(width))
    result = np.concatenate(arrays, axis=1).astype(np.float64)
    if result.shape != (len(profile['coverage']), 45) or len(names) != 45:
        raise AssertionError('Original mean/tail column roster differs')
    return result, names


def masks(cohorts, role, count, np):
    arrays = {k:np.load(checked(v), allow_pickle=False)[:count]
              for k,v in cohorts['roles'][role]['arrays'].items()}
    result = {'all':np.ones(count, bool)}
    for label in ('density', 'support'):
        result.update({label+'-'+str(i):arrays[label+'_bin'] == i for i in range(5)})
    result.update({'F0-region-'+str(i):arrays['region'] == i for i in range(15, 31)})
    if len(result) != 27:
        raise AssertionError('Original27cohort roster differs')
    return result


def full_subset(truth, positions, qi, qf, np):
    from .architecture_profiles_v1 import subset_truth
    from .architecture_truth_v1 import complete_truth_identity
    from .architecture_rank_v1 import truth_identity
    from experiments.benchmark_20261019.truth import array_sha256
    value, selected = subset_truth(truth, positions, qi)
    value['source_distances_squared'] = truth['source_distances_squared'][selected]
    for key in ('strict_source_count', 'boundary_source_count', 'source_top15_mean_squared_distance'):
        value[key] = truth[key][positions]
    value['query_families_sha256'] = array_sha256(qf)
    value['rank_truth_identity'] = truth_identity(value)
    value['complete_truth_identity'] = complete_truth_identity(value)
    return value


def run(spec, out, np):
    from .owner_r4_profiles_v1 import unbundle
    from .owner_r4_truth_v1 import CanonicalRows, bundle
    from .owner_r4_assets_v1 import save_array
    from .architecture_profiles_v1 import point_window_rank, score_from_rank
    from .architecture_inverse_v1 import inverse_mass_thresholds
    from .architecture_truth_v1 import complete_truth_identity
    from .m3_profiles_v1 import six_budget_excess
    from experiments.benchmark_20261019.truth import array_sha256
    science = read(checked(spec['scientific']))
    data, data_binding = completed(**spec['evaluation_source'])
    cohorts, cohort_binding = completed(**spec['cohorts'])
    if cohorts['evaluation_source'] != data_binding:
        raise ValueError('Frozen cohort/source identity differs')
    maps = {}
    for producer in spec['projections']:
        result, result_binding = completed(**producer)
        for key, record in result['records'].items():
            if record['dataset'] == spec['dataset']:
                maps[record['arm']] = dict(record, projection_result=result_binding)
    if set(maps) != {'O6', 'A2', 'M256', 'F0'}:
        raise ValueError('Original four final maps required')
    results = {}
    roster = [p for p in science['profiles'] if p['dataset'] == spec['dataset']]
    if len(roster) != 12:
        raise ValueError('Original three-panel/four-map roster required')
    for definition in roster:
        key, arm, panel = definition['profile_id'], definition['map'], definition['query_panel']
        role, reference, count = {'primary':('dev','reference_clean',4096),
            'fitted':('fitted_A','train_A_1000000',512), 'unseen':('dev','train_A_1000000',512)}[panel]
        if maps[arm]['evaluation_source'] != data_binding:
            raise ValueError('Projection/source population differs')
        folder = out/'retained'/key
        folder.mkdir()
        def array(binding):
            return np.load(checked(binding), allow_pickle=False)
        qi = array(data['roles'][role]['ids'])[:count]
        qf = array(data['roles'][role]['families'])[:count]
        ri = array(data['roles'][reference]['ids'])
        rf = array(data['roles'][reference]['families'])
        qm = array(maps[arm]['coordinates'][role])[:count]
        rm = array(maps[arm]['coordinates'][reference])
        original, truth_binding = completed(**spec['truth'][role][reference])
        truth = unbundle(original['truth'])
        if (original['dataset'] != spec['dataset'] or original['query_role'] != role
                or original['reference_role'] != reference
                or original['queries'] != data['roles'][role]['rows']
                or truth['query_ids_sha256'] != array_sha256(array(data['roles'][role]['ids']))
                or truth['query_families_sha256'] != array_sha256(array(data['roles'][role]['families']))
                or truth['complete_truth_identity'] != complete_truth_identity(truth)):
            raise ValueError('Complete original truth identity differs')
        truth = full_subset(truth, np.arange(count), qi, qf, np)
        write(out/'progress.json', dict(profile=key, stage='rank', completed=list(results)))
        start = time.monotonic()
        rank = point_window_rank(qm, rm, qi, ri, truth, query_families=qf, reference_families=rf)
        profile = score_from_rank(qi, ri, truth, rank, query_families=qf,
                                  reference_families=rf, budget_rounding_rule='half_up')
        rank_seconds = time.monotonic()-start
        if not np.array_equal(profile['budgets'], np.asarray(BUDGETS)):
            raise ValueError('Original six full1M budgets differ')
        inverse = inverse_mass_thresholds(profile, (1.5, 3.75, 7.5, 11.25, 13.5))
        qs = CanonicalRows(data['roles'][role]['canonical'], count)
        rs = CanonicalRows(data['roles'][reference]['canonical'])
        try:
            write(out/'progress.json', dict(profile=key, stage='all-six-source-excess', completed=list(results)))
            t = time.monotonic()
            excess = six_budget_excess(qs, rs, qm, rm, qi, ri, qf, rf,
                                       truth['source_top15_mean_squared_distance'])
            excess_seconds = time.monotonic()-t
        finally:
            qs.close()
            rs.close()
        values, names = columns(profile, inverse, excess, np)
        for label, value in [('profile',profile), ('inverse',inverse), ('excess',excess)]:
            write(folder/(label+'.json'), bundle(folder/(label+'.npz'), value))
        value_binding = save_array(folder/'values.npy', values)
        summary = {label:dict(N=int(mask.sum()), metrics={name:description(values[mask,j], np)
                   for j,name in enumerate(names)}) for label,mask in masks(cohorts,role,count,np).items()}
        write(folder/'summary.json', dict(columns=names, cohorts=summary,
            scope='Original descriptive cohort N and complete distributions. Empty cohorts unmeasured; infinities and undefined values retained. No per-cohort intervals or win selection.'))
        results[key] = dict(definition=definition, projection_result=maps[arm]['projection_result'],
            model=maps[arm]['model'], query_coordinates=maps[arm]['coordinates'][role],
            reference_coordinates=maps[arm]['coordinates'][reference], source=data_binding,
            cohorts=cohort_binding, truth=truth_binding, queries=count, references=len(ri),
            query_ids=save_array(folder/'query-ids.npy', qi),
            query_families=save_array(folder/'query-families.npy', qf),
            profile=bind(folder/'profile.json'), inverse=bind(folder/'inverse.json'),
            excess=bind(folder/'excess.json'), values=value_binding, columns=names,
            summary=bind(folder/'summary.json'), rank_seconds=rank_seconds,
            source_excess_seconds=excess_seconds)
        write(out/'progress.json', dict(completed=list(results), records=results))
        del profile, inverse, excess, rank, truth, values, summary, qi, qf, ri, rf, qm, rm
        gc.collect()
    return dict(dataset=spec['dataset'], scientific=spec['scientific'], records=results,
        scope='All12 original full-reference profiles for this source: four final3D maps x primary4096/fitted512/unseen512. Complete fractional ties, five inverse targets, six-budget source excess, all45distribution columns and27frozen cohorts. Primary paired uncertainty and application products remain separate.')


def main(path):
    spec = read(path)
    out = Path(spec['output'])
    (out/'retained').mkdir(parents=True, exist_ok=True)
    (out/'scratch').mkdir(exist_ok=True)
    start = time.monotonic()
    try:
        from .owner_p4_worker_v1 import environment
        np, torch, guard = environment(spec)
        result = run(spec, out, np)
        write(out/'result.json', dict(status='complete', result=result,
                                      elapsed_seconds=time.monotonic()-start))
    except BaseException as exc:
        write(out/'result.json', dict(status='failed', error=str(exc), traceback=traceback.format_exc(),
                                      scientific_rejection=False, elapsed_seconds=time.monotonic()-start))
        raise


if __name__ == '__main__':
    main(sys.argv[1])
