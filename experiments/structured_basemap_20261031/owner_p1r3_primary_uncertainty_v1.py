"""Original18 clean-panel decisions with exact natural means and shared draws.

All original descriptive profile/cohort intervals remain a separate consumer.
This worker retains the common draws for both panels, including fitted512.
"""
from pathlib import Path
import hashlib
import math
import sys
import time
import traceback
import numpy as np
from threadpoolctl import threadpool_limits
from .durable_common import bind, checked, read, write
from .owner_p1r3_fit_v1 import resolve_producers
from .owner_p1r3_profiles_v1 import distribution, number
from .owner_r4_assets_v1 import save_array
from .owner_r4_profiles_v1 import unbundle


def array(binding):
    return np.load(checked(binding), allow_pickle=False)


def exact_mean(values):
    values = np.asarray(values, np.float64)
    return math.fsum(values.tolist()) / len(values) if len(values) else np.nan


def percentile(values, probability):
    ordered = np.sort(np.asarray(values, np.float64))
    return float(ordered[math.ceil(probability * len(ordered)) - 1]) if len(ordered) else np.nan


def intervals(point, samples, missing=None):
    finite = np.isfinite(samples)
    valid = samples[finite]
    alpha = .05 / (2 * 18)
    status = 'defined' if missing is None and np.isfinite(point) and finite.all() else 'unresolved'
    result = dict(status=status, point=number(point), replicates=len(samples),
        invalid_resamples=int((~finite).sum()) if missing is None else None,
        computation_missing_reason=missing, multiplicity=18, adjusted_confidence=1 - .05 / 18,
        adjusted_interval=None, descriptive95=None, conditional_valid_only95=None)
    if status == 'defined':
        result['adjusted_interval'] = [percentile(samples, alpha), percentile(samples, 1 - alpha)]
        result['descriptive95'] = [percentile(samples, .025), percentile(samples, .975)]
    elif len(valid):
        result['conditional_valid_only95'] = [percentile(valid, .025), percentile(valid, .975)]
    return result


def load_profiles(spec):
    records, undefined = {}, {}
    for field in spec['profile_fields']:
        result = read(checked(spec[field]))['result']
        if set(records).intersection(result['profiles']):
            raise ValueError('A registered profile appears twice')
        records.update(result['profiles'])
        undefined.update(result['unresolved'])
    if len(records) + len(undefined) != 98:
        raise ValueError('All original98 profile dispositions required')
    return records, undefined


def run(spec, out):
    science = read(checked(spec['scientific']))
    if science['uncertainty']['replicates'] != 32768 or science['uncertainty']['seed'] != 271028:
        raise ValueError('Original bootstrap identity required')
    endpoints = science['uncertainty']['decision_family']
    if len(endpoints) != 18:
        raise ValueError('Original18 decision allocation required')
    base = read(checked(spec['base_result']))['result']
    mechanisms = {label: read(checked(spec[label + '_mechanism_result']))['result'] for label in ('half', 'final')}
    records, undefined = load_profiles(spec)
    qi, qf = [array(base['roles']['dev'][k]) for k in ('ids', 'families')]
    n = len(qi)
    if n != 2048:
        raise ValueError('Original clean2048 required')
    vectors, missing, sources = {}, {}, {}
    profile_cache = {}

    def profile(ident):
        if ident not in records:
            return None
        if ident not in profile_cache:
            value = unbundle(records[ident]['profile'])
            if not np.array_equal(value['query_ids'], qi) or not np.array_equal(value['query_families'], qf):
                raise ValueError('Paired original query/family order differs')
            profile_cache[ident] = value
        return profile_cache[ident]

    def from_profile(key, ident, field, column=None):
        value = profile(ident)
        if value is None or not records[ident]['decision_eligible']:
            missing[key] = dict(profile=ident, reason=undefined.get(ident, 'Original compiled qualification is unresolved'))
            return
        values = value[field] if column is None else value[field][:, column]
        if values.shape != (n,) or not np.isfinite(values).all():
            missing[key] = dict(profile=ident, reason='Nonfinite primary input', nonfinite=int((~np.isfinite(values)).sum()))
            return
        vectors[key] = values.astype(np.float64)
        sources[key] = dict(profile=records[ident]['profile'], field=field, column=column)

    for arm in ('beta0', 'beta025'):
        for label in ('half', 'final'):
            key = arm + '-E-' + label
            entry = mechanisms[label]['arms'][arm]['panels']['clean']
            if entry['status'] != 'complete' or not entry.get('decision_qualified'):
                missing[key] = dict(reason='Original hard-tree/probe qualification unresolved', record=entry)
                continue
            if not np.array_equal(array(entry['query_ids']), qi) or not np.array_equal(array(entry['query_families']), qf):
                raise ValueError('Hard E query/family identity differs')
            values = array(entry['E'])
            if values.shape != (n,) or not np.isfinite(values).all():
                missing[key] = dict(reason='Nonfinite original hard-selected E input')
                continue
            vectors[key] = values
            sources[key] = entry['E']
        for depth in range(1, 5):
            ident = f'clean-{arm}-route40960-root-depth{depth}'
            from_profile(f'{arm}-C-depth{depth}', ident, 'coverage')
            for budget, column in ((250, 1), (2000, 2)):
                ident = f'clean-{arm}-head81920-compiled-depth{depth}'
                from_profile(f'{arm}-head-final-R{budget}-depth{depth}', ident, 'recall', column)
        for label, update in (('half', 40960), ('final', 81920)):
            from_profile(arm + '-head-' + label + '-R15', f'clean-{arm}-head{update}-compiled-depth4', 'recall', 0)

    names = list(vectors)
    points = {key: exact_mean(v) for key, v in vectors.items()}
    means = np.lib.format.open_memmap(out / 'retained/clean-primary-means.npy', mode='w+',
                                     dtype=np.float64, shape=(32768, len(names)))
    draw_records = {}
    started = time.monotonic()
    for panel, role in (('clean', 'dev'), ('fitted', 'fitted_A')):
        ids, families = [array(base['roles'][role][k]) for k in ('ids', 'families')]
        labels = list(dict.fromkeys(int(x) for x in families))
        lookup = {v: i for i, v in enumerate(labels)}
        group = np.array([lookup[int(v)] for v in families], np.int64)
        members = [np.flatnonzero(group == i) for i in range(len(labels))]
        counts = np.lib.format.open_memmap(out / 'retained' / (panel + '-family-counts.npy'),
                    mode='w+', dtype=np.uint16, shape=(32768, len(labels)))
        denominator = np.empty(32768, np.int64)
        rng = np.random.Generator(np.random.PCG64(271028))
        digest = hashlib.sha256()
        singleton = all(len(v) == 1 for v in members)
        singleton_order = np.array([v[0] for v in members], np.int64) if singleton else None
        for rep in range(32768):
            draws = rng.integers(0, len(labels), size=len(labels), dtype=np.int64)
            digest.update(draws.astype('<i8', copy=False).tobytes())
            counts[rep] = np.bincount(draws, minlength=len(labels)).astype(np.uint16)
            rows = singleton_order[draws] if singleton else np.concatenate([members[i] for i in draws])
            denominator[rep] = len(rows)
            if panel == 'clean':
                for col, key in enumerate(names):
                    means[rep, col] = exact_mean(vectors[key][rows])
            if (rep + 1) % 2048 == 0:
                counts.flush()
                if panel == 'clean':
                    means.flush()
                write(out / 'progress.json', dict(panel=panel, completed_resamples=rep + 1,
                    required_resamples=32768, primary_input_vectors=len(names),
                    elapsed_seconds=time.monotonic() - started))
        counts.flush()
        count_shape = list(counts.shape)
        counts._mmap.close()
        draw_records[panel] = dict(counts=bind(out / 'retained' / (panel + '-family-counts.npy')),
            shape=count_shape, families_in_first_occurrence_order=labels,
            query_ids=base['roles'][role]['ids'], query_families=base['roles'][role]['families'],
            query_records_per_draw=save_array(out / 'retained' / (panel + '-draw-query-counts.npy'), denominator),
            ordered_draw_SHA256=digest.hexdigest(), seed=271028, generator='NumPyPCG64',
            stream='One fixed independent stream per original panel; same panel counts reused for every contrast/cohort.',
            singleton_families=singleton)
    means.flush()
    columns = {key: col for col, key in enumerate(names)}
    definitions = {}
    definitions['E-final-ratio'] = ('ratio', 'beta025-E-final', 'beta0-E-final')
    for depth in range(1, 5):
        definitions[f'C-final-delta-depth{depth}'] = ('delta', f'beta025-C-depth{depth}', f'beta0-C-depth{depth}')
    definitions['head-final-leaf-R15-delta'] = ('delta', 'beta025-head-final-R15', 'beta0-head-final-R15')
    for depth in range(1, 5):
        for budget in (250, 2000):
            definitions[f'head-final-R{budget}-delta-depth{depth}'] = ('delta', f'beta025-head-final-R{budget}-depth{depth}', f'beta0-head-final-R{budget}-depth{depth}')
    for arm in ('beta0', 'beta025'):
        definitions[arm + '-E-final-half-ratio'] = ('ratio', arm + '-E-final', arm + '-E-half')
        definitions[arm + '-head-final-half-leaf-R15-delta'] = ('delta', arm + '-head-final-R15', arm + '-head-half-R15')
    if set(definitions) != {v['id'] for v in endpoints}:
        raise ValueError('Original18 endpoint names differ')
    decisions = {}
    for definition in endpoints:
        key = definition['id']
        kind, candidate, control = definitions[key]
        unavailable = {v: missing[v] for v in (candidate, control) if v in missing}
        samples = np.full(32768, np.nan, np.float64)
        point = np.nan
        denominator_bad = None
        if not unavailable:
            a, b = means[:, columns[candidate]], means[:, columns[control]]
            if kind == 'delta':
                samples[:] = a - b
                point = points[candidate] - points[control]
            else:
                valid = np.isfinite(a) & np.isfinite(b) & (b >= 1e-8)
                samples[valid] = a[valid] / b[valid]
                denominator_bad = int((b < 1e-8).sum())
                if points[control] >= 1e-8:
                    point = points[candidate] / points[control]
        record = intervals(point, samples, unavailable or None)
        record.update(definition=definition, candidate=candidate, control=control,
            control_below_1e_minus8_resamples=denominator_bad,
            replicate_values=save_array(out / 'retained' / (key + '-bootstrap.npy'), samples))
        decisions[key] = record
    means_binding = bind(out / 'retained/clean-primary-means.npy')
    means._mmap.close()

    payload = {}
    for depth in range(1, 5):
        values = [profile(f'clean-{arm}-route40960-root-depth{depth}')['eligible_reference_count']
                  for arm in ('beta0', 'beta025')]
        summaries = [distribution(v) for v in values]
        ratios = {}
        for label, statistic in [('mean', exact_mean), ('p95', lambda v: percentile(v, .95)),
                                  ('p99', lambda v: percentile(v, .99)), ('maximum', lambda v: float(np.max(v)))]:
            denominator, numerator = [statistic(v) for v in values]
            ratios[label] = numerator / denominator if denominator > 0 else None
        passes = ratios['mean'] is not None and .95 <= ratios['mean'] <= 1.05 and all(
            ratios[k] is not None and ratios[k] <= 1.10 for k in ('p95', 'p99'))
        payload[str(depth)] = dict(control=summaries[0], feedback=summaries[1], ratios=ratios, original_guards_pass=bool(passes))
    payload_pass = all(v['original_guards_pass'] for v in payload.values())
    def defined(key):
        return decisions[key]['status'] == 'defined'
    e = decisions['E-final-ratio']
    ckeys = [f'C-final-delta-depth{d}' for d in range(1, 5)]
    mechanism_defined = defined('E-final-ratio') and all(defined(k) for k in ckeys)
    mechanism_pass = mechanism_defined and e['point'] <= .90 and e['adjusted_interval'][1] <= .90 and all(
        decisions[k]['adjusted_interval'][0] > -.005 for k in ckeys) and payload_pass
    utility_keys = ['head-final-leaf-R15-delta'] + [f'head-final-R{b}-delta-depth{d}' for d in range(1, 5) for b in (250, 2000)]
    utility_defined = all(defined(k) for k in utility_keys)
    leaf = decisions[utility_keys[0]]
    utility_pass = utility_defined and leaf['point'] >= .005 and leaf['adjusted_interval'][0] > 0 and all(
        decisions[k]['adjusted_interval'][0] > -.005 for k in utility_keys[1:])
    coverage = {str(d): dict(status=decisions[f'C-final-delta-depth{d}']['status'],
        original_coverage_gate_pass=bool(defined(f'C-final-delta-depth{d}') and payload_pass and
        decisions[f'C-final-delta-depth{d}']['point'] >= .005 and decisions[f'C-final-delta-depth{d}']['adjusted_interval'][0] > 0))
        for d in range(1, 5)}
    optimization = {}
    for arm in ('beta0', 'beta025'):
        ek, hk = arm + '-E-final-half-ratio', arm + '-head-final-half-leaf-R15-delta'
        er, hr = decisions[ek], decisions[hk]
        optimization[arm] = dict(E_continues_improving=bool(defined(ek) and er['point'] <= .90 and er['adjusted_interval'][1] <= .90),
            head_continues_improving=bool(defined(hk) and hr['point'] >= .005 and hr['adjusted_interval'][0] > 0),
            E_status=er['status'], head_status=hr['status'], absence_is_not_convergence=True)
    return dict(scientific=spec['scientific'], decision_population='Original exposed clean2048 versus clean1M only',
        adjusted_endpoints=decisions, primary_input_points=points, primary_input_sources=sources,
        missing_primary_inputs=missing, original_undefined_profiles=undefined,
        bootstrap_input_means=dict(array=means_binding, column_names=names, arithmetic='math.fsum/n on every full-family resampled query vector'),
        shared_family_draws=draw_records, payload=payload,
        gates=dict(mechanism_defined=mechanism_defined, mechanism_original_gate_pass=bool(mechanism_pass),
            coverage_by_depth=coverage, utility_defined=utility_defined, utility_original_gate_pass=bool(utility_pass),
            excludes_registered10percent_E_effect=bool(defined('E-final-ratio') and e['adjusted_interval'][0] > .90),
            optimization_limited_flags=optimization),
        complete_comparison=False,
        limitation='Conditional on these fixed fits, support, seed and exposed query families. Original18 endpoints and all invalid/undefined cases retained. Failed promotion is not family rejection. Descriptive95 intervals for the full98 profiles/cohorts/own-window contrasts/tails remain a separate required consumer using these exact shared panel draws.')


def fixture():
    assert exact_mean(np.array([1e16, 1., -1e16])) == 1. / 3.
    constant = intervals(.02, np.full(32768, .02))
    assert constant['adjusted_interval'] == [.02, .02]
    invalid = np.full(32768, .5)
    invalid[13] = np.nan
    incomplete = intervals(.5, invalid)
    assert incomplete['status'] == 'unresolved' and incomplete['invalid_resamples'] == 1
    assert incomplete['adjusted_interval'] is None and incomplete['conditional_valid_only95'] == [.5, .5]
    samples = np.arange(32768, dtype=np.float64)
    assert percentile(samples, .05 / 36) == 45.
    families = np.array([7, 7, 2])
    first_order = list(dict.fromkeys(families.tolist()))
    members = [np.flatnonzero(families == label) for label in first_order]
    draws = np.array([0, 0])
    rows = np.concatenate([members[i] for i in draws])
    assert rows.tolist() == [0, 1, 0, 1]
    assert exact_mean(np.array([3., 8., 100.])[rows]) == 5.5
    rng = np.random.Generator(np.random.PCG64(271028))
    values = rng.uniform(size=(32, 2048))
    started = time.perf_counter()
    checksum = 0.
    for repeat in range(128):
        rows = rng.integers(0, 2048, size=2048, dtype=np.int64)
        for vector in values:
            checksum += exact_mean(vector[rows])
    seconds = time.perf_counter() - started
    forecast = seconds * (32768 / 128) * 1.25
    return dict(constant_zero_width_interval=True, invalid_draw_keeps_adjusted_decision_unresolved=True,
        inverse_CDF_endpoint_pass=True, whole_family_records_preserved=True, natural_fsum_pass=True,
        exact32vectors_128draws_seconds=seconds, full32768_mean_loop_with1p25_headroom_seconds=forecast,
        synthetic_checksum=checksum,
        scope='Synthetic arithmetic and complete-sized exact-mean loop cost only; no model, source outcomes or protected data.')


def main(path):
    spec = read(path)
    out = Path(spec['output'])
    (out / 'retained').mkdir(parents=True, exist_ok=True)
    (out / 'scratch').mkdir(exist_ok=True)
    started = time.monotonic()
    guard = threadpool_limits(1)
    try:
        resolve_producers(spec)
        result = fixture() if spec.get('mode') == 'fixture' else run(spec, out)
        write(out / 'result.json', dict(status='complete', result=result, elapsed_seconds=time.monotonic() - started))
    except BaseException as exc:
        write(out / 'result.json', dict(status='failed', error=str(exc), traceback=traceback.format_exc(),
              scientific_rejection=False, elapsed_seconds=time.monotonic() - started))
        raise


if __name__ == '__main__':
    main(sys.argv[1])
