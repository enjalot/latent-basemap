"""Complete original R3 descriptive profiles, cohorts and paired contrasts.

Only saved profiles and the primary worker's exact shared family counts enter.
No model is fitted, no family draw is replaced, and no promotion gate is added.
"""
from pathlib import Path
from collections import OrderedDict
import gc
import gzip
import hashlib
import json
import math
import os
import signal
import sys
import time
import traceback
import numpy as np
from threadpoolctl import threadpool_limits
from .durable_common import bind, checked, read, write, sync_directory
from .owner_p1r3_fit_v1 import resolve_producers
from .owner_p1r3_primary_uncertainty_v1 import load_profiles
from .owner_r4_profiles_v1 import unbundle
from .p1r3_descriptive_statistics_v2 import statistic_samples, interval, STATISTICS


def array(binding, mmap=None):
    return np.load(checked(binding), mmap_mode=mmap, allow_pickle=False)


def metrics(profile):
    result = {key: np.asarray(profile[key], np.float64) for key in
              ('coverage', 'excluded_mass', 'eligible_reference_count', 'map_top15_source_excess',
               'map_top15_source_mean_ratio', 'map_top15_returned_count', 'coverage_below_half')}
    for field in ('recall', 'conditional_recall', 'eligible_but_missed', 'zero_recovery'):
        for col, budget in enumerate((15, 250, 2000, 100, 1000, 10000)):
            result[field + '-B' + str(budget)] = np.asarray(profile[field][:, col], np.float64)
    for col, target in enumerate((10, 25, 50, 75, 90)):
        result['inverse' + str(target)] = np.asarray(profile['inverse_budget_10_25_50_75_90'][:, col], np.float64)
    if len(result) != 36:
        raise AssertionError('Original quality/tail metric roster is incomplete')
    return result


def cohort_masks(profile, boundary):
    n = len(profile['query_ids'])
    result = {'all': np.ones(n, bool), 'common_boundary': boundary,
              'common_interior': ~boundary}
    for field, prefix in [('source_radius_quartile', 'source_radius_q'),
                          ('support_distance_quartile', 'support_distance_q')]:
        if field in profile:
            result.update({prefix + str(i + 1): profile[field] == i for i in range(4)})
    result.update({'family_size_' + name: profile['family_size_bin'] == i for i, name in
                   enumerate(('singleton1', 'small2to4', 'medium5to16', 'large17plus'))})
    if 'own_leaf' in profile:
        result.update({'own_leaf_' + str(i): profile['own_leaf'] == i for i in range(15, 31)})
    return result


def comparison_roster(definitions, panel):
    """Outcome-independent names; every comparison is descriptive and paired."""
    ids = {d['profile_id'] for d in definitions if d['panel'] == panel}
    result = []

    def add(kind, left, right, ratio=False):
        if left not in ids or right not in ids:
            raise ValueError('Comparison references a profile outside the original98 roster')
        result.append(dict(id=kind + ':' + left + ':' + right, kind=kind, left=left, right=right,
                           effect='left statistic minus right statistic', payload_ratio=ratio,
                           cohort_scope='Same left-profile mask applied to both sets of paired query records; own-leaf contrasts are conditional on the left named window. Source/family/common-boundary masks are shared.'))

    for arm in ('beta0', 'beta025'):
        for depth in range(1, 5):
            root = f'{panel}-{arm}-route40960-root-depth{depth}'
            half_root = f'{panel}-{arm}-route20480-root-depth{depth}'
            add('routing-final-minus-half', root, half_root)
            for route in (20480, 40960):
                add('restricted-root-minus-global', f'{panel}-{arm}-route{route}-root-depth{depth}', f'{panel}-root-global')
            for graph in ('compiled', 'original'):
                final = f'{panel}-{arm}-head81920-{graph}-depth{depth}'
                half = f'{panel}-{arm}-head40960-{graph}-depth{depth}'
                add('head-final-minus-half', final, half)
                for endpoint in (40960, 81920):
                    add('own-window-head-minus-root', f'{panel}-{arm}-head{endpoint}-{graph}-depth{depth}', root)
            for endpoint in (40960, 81920):
                add('compiled-minus-original', f'{panel}-{arm}-head{endpoint}-compiled-depth{depth}',
                    f'{panel}-{arm}-head{endpoint}-original-depth{depth}')
    for depth in range(1, 5):
        for route in (20480, 40960):
            add('feedback-minus-control-route', f'{panel}-beta025-route{route}-root-depth{depth}',
                f'{panel}-beta0-route{route}-root-depth{depth}', ratio=True)
        for endpoint in (40960, 81920):
            for graph in ('compiled', 'original'):
                add('feedback-minus-control-head', f'{panel}-beta025-head{endpoint}-{graph}-depth{depth}',
                    f'{panel}-beta0-head{endpoint}-{graph}-depth{depth}')
    if len(result) != 112 or len({r['id'] for r in result}) != 112:
        raise AssertionError('Fixed descriptive contrast roster changed')
    return result


def gzip_write(path, value):
    path = Path(path)
    raw = json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode('utf8')
    temporary = path.with_name(path.name + '.' + str(os.getpid()) + '.tmp')
    with temporary.open('wb') as output:
        with gzip.GzipFile(fileobj=output, mode='wb', mtime=0, compresslevel=3) as compressed:
            compressed.write(raw)
        output.flush()
        os.fsync(output.fileno())
    os.replace(temporary, path)
    sync_directory(path.parent)


def guarded_statistics(vector, groups, counts, original_counts, mask):
    samples = statistic_samples(vector, groups, counts, mask)
    points = {k: v[0] for k, v in statistic_samples(vector, groups, original_counts, mask).items()}
    invalid_rows = np.isneginf(vector) & mask
    if invalid_rows.any():
        bad = np.asarray(counts[:, groups[invalid_rows]], np.int64).sum(axis=1) > 0
        for key in STATISTICS:
            samples[key][bad] = np.nan
            points[key] = np.nan
    return points, samples


def process_chunk(values, masks, contrasts, families, groups, counts, original_counts, metric, cohort, missing):
    new_computations = 0
    cache = OrderedDict()

    def statistics(vector, mask):
        nonlocal new_computations
        raw = np.asarray(vector, np.float64).tobytes() + np.packbits(mask).tobytes()
        key = hashlib.sha256(raw).hexdigest()
        if key not in cache:
            points, samples = guarded_statistics(vector, groups, counts, original_counts, mask)
            cache[key] = (points, samples)
            new_computations += 1
            if len(cache) > 96:
                cache.popitem(last=False)
        else:
            cache.move_to_end(key)
        return cache[key]

    absolute, paired = {}, {}
    allow_infinity = metric.startswith('inverse')
    for ident in sorted(values):
        if metric not in values[ident] or cohort not in masks[ident]:
            continue
        mask = masks[ident][cohort]
        distinct = len(np.unique(families[mask]))
        metadata = dict(queries=int(mask.sum()), distinct_query_families=distinct,
                        original_cohort_supported=distinct >= 30,
                        invalid_input_counts=dict(nan=int(np.isnan(values[ident][metric][mask]).sum()), negative_infinity=int(np.isneginf(values[ident][metric][mask]).sum()), positive_infinity=int(np.isposinf(values[ident][metric][mask]).sum())),
                                conditional_statistics='q/min/max and conditional_defined_mean use the defined subset including+inf; conditional_finite_mean/median use only finite values. Natural mean never drops invalid inputs. Negative-inf invalidates all affected population summaries and its count is explicit.')
        if distinct < 30:
            points, _ = guarded_statistics(values[ident][metric], groups, original_counts, original_counts, mask)
            absolute[ident] = dict(metadata, status='unsupported_cohort', point_only={k: None if math.isnan(v) else 'positive_infinity' if v == math.inf else 'negative_infinity' if v == -math.inf else float(v) for k, v in points.items()})
            continue
        points, samples = statistics(values[ident][metric], mask)
        absolute[ident] = dict(metadata, statistics={key: interval(points[key], samples[key],
            allow_positive_infinity=allow_infinity) for key in STATISTICS})
    for contrast in contrasts:
        left, right = contrast['left'], contrast['right']
        if left not in values or right not in values:
            paired[contrast['id']] = dict(status='unresolved_original_prerequisite', left_missing=missing.get(left), right_missing=missing.get(right))
            continue
        if metric not in values[left] or metric not in values[right] or cohort not in masks[left]:
            continue
        mask = masks[left][cohort]
        distinct = len(np.unique(families[mask]))
        if distinct < 30:
            paired[contrast['id']] = dict(status='unsupported_cohort', queries=int(mask.sum()), distinct_query_families=distinct)
            continue
        lp, ls = statistics(values[left][metric], mask)
        rp, rs = statistics(values[right][metric], mask)
        with np.errstate(invalid='ignore', divide='ignore'):
            delta = {key: interval(lp[key] - rp[key], ls[key] - rs[key]) for key in STATISTICS}
        entry = dict(queries=int(mask.sum()), distinct_query_families=distinct,
                     negative_infinity_inputs=dict(left=int(np.isneginf(values[left][metric][mask]).sum()), right=int(np.isneginf(values[right][metric][mask]).sum())),
                     same_query_ids_and_same_family_draws=True, delta=delta)
        ratio = (metric == 'eligible_reference_count' and contrast.get('payload_ratio')) or contrast.get('E_ratio')
        if ratio:
            ratios = {}
            for key in STATISTICS:
                cutoff = 1e-8 if metric == 'hard_selected_E' and key == 'natural_mean' else 0.
                valid = np.isfinite(rs[key]) & (rs[key] >= cutoff if cutoff else rs[key] > 0)
                sample = np.full(len(counts), np.nan)
                with np.errstate(invalid='ignore', divide='ignore'):
                    sample[valid] = ls[key][valid] / rs[key][valid]
                point = lp[key] / rp[key] if math.isfinite(rp[key]) and (rp[key] >= cutoff if cutoff else rp[key] > 0) else np.nan
                ratios[key] = interval(point, sample)
                ratios[key]['invalid_denominator_resamples'] = int((~valid).sum())
            entry['ratio'] = ratios
        paired[contrast['id']] = entry
    return absolute, paired, new_computations


def run(spec, out, stop):
    started = time.monotonic()
    panel = spec['panel']
    primary = read(checked(spec['primary_result']))['result']
    roster = read(checked(spec['consumer_roster']))
    science = read(checked(spec['scientific']))
    if science['uncertainty']['replicates'] != 32768 or science['uncertainty']['seed'] != 271028:
        raise ValueError('Original bootstrap identity required')
    draws = primary['shared_family_draws'][panel]
    counts = array(draws['counts'], 'r')
    if len(counts) != 32768:
        raise ValueError('All original32768 shared resamples required')
    ids, families = [array(draws[k]) for k in ('query_ids', 'query_families')]
    labels = list(dict.fromkeys(int(v) for v in families))
    if labels != draws['families_in_first_occurrence_order'] or counts.shape[1] != len(labels):
        raise ValueError('Original whole-family order differs')
    lookup = {v: i for i, v in enumerate(labels)}
    groups = np.asarray([lookup[int(v)] for v in families], np.int64)
    original_counts = np.ones((1, len(labels)), np.uint16)
    denominators = array(draws['query_records_per_draw'])
    # Check the whole-family multiplicity-to-query mapping, including nonsingletons.
    sizes = np.bincount(groups, minlength=len(labels)).astype(np.int64)
    if not np.array_equal(np.asarray(counts, np.int64) @ sizes, denominators):
        raise ValueError('Shared draw query denominators differ')
    definitions = [d for d in roster['profiles'] if d['panel'] == panel]
    if len(definitions) != 49:
        raise ValueError('All49 original profiles in each panel required')
    all_records, all_undefined = load_profiles(spec)
    final = read(checked(spec['final_mechanism_result']))['result']
    half = read(checked(spec['half_mechanism_result']))['result']
    boundary = array(final['arms']['beta0']['panels'][panel]['common_boundary']['mask']).astype(bool)
    if boundary.shape != ids.shape:
        raise ValueError('Common final-control boundary population differs')
    records, missing, values, masks = {}, {}, {}, {}
    for definition in definitions:
        ident = definition['profile_id']
        if ident not in all_records:
            missing[ident] = all_undefined[ident]
            continue
        entry = all_records[ident]
        profile = unbundle(entry['profile'])
        if not np.array_equal(profile['query_ids'], ids) or not np.array_equal(profile['query_families'], families):
            raise ValueError('Original paired query/family order differs')
        records[ident] = dict(profile=entry['profile'], definition=definition,
                              original_decision_eligible=entry['decision_eligible'], descriptive_only=True)
        values[ident] = metrics(profile)
        masks[ident] = cohort_masks(profile, boundary)
        if ident == panel + '-root-global':
            common_profile = {k: v for k, v in profile.items() if k in
                ('query_ids', 'query_families', 'source_radius_quartile', 'support_distance_quartile', 'family_size_bin')}
        del profile
    contrasts = comparison_roster(roster['profiles'], panel)
    for arm in ('beta0', 'beta025'):
        for label, mechanism in [('half', half), ('final', final)]:
            ident = panel + '-' + arm + '-E-' + label
            entry = mechanism['arms'][arm]['panels'][panel]
            if entry['status'] != 'complete':
                missing[ident] = entry
                continue
            if not np.array_equal(array(entry['query_ids']), ids) or not np.array_equal(array(entry['query_families']), families):
                raise ValueError('Mechanism E population differs')
            values[ident] = {'hard_selected_E': array(entry['E'])}
            profile = dict(common_profile, own_leaf=array(entry['path'])[:, 3])
            masks[ident] = cohort_masks(profile, boundary)
            records[ident] = dict(source=entry, descriptive_only=True,
                                  original_decision_qualified=bool(entry.get('decision_qualified')))
        contrasts.append(dict(id=panel + '-' + arm + '-E-final-half', kind='E-final-half',
                              left=panel + '-' + arm + '-E-final', right=panel + '-' + arm + '-E-half',
                              effect='left statistic minus right statistic', E_ratio=True,
                              cohort_scope='Same final left-arm mask on both checkpoints; no convergence claim from absence of improvement.'))
    for label in ('half', 'final'):
        contrasts.append(dict(id=panel + '-E-feedback-control-' + label, kind='E-feedback-control',
                              left=panel + '-beta025-E-' + label, right=panel + '-beta0-E-' + label,
                              effect='left statistic minus right statistic', E_ratio=True,
                              cohort_scope='Same feedback-arm mask on both arms; source/common-boundary masks shared.'))
    if len(contrasts) != 116:
        raise AssertionError('Complete quality plus E contrast roster required')
    cohort_names = sorted({name for entry in masks.values() for name in entry})
    metric_names = sorted({name for entry in values.values() for name in entry})
    identity = dict(execution=spec['descriptive_execution'], scientific=spec['scientific'],
                    panel=panel, draws=draws, profiles=records, missing_profiles=missing,
                    contrasts=contrasts, common_boundary=final['arms']['beta0']['panels'][panel]['common_boundary'])
    write(out / 'retained/identity.json', identity)
    identity_binding = bind(out / 'retained/identity.json')
    output_records = {}
    new_computations = 0
    inherited_completed_chunks = 0
    for cohort in cohort_names:
        for metric in metric_names:
            if stop[0] or time.monotonic() - started > spec['seconds'] - 60:
                return dict(complete_descriptive=False, identity=identity_binding, chunks=output_records,
                            reason='Bounded execution safely published complete chunks; original roster remains required.',
                            completed_new_bootstrap_vectors=new_computations, source_panels_pooled=False)
            path = out / 'retained' / (cohort + '--' + metric + '.json.gz')
            if path.exists():
                with gzip.open(path, 'rt') as stream:
                    saved = json.load(stream)
                if saved['identity'] != identity_binding or saved['cohort'] != cohort or saved['metric'] != metric:
                    raise ValueError('Saved descriptive chunk belongs to a different immutable identity')
                output_records[cohort + '/' + metric] = bind(path)
                inherited_completed_chunks += 1
                continue
            absolute, paired, computed = process_chunk(values, masks, contrasts, families, groups,
                counts, original_counts, metric, cohort, missing)
            new_computations += computed
            gzip_write(path, dict(identity=identity_binding, cohort=cohort, metric=metric,
                                  absolute=absolute, paired=paired, confidence=.95,
                                  scope='Conditional descriptive family-percentile intervals, not adjusted gates or promotion. Same shared family draws for every statistic and contrast.'))
            output_records[cohort + '/' + metric] = bind(path)
            write(out / 'progress.json', dict(panel=panel, completed_chunks=len(output_records),
                required_chunks=len(cohort_names) * len(metric_names), new_bootstrap_vectors=new_computations,
                elapsed_seconds=time.monotonic() - started))
            del absolute, paired
            gc.collect()
    counts._mmap.close()
    return dict(complete_descriptive=True, identity=identity_binding, chunks=output_records,
                original_profile_dispositions=len(definitions), descriptive_E_profiles=4,
                paired_comparison_definitions=len(contrasts), metrics=metric_names, cohorts=cohort_names,
                missing_original_prerequisites=missing, new_bootstrap_vectors=new_computations,
                inherited_completed_chunks=inherited_completed_chunks, shared_draws=draws,
                actual_model_retraining=False, source_panels_pooled=False, promotion_claim=False,
                scope='All original49 profiles in this panel or explicit original-prerequisite dispositions; full means/tails/quantiles/payload, original supported cohorts, own-window controls, half/full, feedback/control and graph-arithmetic contrasts. Joint hard-E/local-R remains a separately required additive diagnostic. Original18 adjusted decisions stay in their separate unchanged consumer.')


def main(path):
    spec = read(path)
    out = Path(spec['output'])
    (out / 'retained').mkdir(parents=True, exist_ok=True)
    (out / 'scratch').mkdir(exist_ok=True)
    started = time.monotonic()
    guard = threadpool_limits(1)
    stop = [False]
    signal.signal(signal.SIGTERM, lambda *args: stop.__setitem__(0, True))
    try:
        resolve_producers(spec)
        result = run(spec, out, stop)
        write(out / 'result.json', dict(status='complete', result=result, elapsed_seconds=time.monotonic() - started))
    except BaseException as exc:
        write(out / 'result.json', dict(status='failed', error=str(exc), traceback=traceback.format_exc(),
                                       scientific_rejection=False, elapsed_seconds=time.monotonic() - started))
        raise


if __name__ == '__main__':
    main(sys.argv[1])
