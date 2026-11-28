"""Original same-query hard approximation error versus local retrieval diagnostic."""
from pathlib import Path
from collections import OrderedDict
import hashlib
import math
import sys
import time
import traceback
import numpy as np
from threadpoolctl import threadpool_limits
from .durable_common import bind, checked, read, write
from .owner_p1r3_fit_v1 import resolve_producers
from .owner_p1r3_primary_uncertainty_v1 import load_profiles
from .owner_r4_profiles_v1 import unbundle
from .p1r3_descriptive_statistics_v2 import ExactFamilySum, interval
from .owner_p1r3_descriptive_uncertainty_v2 import guarded_statistics, process_chunk


def array(binding, mmap=None):
    return np.load(checked(binding), mmap_mode=mmap, allow_pickle=False)


def means(values, groups, counts, mask):
    selected = np.flatnonzero(mask)
    data = np.asarray(values, np.float64)[selected]
    finite = np.isfinite(data)
    exact = ExactFamilySum(data[finite])
    result = np.full(len(counts), np.nan)
    for first in range(0, len(counts), 128):
        last = min(len(counts), first + 128)
        weight = np.asarray(counts[first:last, groups[selected]], np.int64)
        total = weight.sum(1)
        nfinite = weight[:, finite].sum(1)
        output = exact.means(weight[:, finite], nfinite)
        output[nfinite != total] = np.nan
        result[first:last] = output
    return result


def selected_support_varies(x, y, groups, counts):
    """A constant selected population has undefined correlation, at any weights.

    This support check avoids cancellation in the centered second moments.
    Nonfinite observations are still rejected by the original moment handling.
    """
    result = np.zeros(len(counts), bool)
    for first in range(0, len(counts), 128):
        last = min(len(counts), first + 128)
        selected = counts[first:last, groups] > 0
        xmin = np.min(np.where(selected, x[None, :], np.inf), axis=1)
        xmax = np.max(np.where(selected, x[None, :], -np.inf), axis=1)
        ymin = np.min(np.where(selected, y[None, :], np.inf), axis=1)
        ymax = np.max(np.where(selected, y[None, :], -np.inf), axis=1)
        result[first:last] = (xmin < xmax) & (ymin < ymax)
    return result


def relation(x, y, ids, families, groups, counts):
    x, y = np.asarray(x, np.float64), np.asarray(y, np.float64)
    if x.shape != y.shape or x.shape != ids.shape:
        raise ValueError('Exact paired query identities required')
    nfamilies = counts.shape[1]
    one = np.ones((1, nfamilies), np.uint16)
    all_rows = np.ones(len(ids), bool)
    if not np.isfinite(x).all():
        return dict(status='invalid_hard_E_input', invalid_queries=int((~np.isfinite(x)).sum()),
                    reason='No E-ordered cohort or correlation is fabricated from invalid hard-probe output.')
    xcenter = math.fsum(x.tolist()) / len(x)
    yf = y[np.isfinite(y)]
    ycenter = math.fsum(yf.tolist()) / len(yf) if len(yf) else 0.
    xx, yy = x - xcenter, y - ycenter
    vectors = (xx, yy, xx * xx, yy * yy, xx * yy)
    samples = [means(v, groups, counts, all_rows) for v in vectors]
    points = [means(v, groups, one, all_rows)[0] for v in vectors]

    def pearson(v, support_varies):
        a, b, aa, bb, ab = [np.asarray(t, np.float64) for t in v]
        vx, vy = aa - a * a, bb - b * b
        valid = np.isfinite(vx) & np.isfinite(vy) & (vx > 0) & (vy > 0) & support_varies
        output = np.full(np.shape(vx), np.nan)
        if np.all(x == x[0]) or (len(yf) and np.all(yf == yf[0])):
            return output
        with np.errstate(invalid='ignore', divide='ignore'):
            output[valid] = (ab[valid] - a[valid] * b[valid]) / np.sqrt(vx[valid] * vy[valid])
        return output

    varying_draws = selected_support_varies(x, y, groups, counts)
    corr = pearson(samples, varying_draws)
    point = float(pearson(points, selected_support_varies(x, y, groups, one)[0]))
    order = np.lexsort((ids, x))
    quartile = np.empty(len(ids), np.int8)
    quartile[order] = (4 * np.arange(len(ids)) // len(ids)).astype(np.int8)
    quartiles = {}
    for q in range(4):
        mask = quartile == q
        distinct = len(np.unique(families[mask]))
        xs, ys = [means(v, groups, counts, mask) for v in (x, y)]
        xp, yp = [means(v, groups, one, mask)[0] for v in (x, y)]
        quartiles[str(q + 1)] = dict(queries=int(mask.sum()), distinct_query_families=distinct,
            query_ID_order_sha256=hashlib.sha256(np.asarray(ids[mask], '<i8').tobytes()).hexdigest(),
            E_mean=interval(xp, xs, supported=distinct >= 30),
            local_metric_mean=interval(yp, ys, supported=distinct >= 30))
    finite_corr = corr[np.isfinite(corr)]
    return dict(status='computed', queries=len(ids), distinct_query_families=len(np.unique(families)),
                invalid_local_metric_queries=int((~np.isfinite(y)).sum()),
                constant_or_empty_selected_support_resamples=int((~varying_draws).sum()),
                Pearson=interval(point, corr, supported=len(np.unique(families)) >= 30),
                max_abs_finite_bootstrap_Pearson=float(np.max(np.abs(finite_corr))) if len(finite_corr) else None,
                E_quartiles=quartiles,
                arithmetic='Fixed full-sample finite centering, original fsum/n-equivalent moments on paired shared family draws; raw Pearson, no epsilon variance floor or clipping. Constant selected x or y support and nonpositive variance are undefined for each draw.',
                interpretation='Conditional association and fixed rank(E,stableID) quartile summaries. This is not a causal effect, surrogate-validation theorem, adjusted gate or promotion result.')


def fixture(spec, out):
    # Target the review objection on the exact successor, including <30 rows.
    ids = np.arange(40, dtype=np.int64)
    counts = np.ones((3, 40), np.uint16)
    counts[1, 5] = 0
    counts[1, 6] = 2
    counts[2] = 0
    values = np.linspace(0, 1, 40)
    values[5] = -np.inf
    points, samples = guarded_statistics(values, ids, counts, np.ones((1, 40), np.uint16), np.ones(40, bool))
    assert all(math.isnan(float(v)) for v in points.values())
    assert all(math.isnan(float(v[0])) and np.isfinite(v[1]) and math.isnan(float(v[2])) for v in samples.values())
    synthetic_values = {'p': {'coverage': values}}
    masks = {'p': {'all': np.ones(40, bool), 'small': ids < 10}}
    for cohort in ('all', 'small'):
        absolute, paired, computations = process_chunk(synthetic_values, masks, [], ids, ids,
            counts, np.ones((1, 40), np.uint16), 'coverage', cohort, {})
        assert absolute['p']['invalid_input_counts']['negative_infinity'] == 1
        if cohort == 'all':
            assert absolute['p']['statistics']['q0.99']['invalid_resamples'] == 2
            assert absolute['p']['statistics']['q0.99']['descriptive95'] is None
        else:
            assert absolute['p']['status'] == 'unsupported_cohort'
            assert all(v is None for v in absolute['p']['point_only'].values())
    rng = np.random.Generator(np.random.PCG64(271028))
    timings = []
    for panel, n in [('clean', 2048), ('fitted', 512)]:
        begin = time.process_time()
        ids = np.arange(n, dtype=np.int64)
        counts = np.empty((32768, n), np.uint16)
        for row in range(len(counts)):
            draws = rng.integers(0, n, size=n, dtype=np.int64)
            counts[row] = np.bincount(draws, minlength=n)
        construction = time.process_time() - begin
        x = rng.uniform(size=n) * 4
        for kind, y in [('recall', rng.uniform(size=n)), ('payload', rng.integers(1, 1000001, size=n).astype(float))]:
            begin = time.process_time()
            result = relation(x, y, ids, ids, ids, counts)
            seconds = time.process_time() - begin
            assert result['status'] == 'computed'
            timings.append(dict(panel=panel, kind=kind, full32768_relation_CPU_seconds=seconds,
                                count_construction_CPU_seconds=construction, correlation=result['Pearson'],
                                complete_relation_and_four_quartiles=True))
        del counts
    # Perfect and constant associations have known independent expectations.
    ids = np.arange(40, dtype=np.int64)
    counts = np.ones((128, 40), np.uint16)
    perfect = relation(ids.astype(float), 3 * ids.astype(float) + 4, ids, ids, ids, counts)
    assert abs(perfect['Pearson']['point'] - 1) < 1e-14
    constant = relation(np.ones(40), ids.astype(float), ids, ids, ids, counts)
    assert constant['Pearson']['point'] is None and constant['Pearson']['invalid_resamples'] == 128
    # Globally nonconstant vectors with constant/empty selected populations.
    # Each row is an explicit whole-family multiplicity vector, not a new draw.
    x = ids.astype(float) / 7 + .1
    y = (ids % 3).astype(float) * .3 + .1
    x[:4] = .1
    y[:4] = np.arange(4) / 11 + .1
    special = np.zeros((5, 40), np.uint16)
    special[0] = 1
    special[1, 7] = 40            # one selected record: both constants
    special[2, :4] = 10          # constant x, varying y
    special[3, [12, 15]] = 20    # varying x, constant y
    # Last row empty: undefined as before.
    subset = relation(x, y, ids, ids, ids, special)
    assert selected_support_varies(x, y, ids, special).tolist() == [True, False, False, False, False]
    assert subset['Pearson']['invalid_resamples'] == 4
    assert subset['constant_or_empty_selected_support_resamples'] == 4
    assert subset['Pearson']['descriptive95'] is None
    assert subset['Pearson']['point'] is not None
    return dict(selected_constant_subset_fixtures=True,
                negative_infinity_invalid_and_counted_supported_and_unsupported=True,
                perfect_and_constant_relation_fixtures=True, full32768_cost=timings,
                scope='Synthetic invalid-input qualification and complete-sized joint diagnostic cost; no fitted outcomes or protected rows.')


def production(spec, out):
    primary = read(checked(spec['primary_result']))['result']
    profiles, undefined = load_profiles(spec)
    mechanisms = {key: read(checked(spec[key + '_mechanism_result']))['result'] for key in ('half', 'final')}
    panel = spec['panel']
    draws = primary['shared_family_draws'][panel]
    counts = array(draws['counts'], 'r')
    ids, families = [array(draws[k]) for k in ('query_ids', 'query_families')]
    labels = list(dict.fromkeys(int(v) for v in families))
    if labels != draws['families_in_first_occurrence_order'] or len(counts) != 32768:
        raise ValueError('Original shared whole-family draws required')
    lookup = {v: i for i, v in enumerate(labels)}
    groups = np.asarray([lookup[int(v)] for v in families], np.int64)
    definitions = [d for d in read(checked(spec['consumer_roster']))['profiles'] if d['panel'] == panel and d['routing'] is not None]
    if len(definitions) != 48:
        raise ValueError('All48 original routed profile definitions required per panel')
    results = {}
    for definition in definitions:
        ident = definition['profile_id']
        if ident not in profiles:
            results[ident] = dict(status='undefined_original_prerequisite', reason=undefined[ident])
            continue
        route = definition['routing']
        endpoint = 'half' if route['updates'] == 20480 else 'final'
        entry = mechanisms[endpoint]['arms'][route['arm']]['panels'][panel]
        if entry['status'] != 'complete':
            results[ident] = dict(status='undefined_hard_E', reason=entry)
            continue
        profile = unbundle(profiles[ident]['profile'])
        if not np.array_equal(profile['query_ids'], ids) or not np.array_equal(profile['query_families'], families):
            raise ValueError('Local R query/family identity differs from shared draws')
        if not np.array_equal(array(entry['query_ids']), ids) or not np.array_equal(array(entry['query_families']), families):
            raise ValueError('Hard E query/family identity differs')
        paths = array(entry['path'])
        if not np.array_equal(paths[:, 3], profile['own_leaf']):
            raise ValueError('Local R and hard E do not share the actual saved route')
        e = array(entry['E'])
        vectors = {'coverage': profile['coverage'], 'eligible_reference_count': profile['eligible_reference_count']}
        vectors.update({'recall-B' + str(b): profile['recall'][:, i] for i, b in enumerate((15, 250, 2000, 100, 1000, 10000))})
        output = {metric: relation(e, v, ids, families, groups, counts) for metric, v in vectors.items()}
        path = out / 'retained' / (ident + '.json')
        write(path, dict(definition=definition, hard_E=entry, profile=profiles[ident]['profile'],
                        shared_draws=draws, metrics=output, descriptive_only=True))
        results[ident] = bind(path)
        write(out / 'progress.json', dict(panel=panel, completed_profiles=len(results), required_profiles=48))
    counts._mmap.close()
    return dict(complete_original_joint_diagnostic=True, panel=panel, original_profile_dispositions=48,
                metrics_each=8, shared_draws=draws, results=results,
                scope='Actual same-query/same-route hard E versus local R at all6budgets, coverage and payload. Both original panels remain separate. Qualified compiled and raw descriptive graphs retain their original labels; no adjusted gate or surrogate-quality theorem.')


def main(path):
    spec = read(path)
    out = Path(spec['output'])
    (out / 'retained').mkdir(parents=True, exist_ok=True)
    (out / 'scratch').mkdir(exist_ok=True)
    started = time.monotonic()
    guard = threadpool_limits(1)
    try:
        resolve_producers(spec)
        result = fixture(spec, out) if spec.get('mode') == 'fixture' else production(spec, out)
        write(out / 'result.json', dict(status='complete', result=result, elapsed_seconds=time.monotonic() - started))
    except BaseException as exc:
        write(out / 'result.json', dict(status='failed', error=str(exc), traceback=traceback.format_exc(), scientific_rejection=False,
                                       elapsed_seconds=time.monotonic() - started))
        raise


if __name__ == '__main__':
    main(sys.argv[1])
