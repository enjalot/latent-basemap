"""Shared family bootstrap for the frozen M2 R3 overlap comparison.

Percentile payloads are recomputed inside each resample. Root-only results
describe routing and ranking; they never select a head or its training horizon.
"""
from pathlib import Path
import hashlib
import resource
import sys
import time
import traceback
import numpy as np
from threadpoolctl import threadpool_limits
from .durable_common import bind, checked, read, write
from .owner_p1_profiles_v1 import unbundle
from .owner_m2_uncertainty_v1 import interval


def resampled_quantile(values, counts, q=.95):
    """NumPy linear quantile of each count-expanded bootstrap population."""
    values = np.asarray(values, np.float64)
    order = np.argsort(values, kind='stable')
    sorted_values = values[order]
    cumulative = np.cumsum(counts[:, order], axis=1, dtype=np.int32)
    size = cumulative[:, -1]
    rank = (size-1)*q
    low, high = np.floor(rank).astype(np.int64), np.ceil(rank).astype(np.int64)
    left = np.argmax(cumulative > low[:, None], axis=1)
    right = np.argmax(cumulative > high[:, None], axis=1)
    fraction = rank-low
    difference = sorted_values[right]-sorted_values[left]
    return np.where(fraction >= .5, sorted_values[right]-difference*(1-fraction),
                    sorted_values[left]+difference*fraction)


def qualify():
    values = np.array([0, 2, 2, 7, 7, 9, 100, 1000.], np.float64)
    counts = np.array([[1]*8, [8, 0, 0, 0, 0, 0, 0, 0], [0, 2, 0, 3, 0, 1, 0, 2],
                       [0, 0, 0, 0, 0, 0, 0, 8]], np.uint16)
    for q in (.1, .5, .95, .99):
        expected = np.array([np.quantile(np.repeat(values, row), q, method='linear') for row in counts])
        actual = resampled_quantile(values, counts, q)
        if not np.array_equal(actual, expected):
            raise AssertionError('Count-weighted linear quantile differs from expanded observations')
    return dict(passed=True, resamples=4, quantiles=[.1, .5, .95, .99],
                oracle='Explicit np.repeat then NumPy linear quantile; tied and degenerate samples')


def gate(parts):
    return dict(parts=parts, status='not_met' if any(v is False for v in parts.values())
                else 'passed' if all(v is True for v in parts.values()) else 'unresolved')


def run(spec, out):
    qualification = qualify()
    scored = read(checked(spec['profiles_binding']))['result']
    prepared = read(checked(scored['preparation']))['result']
    source = read(checked(prepared['source']))['result']
    if scored['scientific'] != spec['scientific']:
        raise ValueError('Frozen scientific registration differs')
    families = np.load(checked(source['roles']['query']['families']), allow_pickle=False).astype(np.int64)
    if len(families) != 4096 or len(np.unique(families)) != 4096:
        raise ValueError('Original 4096 one-query families required')
    order = np.argsort(families, kind='stable')
    stream_record = read(checked(spec['bootstrap_source']))['result']['stream']
    if (stream_record['seed'], stream_record['replicates'], stream_record['queries']) != (43, 5000, 4096):
        raise ValueError('Bootstrap identity differs')
    counts = np.load(checked(stream_record['counts']), allow_pickle=False)
    # Check the inherited random stream itself, not just its descriptive metadata.
    rng = np.random.Generator(np.random.PCG64(43))
    digest = hashlib.sha256()
    for i in range(5000):
        draw = rng.integers(0, 4096, size=4096, dtype=np.int64)
        digest.update(draw.astype('<i8', copy=False).tobytes())
        if not np.array_equal(counts[i], np.bincount(draw, minlength=4096)):
            raise AssertionError('Inherited family multiplicities differ')
    if digest.hexdigest() != stream_record['draw_int64_le_sha256']:
        raise AssertionError('Inherited random draw digest differs')
    weights = counts.astype(np.float64)/4096
    profiles = {name: unbundle(record['profile']) for name, record in scored['profiles'].items()}
    roots = ['root-all']+[arm+'-restricted-root' for arm in ('B', 'T', 'O', 'N')]
    heads = [arm+'-head' for arm in ('B', 'T', 'O')]
    has_heads = set(heads).issubset(profiles)
    if set(profiles) != set(roots+(heads if has_heads else [])):
        raise ValueError('Complete original five-root or eight-profile roster required')
    points, draws, absolute, p95, p95_draws = {}, {}, {}, {}, {}
    endpoints = ['R15', 'R250', 'R2000', 'R100', 'R1000', 'R10000',
                 'zeroR15', 'coverage', 'zeroC', 'mean_payload']
    for name, profile in profiles.items():
        values = np.column_stack((profile['recall'], profile['recall'][:, 0] == 0,
                                  profile['coverage'], profile['coverage'] == 0,
                                  profile['eligible_reference_count']))
        if not np.isfinite(values).all():
            raise ValueError('Nonfinite required statistic: '+name)
        points[name], draws[name] = values.mean(0), weights @ values[order]
        p95[name] = float(np.quantile(profile['eligible_reference_count'], .95, method='linear'))
        p95_draws[name] = resampled_quantile(profile['eligible_reference_count'][order], counts)
        absolute[name] = dict(means=interval(points[name], draws[name]),
                             payload_p95=interval(p95[name], p95_draws[name]))
        np.save(out/'retained'/(name+'-replicates.npy'), draws[name], allow_pickle=False)
        np.save(out/'retained'/(name+'-payload-p95.npy'), p95_draws[name], allow_pickle=False)
        write(out/'progress.json', dict(complete_absolute=list(absolute)))

    def contrast(a, b, retention=False):
        result = dict(candidate=a, control=b,
                      marginal95=interval(points[a][:7]-points[b][:7], draws[a][:, :7]-draws[b][:, :7]))
        if retention:
            result['retention7'] = interval(points[a][:7]-points[b][:7], draws[a][:, :7]-draws[b][:, :7], alpha=.05/7)
        da, db = points[a][7]-points[a][0], points[b][7]-points[b][0]
        ra, rb = draws[a][:, 7]-draws[a][:, 0], draws[b][:, 7]-draws[b][:, 0]
        with np.errstate(divide='ignore', invalid='ignore'):
            result['eligible_missed_relative_reduction_B15'] = interval((db-da)/db if db > 0 else np.nan, (rb-ra)/rb)
        return result

    def routing(a, b):
        pa, pb, ra, rb = points[a], points[b], draws[a], draws[b]
        with np.errstate(divide='ignore', invalid='ignore'):
            excluded = (ra[:, 7]-rb[:, 7])/(1-rb[:, 7])
            mean_ratio = ra[:, 9]/rb[:, 9]
            tail_ratio = p95_draws[a]/p95_draws[b]
        return dict(coverage_difference=interval(pa[7]-pb[7], ra[:, 7]-rb[:, 7]),
                    excluded_mass_relative_reduction=interval((pa[7]-pb[7])/(1-pb[7]) if pb[7] < 1 else np.nan, excluded),
                    mean_payload_ratio=interval(pa[9]/pb[9] if pb[9] > 0 else np.nan, mean_ratio),
                    p95_payload_ratio=interval(p95[a]/p95[b] if p95[b] > 0 else np.nan, tail_ratio),
                    zeroC_difference=interval(pa[8]-pb[8], ra[:, 8]-rb[:, 8]))

    routes = {a+'--minus--'+b: routing(a+'-restricted-root', b+'-restricted-root')
              for a, b in [('T', 'O'), ('T', 'B'), ('O', 'B'), ('N', 'B')]}
    diagnostic = {a+'--minus--'+b: contrast(a, b) for a, b in
                  [(a, 'root-all') for a in roots[1:]]+
                  [('T-restricted-root', 'O-restricted-root'), ('T-restricted-root', 'B-restricted-root'),
                   ('O-restricted-root', 'B-restricted-root'), ('N-restricted-root', 'B-restricted-root')]}
    primary, retention, gates = {}, {}, {}
    r = routes['T--minus--O']
    def compare(value, operator, threshold):
        if value is None:
            return None
        return bool(operator(value, threshold))
    import operator as op
    gates['routing'] = gate(dict(excluded_point_min=compare(r['excluded_mass_relative_reduction']['point'], op.ge, .1),
        coverage_lower_positive=compare(r['coverage_difference']['lower'], op.gt, 0),
        mean_payload=compare(r['mean_payload_ratio']['point'], op.le, 1.1),
        p95_payload=compare(r['p95_payload_ratio']['point'], op.le, 1.2),
        zeroC_point=compare(r['zeroC_difference']['point'], op.le, .005)))
    if has_heads:
        for b in ('O-head', 'B-head', 'T-restricted-root'):
            key = 'T-head--minus--'+b
            record = contrast('T-head', b, True)
            retention[key] = record
            p, low, keep = record['marginal95']['point'], record['marginal95']['lower'], record['retention7']
            parts = dict(B15_point_min=compare(p[0], op.ge, .005), B15_lower_positive=compare(low[0], op.gt, 0))
            parts.update({endpoints[i]+'_retention': compare(keep['lower'][i], op.gt, -.005) for i in range(6)})
            parts['zeroR15_retention'] = compare(keep['upper'][6], op.le, .01)
            gates[key] = gate(parts)
            if b == 'O-head':
                primary[key] = record
        for arm in ('B', 'T', 'O'):
            diagnostic[arm+'-head--minus--own-root'] = contrast(arm+'-head', arm+'-restricted-root')
        load = routes['T--minus--B']
        gates['application_payload'] = gate(dict(mean_payload=compare(load['mean_payload_ratio']['point'], op.le, 1.35),
            p95_payload=compare(load['p95_payload_ratio']['point'], op.le, 1.5)))
    cohorts = {}
    if spec.get('cohorts_binding'):
        record = read(checked(spec['cohorts_binding']))['result']
        masks = unbundle(record['query_masks'])
        if record['preparation'] != scored['preparation']:
            raise ValueError('Frozen cohort preparation differs')
        for a, b in ([('T-head', b) for b in ('O-head', 'B-head', 'T-restricted-root')] if has_heads
                     else [('T-restricted-root', b) for b in ('O-restricted-root', 'B-restricted-root')]):
            values = np.column_stack((profiles[a]['recall']-profiles[b]['recall'],
                        (profiles[a]['recall'][:, 0] == 0).astype(float)-(profiles[b]['recall'][:, 0] == 0)))
            records = {}
            for name, mask in masks.items():
                mask = np.asarray(mask, bool)
                n = int(mask.sum())
                row = dict(queries=n, scope='Descriptive marginal95 shared family draws; no subgroup gate')
                if n:
                    point = values[mask].mean(0)
                    if n >= 32:
                        sm = mask[order]
                        denominator = weights @ sm.astype(float)
                        with np.errstate(divide='ignore', invalid='ignore'):
                            samples = (weights[:, sm] @ values[order[sm]])/denominator[:, None]
                        row['marginal95'] = interval(point, samples)
                    else:
                        row.update(point=point.tolist(), interval='N<32; point only')
                records[name] = row
            cohorts[a+'--minus--'+b] = records
    return dict(scientific=spec['scientific'], profiles=spec['profiles_binding'], stream=stream_record,
                qualification=qualification, statistics_endpoints=endpoints, absolute=absolute, primary=primary,
                retention_families=retention, diagnostic=diagnostic, routing=routes, gates=gates, cohorts=cohorts,
                cohorts_binding=spec.get('cohorts_binding'), heads_present=has_heads,
                percentile_method='Each arm p95 is recomputed on count-expanded observations within every identical family draw; ratio is then formed. No ratio-of-fixed-percentiles shortcut.',
                scope='Exploratory original 4096 development families conditional on selected support, parents, books and single fits. Invalid resamples leave affected intervals unresolved. Root-only results cannot veto or select any of three heads. No promotion or family rejection.',
                host_peak_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024)


def main(path):
    spec = read(path)
    out = Path(spec['output'])
    (out/'retained').mkdir(parents=True, exist_ok=True)
    (out/'scratch').mkdir(exist_ok=True)
    guard = threadpool_limits(1)
    begun = time.monotonic()
    try:
        result = run(spec, out)
        write(out/'result.json', dict(status='complete', result=result, elapsed_seconds=time.monotonic()-begun))
    except BaseException as exc:
        write(out/'result.json', dict(status='failed', error=str(exc), traceback=traceback.format_exc(),
                                     scientific_rejection=False, elapsed_seconds=time.monotonic()-begun))
        raise


if __name__ == '__main__':
    main(sys.argv[1])
