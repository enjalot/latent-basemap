"""Synthetic exact-arithmetic fixtures and a bounded complete-sized cost sample."""
from pathlib import Path
import hashlib
import math
import sys
import time
import traceback
import numpy as np
from threadpoolctl import threadpool_limits
from .durable_common import bind, read, write
from .p1r3_descriptive_statistics_v1 import statistic_samples, expanded_oracle, interval, STATISTICS


def run(spec, out):
    groups = np.array([0, 1, 0, 2, 3, 3], np.int64)
    counts = np.array([[1, 1, 1, 1], [2, 0, 0, 2], [0, 2, 2, 0], [0, 0, 0, 0]], np.uint16)
    tests = [np.array([1e16, 1., -1e16, 3., 5., 7.]),
             np.array([0., 1., np.inf, np.inf, 5., 5.]),
             np.array([np.nan, 1., np.nan, 4., 5., 5.]),
             np.full(6, .1), np.zeros(6), np.full(6, np.inf),
             np.array([2.**-1074, 2.**-1074, -2.**-1074, 0., 0., 0.])]
    comparisons = 0
    for values in tests:
        for mask in (np.ones(6, bool), np.array([1, 0, 1, 0, 1, 0], bool), np.zeros(6, bool)):
            actual = statistic_samples(values, groups, counts, mask)
            for row, multiplicities in enumerate(counts):
                expanded = np.repeat(values[mask], multiplicities[groups[mask]])
                expected = expanded_oracle(expanded)
                for key in STATISTICS:
                    a, b = actual[key][row], expected[key]
                    if not (a == b or math.isnan(a) and math.isnan(b)):
                        raise AssertionError(str((key, a, b, values.tolist(), mask.tolist(), multiplicities.tolist())))
                    comparisons += 1
    assert interval(np.inf, np.full(32768, np.inf), allow_positive_infinity=True)['descriptive95'] == ['positive_infinity', 'positive_infinity']
    assert interval(.1, np.full(32768, .1))['descriptive95'] == [.1, .1]
    invalid = np.full(32768, .1)
    invalid[5] = np.nan
    assert interval(.1, invalid)['invalid_resamples'] == 1 and interval(.1, invalid)['descriptive95'] is None
    assert interval(.1, np.full(32768, .1), supported=False)['status'] == 'unsupported_cohort'
    rng = np.random.Generator(np.random.PCG64(271028))
    times = []
    for n in (2048, 512):
        labels = np.arange(n, dtype=np.int64)
        for size in (n, n // 4, n // 16):
            family_counts = np.empty((128, n), np.uint16)
            for row in range(128):
                draws = rng.integers(0, n, size=n, dtype=np.int64)
                family_counts[row] = np.bincount(draws, minlength=n)
            mask = np.arange(n) < size
            vectors = [rng.uniform(size=n), rng.uniform(size=n) * 1000000.,
                       np.where(rng.uniform(size=n) < .3, np.inf, rng.integers(0, 1000000, size=n).astype(float)),
                       np.where(rng.uniform(size=n) < .3, np.nan, rng.uniform(size=n))]
            for kind, values in enumerate(vectors):
                begin = time.process_time()
                answer = statistic_samples(values, labels, family_counts, mask)
                seconds = time.process_time() - begin
                times.append(dict(panel_queries=n, cohort_queries=size, kind=kind, replicates=128,
                                  CPU_seconds=seconds, full32768_with1p25_CPU_seconds=seconds * 256 * 1.25,
                                  result_sha256=hashlib.sha256(b''.join(answer[k].tobytes() for k in STATISTICS)).hexdigest()))
    write(out / 'retained/timing.json', times)
    return dict(exact_expanded_oracle_comparisons=comparisons, whole_family_expansion=True,
                natural_means='Literal math.fsum on all expanded finite query records, then division; no BLAS mean substitution.',
                empirical_quantiles='Integer weighted CDF exactly matches expanded inverseCDF, including+inf.',
                original_replicates=32768, statistics=list(STATISTICS), timing=bind(out / 'retained/timing.json'),
                invalid_constant_infinite_undersized_cases_pass=True,
                scope='Synthetic arithmetic and cost only; no real outcomes, models, sealed rows or changed scientific definitions.')


def main(path):
    spec = read(path)
    out = Path(spec['output'])
    (out / 'retained').mkdir(parents=True, exist_ok=True)
    (out / 'scratch').mkdir(exist_ok=True)
    guard = threadpool_limits(1)
    started = time.monotonic()
    try:
        write(out / 'result.json', dict(status='complete', result=run(spec, out), elapsed_seconds=time.monotonic() - started))
    except BaseException as exc:
        write(out / 'result.json', dict(status='failed', error=str(exc), traceback=traceback.format_exc(), scientific_rejection=False,
                                       elapsed_seconds=time.monotonic() - started))
        raise


if __name__ == '__main__':
    main(sys.argv[1])
