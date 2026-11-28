"""Check exact integer-bin means against literal fsum, then measure the full path."""
from pathlib import Path
import math
import sys
import time
import traceback
import numpy as np
from threadpoolctl import threadpool_limits
from .durable_common import read, write
from . import owner_p1r3_descriptive_fixture_v1 as original
from .p1r3_descriptive_statistics_v2 import statistic_samples, ExactFamilySum


def run(spec, out):
    rng = np.random.Generator(np.random.PCG64(271028))
    cases = 0
    for n in (3, 32, 129):
        candidates = [rng.uniform(-1, 1, n), np.full(n, .1), np.zeros(n),
                      np.ldexp(rng.uniform(-1, 1, n), rng.integers(-1074, 901, n)),
                      np.resize(np.array([1e16, 1., -1e16]), n),
                      np.resize(np.array([1., 2.**-53, 2.**-54]), n),
                      np.resize(np.array([2.**-1074, 2.**-1074, -2.**-1074]), n)]
        weights = rng.integers(0, 20, size=(64, n), dtype=np.int64)
        weights[0] = 0
        for values in candidates:
            answer = ExactFamilySum(values).means(weights, weights.sum(1))
            for row in range(len(weights)):
                expanded = np.repeat(values, weights[row])
                expected = math.fsum(expanded.tolist()) / len(expanded) if len(expanded) else np.nan
                if not (answer[row] == expected or math.isnan(answer[row]) and math.isnan(expected)):
                    raise AssertionError(str((n, row, answer[row], expected)))
                cases += 1
    # The original fixture's expected values still use literal expansion/fsum
    # and independent sorting. Only its implementation-under-test is replaced.
    original.statistic_samples = statistic_samples
    result = original.run(spec, out)
    result.update(exact_integer_sum_adversarial_cases=cases,
                  natural_means='Exact signed integer limbs; correctly round the full exact sum before original division, verified against literal expanded math.fsum/n. No rounded value-times-count shortcut.',
                  accumulator_bound='Each limb magnitude<2**24 and total multiplicity<=2**28: every product and partial sum has magnitude<2**52 and is an exact binary64 integer.',
                  implementation='p1r3_descriptive_statistics_v2')
    return result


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
