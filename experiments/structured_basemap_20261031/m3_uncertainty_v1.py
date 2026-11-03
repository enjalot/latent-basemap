"""M3 original replicate-major family resampling, explicit undefined values.

This module does not choose metrics, comparisons, populations or gates.
Positive infinity remains a valid inverse-budget outcome. A selected undefined
value makes that replicate statistic undefined, without redraw or deletion.
"""
import hashlib
import math
import numpy as np

QUANTILES = np.asarray([0., .01, .05, .1, .5, .9, .95, .99, 1.])


def weighted_means(values, counts):
    values, counts = np.asarray(values, np.float64), np.asarray(counts, np.int64)
    if values.ndim != 2 or counts.ndim != 2 or values.shape[0] != counts.shape[1]:
        raise ValueError('Aligned query rows and integer family multiplicities required')
    if np.any(counts < 0) or np.any(counts.sum(1) == 0):
        raise ValueError('Positive replicate populations required')
    finite = np.isfinite(values)
    result = counts.astype(np.float64) @ np.where(finite, values, 0.)
    result /= counts.sum(1)[:, None]
    for column in range(values.shape[1]):
        row = values[:, column]
        plus = counts[:, np.isposinf(row)].sum(1) > 0
        minus = counts[:, np.isneginf(row)].sum(1) > 0
        undefined = (counts[:, np.isnan(row)].sum(1) > 0) | (plus & minus)
        result[plus, column] = np.inf
        result[minus, column] = -np.inf
        result[undefined, column] = np.nan
        if np.all(row == row[0]):
            result[:, column] = row[0]
    return result


def weighted_quantiles(values, counts, quantiles=QUANTILES):
    values, counts = np.asarray(values, np.float64), np.asarray(counts, np.int64)
    probabilities = np.asarray(quantiles, np.float64)
    if values.ndim != 1 or counts.ndim != 2 or len(values) != counts.shape[1]:
        raise ValueError('Aligned one-column values and family multiplicities required')
    if np.any(counts < 0) or np.any(counts.sum(1) == 0) or np.any((probabilities < 0) | (probabilities > 1)):
        raise ValueError('Invalid counts/quantiles')
    order = np.argsort(values, kind='stable')
    cumulative = np.cumsum(counts[:, order], axis=1, dtype=np.int64)
    targets = np.maximum(1, np.ceil(counts.sum(1)[:, None]*probabilities).astype(np.int64))
    result = np.empty(targets.shape, np.float64)
    for index in range(len(probabilities)):
        positions = np.argmax(cumulative >= targets[:, index, None], axis=1)
        result[:, index] = values[order[positions]]
    result[counts[:, np.isnan(values)].sum(1) > 0] = np.nan
    return result


def point_means(values):
    values = np.asarray(values, np.float64)
    result = np.empty(values.shape[1], np.float64)
    for j, column in enumerate(values.T):
        if np.isnan(column).any() or (np.isposinf(column).any() and np.isneginf(column).any()):
            result[j] = np.nan
        else:
            result[j] = math.fsum(float(x) for x in column)/len(column)
    return result


def resample(values, seed, replicates=65536, batch=128, progress=None):
    values = np.asarray(values, np.float64)
    if values.ndim != 2 or len(values) != 4096 or not 1 <= batch <= 128:
        raise ValueError('Original4096 family representatives and at most128 replicates/batch required')
    rng = np.random.Generator(np.random.PCG64(seed))
    initial_state = rng.bit_generator.state
    digest = hashlib.sha256()
    means = np.empty((replicates, values.shape[1]), np.float64)
    quantiles = np.empty((replicates, values.shape[1], len(QUANTILES)), np.float64)
    for first in range(0, replicates, batch):
        last = min(first+batch, replicates)
        draw = rng.integers(0, 4096, size=(last-first, 4096), dtype=np.int64)
        digest.update(draw.astype('<i8', copy=False).tobytes())
        counts = np.stack([np.bincount(row, minlength=4096) for row in draw])
        means[first:last] = weighted_means(values, counts)
        for j in range(values.shape[1]):
            quantiles[first:last, j] = weighted_quantiles(values[:, j], counts)
        if progress is not None: progress(last)
    return dict(point_mean=point_means(values), bootstrap_mean=means,
        bootstrap_quantiles=quantiles, quantile_probabilities=QUANTILES.copy(),
        seed=seed, replicates=replicates, initial_rng_state=initial_state,
        final_rng_state=rng.bit_generator.state, draw_int64_le_sha256=digest.hexdigest(),
        full_original_stream=replicates == 65536,
        scope='Original per-source4096-family stream; no dropping undefined replicates or replacing infinities.')


def qualify():
    counts = np.asarray([[2, 0, 1, 1], [0, 4, 0, 0], [1, 1, 1, 1]], np.int64)
    values = np.asarray([[.125, 0., 2., 1.], [.5, np.inf, 2., np.nan],
                         [.75, 3., 2., 2.], [1., 4., 2., 3.]], np.float64)
    got = weighted_means(values, counts)
    expected = np.stack([point_means(np.repeat(values, row, axis=0)) for row in counts])
    if not np.allclose(got, expected, atol=1e-12, rtol=1e-12, equal_nan=True):
        raise AssertionError('Counts@values differs from independent scalar math.fsum')
    for j in range(values.shape[1]):
        gotq = weighted_quantiles(values[:, j], counts)
        scalar = []
        for row in counts:
            expanded = np.sort(np.repeat(values[:, j], row))
            scalar.append(np.full(len(QUANTILES), np.nan) if np.isnan(expanded).any() else
                expanded[np.maximum(0, np.ceil(len(expanded)*QUANTILES).astype(np.int64)-1)])
        if not np.array_equal(gotq, np.asarray(scalar), equal_nan=True):
            raise AssertionError('Integer-multiplicity inverse CDF differs from expanded scalar population')
    if not np.array_equal(got[:, 2], np.full(3, 2.)):
        raise AssertionError('Constant-column exactness failed')
    return dict(status='passed', rows=4, replicates=3, mean_atol=1e-12, mean_rtol=1e-12,
        complete_integer_quantile_parity=True, unreachable_infinity_preserved=True,
        selected_undefined_propagated=True, constant_columns_exact=True)
