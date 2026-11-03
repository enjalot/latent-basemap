"""Exact integer-bin family sums, preserving rounded fsum/n and integer CDFs.

Every finite binary64 value is decomposed into signed base2**24 integer limbs.
Weighted limb sums are exact in binary64 while the sum of absolute integer
products is below2**53. Python integers recombine the exact sum; Fraction
rounds it once to binary64 before the original division by query count.
"""
import math
from fractions import Fraction
import numpy as np


QUANTILES = (.01, .05, .10, .50, .95, .99)
STATISTICS = ('natural_mean', 'conditional_defined_mean', 'conditional_finite_mean',
              'minimum', 'maximum', 'conditional_finite_median',
              'finite_fraction_all_queries', 'undefined_fraction_all_queries',
              'positive_infinity_fraction_all_queries') + tuple('q' + str(p) for p in QUANTILES)


class ExactFamilySum:
    def __init__(self, values):
        ratios = [float(v).as_integer_ratio() for v in values]
        self.scale = max((den.bit_length() - 1 for num, den in ratios), default=0)
        self.denominator = 1 << self.scale
        integers = [num << (self.scale - (den.bit_length() - 1)) for num, den in ratios]
        self.limb_count = max(1, (max((abs(v).bit_length() for v in integers), default=0) + 23) // 24)
        self.limbs = np.empty((len(values), self.limb_count), np.float64)
        for i, value in enumerate(integers):
            sign = -1 if value < 0 else 1
            value = abs(value)
            for j in range(self.limb_count):
                self.limbs[i, j] = sign * (value & ((1 << 24) - 1))
                value >>= 24
            if value:
                raise AssertionError('Unrepresented integer limb')

    def means(self, weights, denominator):
        weights = np.asarray(weights, np.int64)
        denominator = np.asarray(denominator, np.int64)
        if weights.shape != (len(denominator), len(self.limbs)) or np.any(weights < 0):
            raise ValueError('Exact sum multiplicities have the wrong identity/shape')
        if np.any(weights.sum(axis=1) != denominator) or np.any(denominator > (1 << 28)):
            raise ValueError('Exact integer-limb accumulator bound exceeded')
        # Every product and every partial sum is an integer of magnitude below
        #2**52, so summation order and fused multiply-add cannot change it.
        parts = weights.astype(np.float64) @ self.limbs
        if not np.isfinite(parts).all() or not np.equal(parts, np.trunc(parts)).all():
            raise AssertionError('Integer limb accumulation ceased to be exact')
        result = np.full(len(denominator), np.nan, np.float64)
        for row in np.flatnonzero(denominator):
            total = 0
            for limb in reversed(parts[row]):
                total = (total << 24) + int(limb)
            result[row] = float(Fraction(total, self.denominator)) / int(denominator[row])
        return result


def statistic_samples(values, row_family, family_counts, mask=None, chunk=128):
    values = np.asarray(values, np.float64)
    row_family = np.asarray(row_family, np.int64)
    if values.ndim != 1 or row_family.shape != values.shape:
        raise ValueError('One value and original family index per query required')
    if mask is None:
        mask = np.ones(len(values), bool)
    mask = np.asarray(mask, bool)
    if mask.shape != values.shape:
        raise ValueError('Cohort mask must retain the original query order')
    values, group = values[mask], row_family[mask]
    count = len(family_counts)
    result = {key: np.full(count, np.nan, np.float64) for key in STATISTICS}
    if not len(values):
        return result
    finite = np.isfinite(values)
    defined = ~np.isnan(values)
    plus = np.isposinf(values)
    minus = np.isneginf(values)
    ordered = np.flatnonzero(defined)[np.argsort(values[defined], kind='stable')]
    ordered_finite = np.flatnonzero(finite)[np.argsort(values[finite], kind='stable')]
    finite_values = values[finite]
    exact_sum = ExactFamilySum(finite_values)

    def quantile(weights, order, denominator, probability):
        output = np.full(len(weights), np.nan, np.float64)
        if not len(order):
            return output
        cumulative = np.cumsum(weights[:, order], axis=1, dtype=np.int64)
        wanted = np.maximum(1, np.ceil(probability * denominator).astype(np.int64))
        locations = np.argmax(cumulative >= wanted[:, None], axis=1)
        valid = denominator > 0
        output[valid] = values[order[locations[valid]]]
        return output

    for first in range(0, count, chunk):
        last = min(count, first + chunk)
        weights = np.asarray(family_counts[first:last, group], np.int64)
        if np.any(weights < 0):
            raise ValueError('Negative family multiplicity')
        total = weights.sum(axis=1)
        nf = weights[:, finite].sum(axis=1)
        nd = weights[:, defined].sum(axis=1)
        np_ = weights[:, plus].sum(axis=1)
        nm = weights[:, minus].sum(axis=1)
        finite_means = exact_sum.means(weights[:, finite], nf)
        defined_means = finite_means.copy()
        defined_means[np_ > 0] = np.inf
        defined_means[nm > 0] = np.nan
        natural = defined_means.copy()
        natural[(nd != total) | (total == 0)] = np.nan
        result['natural_mean'][first:last] = natural
        result['conditional_defined_mean'][first:last] = defined_means
        result['conditional_finite_mean'][first:last] = finite_means
        with np.errstate(divide='ignore', invalid='ignore'):
            result['finite_fraction_all_queries'][first:last] = nf / total
            result['undefined_fraction_all_queries'][first:last] = (total - nd) / total
            result['positive_infinity_fraction_all_queries'][first:last] = np_ / total
        # Reuse each integer CDF for all six quantiles, min and max.
        if len(ordered):
            cumulative = np.cumsum(weights[:, ordered], axis=1, dtype=np.int64)
            for key, probability in [('minimum', 0.), ('maximum', 1.)] + [('q' + str(p), p) for p in QUANTILES]:
                wanted = np.maximum(1, np.ceil(probability * nd).astype(np.int64))
                locations = np.argmax(cumulative >= wanted[:, None], axis=1)
                answer = values[ordered[locations]].copy()
                answer[nd == 0] = np.nan
                result[key][first:last] = answer
        result['conditional_finite_median'][first:last] = quantile(weights, ordered_finite, nf, .5)
    return result


def scalar(value):
    value = float(value)
    if math.isnan(value):
        return None
    if math.isinf(value):
        return 'positive_infinity' if value > 0 else 'negative_infinity'
    return value


def interval(point, samples, *, supported=True, allow_positive_infinity=False):
    samples = np.asarray(samples, np.float64)
    valid = ~np.isnan(samples) & ~np.isneginf(samples)
    if not allow_positive_infinity:
        valid &= np.isfinite(samples)
    point_valid = not math.isnan(float(point)) and float(point) != -math.inf
    if not allow_positive_infinity:
        point_valid &= math.isfinite(float(point))
    status = 'defined' if supported and point_valid and valid.all() else 'unresolved'
    if not supported:
        status = 'unsupported_cohort'
    def bounds(vector):
        ordered = np.sort(vector)
        return [scalar(ordered[math.ceil(p * len(ordered)) - 1]) for p in (.025, .975)] if len(ordered) else None
    return dict(status=status, point=scalar(point), replicates=len(samples),
                invalid_resamples=int((~valid).sum()), positive_infinite_resamples=int(np.isposinf(samples).sum()),
                descriptive95=bounds(samples) if status == 'defined' else None,
                conditional_valid_only95=bounds(samples[valid]) if supported and status != 'defined' else None,
                positive_infinity_in_population=allow_positive_infinity, promotion_claim=False)


def expanded_oracle(values):
    """Independent direct expansion/sort reference for fixture-sized samples."""
    values = np.asarray(values, np.float64)
    defined = values[~np.isnan(values)]
    finite = values[np.isfinite(values)]
    order = np.sort(defined)
    def mean(v):
        if not len(v) or np.isneginf(v).any():
            return np.nan
        if np.isposinf(v).any():
            return np.inf
        return math.fsum(v.tolist()) / len(v)
    result = dict(natural_mean=mean(values) if len(defined) == len(values) else np.nan,
                  conditional_defined_mean=mean(defined), conditional_finite_mean=mean(finite),
                  minimum=float(order[0]) if len(order) else np.nan,
                  maximum=float(order[-1]) if len(order) else np.nan,
                  conditional_finite_median=float(np.sort(finite)[math.ceil(.5 * len(finite)) - 1]) if len(finite) else np.nan,
                  finite_fraction_all_queries=len(finite) / len(values) if len(values) else np.nan,
                  undefined_fraction_all_queries=(len(values) - len(defined)) / len(values) if len(values) else np.nan,
                  positive_infinity_fraction_all_queries=int(np.isposinf(values).sum()) / len(values) if len(values) else np.nan)
    result.update({'q' + str(p): float(order[math.ceil(p * len(order)) - 1]) if len(order) else np.nan for p in QUANTILES})
    return result
