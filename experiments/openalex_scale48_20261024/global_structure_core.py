"""Tie-aware sampled triplet ordering with explicit source-margin sensitivity."""
import numpy as np
from scipy.stats import spearmanr

MARGINS = (0., .0001, .001, .01)


def squared_distances(query, references):
    query, references = np.asarray(query, np.float64), np.asarray(references, np.float64)
    assert query.shape == references.shape[1:]
    result = np.zeros(len(references), np.float64)
    for dim in range(len(query)):
        delta = references[:, dim]-query[dim]
        result += delta*delta
    assert np.isfinite(result).all()
    return result


def sample_pairs(n, queries, pairs, seed):
    assert n >= 2 and queries > 0 and pairs > 0
    rng = np.random.default_rng(np.random.SeedSequence([seed, n]))
    result = rng.integers(0, n, (queries, pairs, 2), dtype=np.int64)
    equal = result[:, :, 0] == result[:, :, 1]
    while equal.any():
        result[:, :, 1][equal] = rng.integers(0, n, int(equal.sum()))
        equal = result[:, :, 0] == result[:, :, 1]
    return result


def score(source, mapped):
    source, mapped = np.asarray(source, np.float64), np.asarray(mapped, np.float64)
    assert source.shape == mapped.shape and source.ndim == 3 and source.shape[2] == 2
    assert np.isfinite(source).all() and np.isfinite(mapped).all() and (source >= 0).all() and (mapped >= 0).all()
    gap = source[:, :, 1]-source[:, :, 0]
    map_gap = mapped[:, :, 1]-mapped[:, :, 0]
    absolute = abs(gap)
    relative = np.divide(absolute, source.sum(axis=2), out=np.zeros_like(gap), where=source.sum(axis=2) > 0)
    credit = np.where(map_gap == 0, .5, (np.sign(gap) == np.sign(map_gap)).astype(np.float64))
    eligible = np.stack([(absolute > 0) & (relative > margin) for margin in MARGINS], axis=2)
    counts = eligible.sum(axis=1)
    mean = np.divide((credit[:, :, None]*eligible).sum(axis=1), counts,
                     out=np.full(counts.shape, np.nan), where=counts > 0)
    weight = absolute.sum(axis=1)
    weighted = np.divide((credit*absolute).sum(axis=1), weight,
                         out=np.full(len(source), np.nan), where=weight > 0)
    correlations = np.full(len(source), np.nan)
    for i in range(len(source)):
        x, y = source[i].ravel(), mapped[i].ravel()
        if np.ptp(x) > 0 and np.ptp(y) > 0:
            correlations[i] = spearmanr(x, y).statistic
    x, y = source.ravel(), mapped.ravel()
    pooled = float(spearmanr(x, y).statistic) if np.ptp(x) > 0 and np.ptp(y) > 0 else None
    return dict(triplet_credit=credit, eligible_counts=counts, per_query=mean,
        gap_weighted_per_query=weighted, pair_distance_spearman_per_query=correlations,
        pooled_pair_distance_spearman=pooled, source_exact_tie_count=int((absolute == 0).sum()),
        map_tie_on_source_strict_count=int(((map_gap == 0) & (absolute > 0)).sum()),
        relative_source_gap_quantiles=np.quantile(relative, [0, .01, .1, .5, .9, .99, 1]).tolist())


def family_summary(values, groups, seed=20261024, draws=2000):
    values = np.asarray(values, np.float64)
    assert values.ndim == 2 and len(values) == len(groups)
    _, inverse = np.unique(groups, return_inverse=True)
    n = int(inverse.max())+1
    valid = np.isfinite(values)
    sums, counts = np.zeros((n, values.shape[1])), np.zeros((n, values.shape[1]))
    np.add.at(sums, inverse, np.where(valid, values, 0))
    np.add.at(counts, inverse, valid)
    mean = np.divide(sums.sum(0), counts.sum(0), out=np.full(values.shape[1], np.nan), where=counts.sum(0) > 0)
    rng = np.random.default_rng(seed); samples = []
    for _ in range(draws):
        selected = rng.integers(0, n, n); den = counts[selected].sum(0)
        samples.append(np.divide(sums[selected].sum(0), den, out=np.full(values.shape[1], np.nan), where=den > 0))
    samples = np.asarray(samples); ci = np.full((2, values.shape[1]), np.nan)
    for j in range(values.shape[1]):
        if np.isfinite(samples[:, j]).all():
            ci[:, j] = np.quantile(samples[:, j], [.025, .975])
    return dict(mean=finite(mean), ci95=finite(ci), eligible_queries=counts.sum(0).astype(int).tolist(),
                query_family_count=n, resamples=draws, seed=seed,
                undefined_bootstrap_draws=(~np.isfinite(samples)).sum(0).tolist())


def finite(value):
    if isinstance(value, np.ndarray):
        return finite(value.tolist())
    if isinstance(value, (list, tuple)):
        return [finite(v) for v in value]
    if isinstance(value, (float, np.floating)):
        return float(value) if np.isfinite(value) else None
    return value


def qualify():
    from .common import ROOT, bind, write, Path, now
    source = np.array([[[1, 2], [1, 3], [2, 2], [0, 1]], [[2, 1], [2, 4], [1, 1], [3, 6]]], np.float64)
    perfect = score(source, source)
    np.testing.assert_array_equal(perfect['per_query'], 1)
    collapsed = score(source, np.zeros_like(source))
    np.testing.assert_array_equal(collapsed['per_query'], .5)
    inverted = score(source, source[:, :, ::-1])
    np.testing.assert_array_equal(inverted['per_query'], 0)
    assert collapsed['source_exact_tie_count'] == 2 and collapsed['map_tie_on_source_strict_count'] == 6
    assert collapsed['pooled_pair_distance_spearman'] is None
    near = np.array([[[1, 1+1e-5], [1, 2]]])
    np.testing.assert_array_equal(score(near, near)['eligible_counts'], [[2, 1, 1, 1]])
    zero = score(np.ones((2, 4, 2)), np.ones((2, 4, 2)))
    assert np.isnan(zero['per_query']).all()
    assert family_summary(zero['per_query'], [1, 2], draws=20)['mean'] == [None]*4
    rng = np.random.default_rng(42); x = rng.normal(size=(51, 17)); q = rng.normal(size=17)
    d = squared_distances(q, x)
    expected = []
    for row in x:
        accumulator = 0.
        for a, b in zip(row, q):
            delta = float(a)-float(b)
            accumulator += delta*delta
        expected.append(accumulator)
    expected = np.asarray(expected)
    np.testing.assert_array_equal(d, expected)
    np.testing.assert_array_equal(d[::-1], squared_distances(q, x[::-1]))
    pairs = sample_pairs(31, 13, 29, 91)
    assert not np.any(pairs[:, :, 0] == pairs[:, :, 1])
    np.testing.assert_array_equal(pairs, sample_pairs(31, 13, 29, 91))
    fixture = family_summary(np.array([[0.], [1.], [.5]]), [7, 7, 9], draws=20)
    assert fixture['mean'] == [.5] and fixture['ci95'] == [[.5], [.5]]
    write(ROOT/'reports/global-structure-core-qualification-v1.json', dict(status='passed',
        perfect_inverted_collapsed_and_source_tie_fixtures=True, strict_margin_masks=True,
        undefined_queries_remain_undefined=True, explicit_component_scalar_and_reorder_replay=True,
        deterministic_distinct_pair_sampling=True, query_family_cluster_bootstrap_fixture=True,
        initial_fixture_correction='Python3.12 sum uses compensated arithmetic and differed by7.11e-15. The oracle now uses the explicitly registered sequential component addition and multiplication, matching the metric definition.',
        source=bind(Path(__file__)), completed_utc=now()))


if __name__ == '__main__':
    qualify()
