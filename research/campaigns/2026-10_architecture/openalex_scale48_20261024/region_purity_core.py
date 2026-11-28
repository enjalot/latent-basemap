"""Fractional-tie region agreement and certified source-boundary reduction.

The codebooks are descriptive source-space labels. Agreement ratios are
unfolded: a ratio above one is not automatically an improvement.
"""
from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree


VOCABULARIES = (256, 1024)
BUDGET_LABELS = ('B15', 'B250', 'B2000', 'fraction_0.1pct')


def budgets(n):
    return np.minimum(n, [15, 250, 2000, int(np.floor(n * .001 + .5))]).astype(np.int64)


def agreement(distances, labels, query_labels, requests):
    """Dense oracle: expected label agreement under uniform cutoff ties."""
    d = np.asarray(distances, np.float64)
    labels = np.asarray(labels)
    q = np.asarray(query_labels)
    assert d.ndim == 1 and labels.shape == (len(d), len(q))
    assert np.isfinite(d).all() and (d >= 0).all()
    result = np.empty((len(requests), len(q)), np.float64)
    for j, request in enumerate(requests):
        k = min(int(request), len(d))
        if k == 0:
            result[j] = np.nan
            continue
        cutoff = np.partition(d, k-1)[k-1]
        inside = d < cutoff
        tied = d == cutoff
        fraction = (k-int(inside.sum())) / int(tied.sum())
        matches = labels == q
        result[j] = (matches[inside].sum(0) + fraction * matches[tied].sum(0)) / k
    return result


def squared_distances(query, rows):
    """Component-order FP64 oracle, shared by source boundary witnesses."""
    difference = np.asarray(rows, np.float64) - np.asarray(query, np.float64)
    return np.einsum('ij,ij->i', difference, difference, dtype=np.float64)


def roundoff_bound(dimension, maximum_squared_norm):
    # A conservative gamma_D bound for separate row norms and the dot product.
    # Inputs have already been normalized in FP32, then promoted unchanged.
    return 64 * np.finfo(np.float64).eps * (dimension+1) * max(1., maximum_squared_norm)


class BoundaryAccumulator:
    """Reduce a complete distance pass around a provisional kth cutoff.

    Distances safely below the interval contribute counts directly. Every row
    inside the conservative numerical-error interval is recomputed from FP64
    components. The true kth value is then found among those boundary values;
    ties are aggregated, so even a very large duplicate group is bounded.
    """
    def __init__(self, cutoff, tolerance, request, query_labels):
        self.cutoff = float(cutoff)
        self.tolerance = float(tolerance)
        self.request = int(request)
        self.query_labels = np.asarray(query_labels)
        self.inside = 0
        self.inside_matches = np.zeros(len(query_labels), np.int64)
        self.boundary = {}
        self.rows_seen = self.recomputed = 0

    def add(self, approximate, labels, rows, query):
        d = np.asarray(approximate, np.float64)
        assert labels.shape == (len(d), len(self.query_labels))
        lower = self.cutoff-self.tolerance
        upper = self.cutoff+self.tolerance
        inside = d < lower
        self.inside += int(inside.sum())
        self.inside_matches += (labels[inside] == self.query_labels).sum(0)
        selected = np.flatnonzero((d >= lower) & (d <= upper))
        if len(selected):
            exact = squared_distances(query, rows[selected])
            assert np.max(np.abs(exact-d[selected])) <= self.tolerance
            matches = labels[selected] == self.query_labels
            values, inverse = np.unique(exact, return_inverse=True)
            counts = np.bincount(inverse)
            sums = np.stack([np.bincount(inverse, weights=matches[:, j], minlength=len(values))
                             for j in range(matches.shape[1])], axis=1).astype(np.int64)
            for value, count, totals in zip(values, counts, sums):
                previous = self.boundary.setdefault(float(value), np.zeros(1+len(self.query_labels), np.int64))
                previous[0] += count
                previous[1:] += totals
            self.recomputed += len(selected)
            # A pathological continuum inside a numerical tolerance should
            # fail explicitly instead of consuming unbounded host memory.
            assert len(self.boundary) <= 100000
        self.rows_seen += len(d)

    def finish(self):
        assert 0 < self.request <= self.rows_seen
        assert self.inside < self.request, (self.inside, self.request)
        remaining = self.request-self.inside
        numerator = self.inside_matches.astype(np.float64)
        for value, counts in sorted(self.boundary.items()):
            if counts[0] >= remaining:
                numerator += counts[1:] * (remaining / counts[0])
                return numerator/self.request, dict(cutoff=value, tied=int(counts[0]),
                    inside=self.request-remaining, component_recomputed=self.recomputed)
            numerator += counts[1:]
            remaining -= int(counts[0])
        raise AssertionError('The complete numerical boundary did not bracket kth distance')


def map_agreement(query, coordinates, labels, query_labels, requests, tree=None):
    """Exact component-distance agreement using a conservative tree candidate ball."""
    xy = np.asarray(coordinates, np.float64)
    query = np.asarray(query, np.float64)
    assert xy.ndim == 2 and np.isfinite(query).all()
    tree = cKDTree(xy) if tree is None else tree
    maximum = min(len(xy), int(max(requests)))
    if maximum == 0:
        return np.full((len(requests), len(query_labels)), np.nan), 0
    distances, positions = tree.query(query, k=maximum, workers=1)
    radius = np.nextafter(float(np.max(distances)), np.inf)
    radius += 1e-12 * max(1., radius, float(np.max(np.abs(query))),
                         float(np.max(np.abs(tree.mins))), float(np.max(np.abs(tree.maxes))))
    candidates = np.asarray(tree.query_ball_point(query, radius, workers=1), np.int64)
    assert len(candidates) >= maximum
    exact = squared_distances(query, xy[candidates])
    return agreement(exact, labels[candidates], query_labels, requests), len(candidates)


def ratio_of_means(map_values, source_values):
    numerator = np.mean(map_values, axis=0)
    denominator = np.mean(source_values, axis=0)
    ratio = np.divide(numerator, denominator, out=np.full_like(numerator, np.nan), where=denominator > 0)
    return numerator, denominator, ratio


def qualify():
    from .common import ROOT, Path, bind, write, now
    rng = np.random.default_rng(831)
    checks = []
    for n, dimension in [(61, 2), (137, 3), (181, 37)]:
        x = rng.normal(size=(n, dimension)).astype(np.float32)
        x /= np.linalg.norm(x, axis=1, keepdims=True)
        x[5:12] = x[0]
        labels = rng.integers(0, 5, (n, 2))
        q = x[0].astype(np.float64)
        qlabels = np.array([1, 3])
        exact = squared_distances(q, x)
        xf = x.astype(np.float64)
        approximate = np.maximum(0., np.sum(xf*xf, axis=1)+np.sum(q*q)-2*xf@q)
        tol = roundoff_bound(dimension, 2.)
        requests = [1, 3, 8, 15, 31, n]
        expected = agreement(exact, labels, qlabels, requests)
        for block in [1, 13, n]:
            result = []
            for request in requests:
                cutoff = np.partition(approximate, request-1)[request-1]
                a = BoundaryAccumulator(cutoff, tol, request, qlabels)
                for start in range(0, n, block):
                    a.add(approximate[start:start+block], labels[start:start+block], xf[start:start+block], q)
                result.append(a.finish()[0])
            np.testing.assert_allclose(result, expected, rtol=0, atol=1e-15)
        if dimension <= 3:
            value, _ = map_agreement(q, xf, labels, qlabels, requests)
            np.testing.assert_allclose(value, expected, rtol=0, atol=1e-15)
            order = rng.permutation(n)
            reverse, _ = map_agreement(q, xf[order], labels[order], qlabels, requests)
            np.testing.assert_array_equal(value, reverse)
        checks.append(dict(n=n, dimension=dimension, component_boundary_and_chunk_replay=True))
    labels = np.array([[1, 0], [0, 1], [1, 1], [0, 0]])
    collapsed = agreement(np.zeros(4), labels, [1, 1], [1, 2, 4])
    np.testing.assert_array_equal(collapsed, np.full((3, 2), .5))
    assert np.isnan(agreement(np.zeros(4), labels, [1, 1], [0])).all()
    numerator, denominator, ratio = ratio_of_means(np.array([[.5, .3], [.5, .7]]), np.array([[.25, 0], [.25, 0]]))
    assert ratio[0] == 2 and np.isnan(ratio[1])
    write(ROOT/'reports/region-purity-core-qualification-v1.json', dict(status='passed', checks=checks,
        collapsed_map_chance_credit=True, zero_budget_undefined=True, zero_source_agreement_undefined=True,
        unfolded_ratio_above_one=True, source=bind(Path(__file__)), completed_utc=now()))


if __name__ == '__main__':
    qualify()
