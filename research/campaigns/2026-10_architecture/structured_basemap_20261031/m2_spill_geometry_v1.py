"""Frozen M2 R3 two-stage scalar arithmetic and bounded memberships."""
import math
import numpy as np
from numba import njit


@njit(cache=False, fastmath=False, parallel=False)
def center_norms(books):
    norms = np.zeros((2, 16, 16), np.float64)
    for stage in range(2):
        for a in range(16):
            for b in range(16):
                total = 0.
                for j in range(16):
                    delta = np.float64(books[stage, a, j]) - np.float64(books[stage, b, j])
                    square = delta * delta
                    total = total + square
                norms[stage, a, b] = math.sqrt(total)
    return norms


@njit(cache=False, fastmath=False, parallel=False)
def primary(h, books, norms):
    owners = np.empty(len(h), np.int16)
    gamma = np.full(len(h), np.inf, np.float64)
    for row in range(len(h)):
        residual = np.empty(16, np.float64)
        for j in range(16):
            residual[j] = np.float64(h[row, j])
            if not math.isfinite(residual[j]):
                raise ValueError('Nonfinite standardized feature')
        owner = 0
        for stage in range(2):
            costs = np.empty(16, np.float64)
            best = np.inf
            chosen = 0
            for c in range(16):
                total = 0.
                for j in range(16):
                    delta = residual[j] - np.float64(books[stage, c, j])
                    square = delta * delta
                    total = total + square
                if not math.isfinite(total):
                    raise ValueError('Nonfinite primary cost')
                costs[c] = total
                if total < best:
                    best = total
                    chosen = c
            for c in range(16):
                if norms[stage, c, chosen] > 0:
                    gap = (costs[c] - best) / (2 * norms[stage, c, chosen])
                    if not math.isfinite(gap) or gap < 0:
                        raise ValueError('Invalid normalized primary margin')
                    gamma[row] = min(gamma[row], gap)
            owner = 16 * owner + chosen
            for j in range(16):
                residual[j] = residual[j] - np.float64(books[stage, chosen, j])
        owners[row] = owner
    return owners, gamma


@njit(cache=False, fastmath=False, parallel=False)
def scores(h, books, norms, raw_owner):
    """All256 scores, ordered FP64 operations; no code-sum reconstruction."""
    first = np.empty(16, np.float64)
    second = np.empty((16, 16), np.float64)
    residuals = np.empty((16, 16, 16), np.float64)
    for a in range(16):
        residual = np.empty(16, np.float64)
        total = 0.
        for j in range(16):
            delta = np.float64(h[j]) - np.float64(books[0, a, j])
            residual[j] = delta
            square = delta * delta
            total = total + square
        first[a] = total
        for b in range(16):
            total = 0.
            for j in range(16):
                delta = residual[j] - np.float64(books[1, b, j])
                residuals[a, b, j] = delta
                square = delta * delta
                total = total + square
            second[a, b] = total
    actual_a, actual_b = raw_owner // 16, raw_owner % 16
    primary_norm = second[actual_a, actual_b]
    values = np.empty((3, 256), np.float64)
    for a in range(16):
        first_delta = 0.
        for other in range(16):
            if norms[0, a, other] > 0:
                value = (first[a] - first[other]) / (2 * norms[0, a, other])
                first_delta = max(first_delta, value)
        for b in range(16):
            delta = first_delta
            for other in range(16):
                if norms[1, b, other] > 0:
                    value = (second[a, b] - second[a, other]) / (2 * norms[1, b, other])
                    delta = max(delta, value)
            dot = 0.
            for j in range(16):
                product = residuals[actual_a, actual_b, j] * residuals[a, b, j]
                dot = dot + product
            penalty = 0. if primary_norm == 0 else (dot * dot) / primary_norm
            p = 16 * a + b
            values[0, p] = delta
            values[1, p] = second[a, b] + penalty
            values[2, p] = second[a, b]
            for kind in range(3):
                if not math.isfinite(values[kind, p]) or values[kind, p] < 0:
                    raise ValueError('Nonfinite or invalid auxiliary score')
    return values


@njit(cache=False, fastmath=False, parallel=False)
def auxiliaries(h, books, norms, owner, gamma, active, enabled, tau):
    aux = np.full((len(h), 3), -1, np.int16)
    chosen_score = np.full((len(h), 3), np.nan, np.float64)
    runner_gap = np.full((len(h), 3), np.nan, np.float64)
    for row in range(len(h)):
        if not enabled or gamma[row] > tau:
            continue
        values = scores(h[row], books, norms, int(owner[row]))
        for kind in range(3):
            best = np.inf
            second = np.inf
            selected = -1
            for p in range(256):
                if not active[p] or p == owner[row]:
                    continue
                value = values[kind, p]
                if value < best:
                    second = best
                    best = value
                    selected = p
                elif value < second:
                    second = value
            if selected >= 0:
                aux[row, kind] = selected
                chosen_score[row, kind] = best
                runner_gap[row, kind] = second - best
    return aux, chosen_score, runner_gap


def threshold(gamma):
    finite = np.sort(gamma[np.isfinite(gamma)], kind='stable')
    values, counts = np.unique(finite, return_counts=True)
    cumulative = np.cumsum(counts)
    permitted = np.flatnonzero(cumulative <= len(gamma) // 4)
    if not len(permitted):
        return dict(enabled=False, tau=None, activated_training_rows=0,
                    finite_training_rows=len(finite), allowance=len(gamma) // 4)
    last = permitted[-1]
    return dict(enabled=True, tau=float(values[last]),
                activated_training_rows=int(cumulative[last]),
                finite_training_rows=len(finite), allowance=len(gamma) // 4)


@njit(cache=False, fastmath=False, parallel=False)
def expanded_edges(a, b, weight, membership):
    # Every set has at most two distinct eligible IDs. Original edges are lexicographic.
    edges = np.empty(2 * len(a), np.int32)
    views = np.empty(2 * len(a), np.int16)
    cdf = np.empty(2 * len(a), np.float64)
    count = 0
    total = 0.
    for edge in range(len(a)):
        common = np.empty(2, np.int16)
        n = 0
        for left in range(2):
            p = membership[a[edge], left]
            if p < 0:
                continue
            if p == membership[b[edge], 0] or p == membership[b[edge], 1]:
                common[n] = p
                n += 1
        if n == 2 and common[0] > common[1]:
            common[0], common[1] = common[1], common[0]
        if n:
            divided = np.float64(weight[edge]) / n
            for j in range(n):
                total = total + divided
                edges[count] = edge
                views[count] = common[j]
                cdf[count] = total
                count += 1
    return edges[:count].copy(), views[:count].copy(), cdf[:count].copy()


def postings(membership):
    rows, slots = np.nonzero(membership >= 0)
    views = membership[rows, slots]
    order = np.lexsort((rows, views))
    rows, slots, views = rows[order], slots[order], views[order]
    counts = np.bincount(views, minlength=256)
    offsets = np.r_[0, np.cumsum(counts)].astype(np.int64)
    inverse = np.full(membership.shape, -1, np.int64)
    inverse[rows, slots] = np.arange(len(rows)) - np.repeat(offsets[:-1], counts)
    return rows.astype(np.int32), offsets, inverse
