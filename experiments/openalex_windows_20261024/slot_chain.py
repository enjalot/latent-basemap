"""Exact compound identity exchanges inspired by routing ejection chains."""
from .common import *
from .slot_swap import edge_weight, objective, topology, gain
from numba import njit
import numpy as np


@njit(cache=True)
def moved_position(node, move, size, perm):
    for i in range(size):
        if node == move[i]:
            return perm[move[(i+1) % size]]
    return perm[node]


@njit(cache=True)
def contains(move, size, node):
    for i in range(size):
        if move[i] == node:
            return True
    return False


@njit(cache=True)
def cycle_gain(move, size, perm, source, inptr, incoming, bptr, bids, bweights):
    change = 0.
    # Every edge with moved source is handled once here.
    for i in range(size):
        src = move[i]
        ps = moved_position(src, move, size, perm)
        for dst in source[src]:
            if dst < 0:
                continue
            change += edge_weight(bptr, bids, bweights, ps, moved_position(dst, move, size, perm))
            change -= edge_weight(bptr, bids, bweights, perm[src], perm[dst])
    # Remaining affected edges have an unmoved source and a moved destination.
    for i in range(size):
        dst = move[i]
        pd = moved_position(dst, move, size, perm)
        for ix in range(inptr[dst], inptr[dst+1]):
            src = incoming[ix]
            if contains(move, size, src):
                continue
            change += edge_weight(bptr, bids, bweights, perm[src], pd)
            change -= edge_weight(bptr, bids, bweights, perm[src], perm[dst])
    return change


@njit(cache=True)
def optimize(source, inptr, incoming, bptr, bids, bweights, candidates, evaluations, seed, depth):
    np.random.seed(seed)
    n = len(source)
    perm, inverse = np.arange(n), np.arange(n)
    move, best = np.empty(4, np.int64), np.empty(4, np.int64)
    before = objective(perm, source, bptr, bids, bweights)
    used, attempts, accepted, plateau = 0, 0, np.zeros(5, np.int64), 0
    accumulated = 0.
    while used < evaluations and attempts < evaluations*8:
        attempts += 1
        move[0] = np.random.randint(n)
        best_delta, best_size = -np.inf, 0
        for size in range(2, depth+1):
            previous = move[size-2]
            selected = -1
            for _ in range(8):
                if np.random.random() < .8:
                    neighbor = source[previous, np.random.randint(source.shape[1])]
                    if neighbor < 0:
                        continue
                    slot = candidates[perm[neighbor], np.random.randint(candidates.shape[1])]
                else:
                    slot = candidates[perm[previous], np.random.randint(candidates.shape[1])]
                node = inverse[slot]
                if not contains(move, size-1, node):
                    selected = node
                    break
            if selected < 0:
                break
            move[size-1] = selected
            delta = cycle_gain(move, size, perm, source, inptr, incoming, bptr, bids, bweights)
            used += 1
            if delta > best_delta+1e-10:
                best_delta, best_size = delta, size
                best[:size] = move[:size]
            if used >= evaluations:
                break
        if best_size and (best_delta > 1e-10 or (abs(best_delta) < 1e-10 and np.random.random() < .05)):
            first = perm[best[0]]
            for i in range(best_size-1):
                perm[best[i]] = perm[best[i+1]]
                inverse[perm[best[i]]] = best[i]
            perm[best[best_size-1]] = first
            inverse[first] = best[best_size-1]
            accumulated += best_delta
            if best_delta > 1e-10:
                accepted[best_size] += 1
            else:
                plateau += 1
    after = objective(perm, source, bptr, bids, bweights)
    assert after >= before-1e-8 and abs(after-before-accumulated) < 1e-5
    for i in range(n):
        assert inverse[perm[i]] == i
    return perm, before, after, accepted, plateau, used, attempts


def qualify():
    from scipy.sparse import csr_matrix
    rng = np.random.default_rng(31)
    errors = []
    examples = []
    for dimension in (2, 3):
        n = 56
        z = rng.normal(size=(n, dimension))
        # Duplicated slots exercise fractional boundary ties, also in 3D.
        z[:20] = z[0]
        source = np.stack([rng.choice(np.delete(np.arange(n), i), 12, replace=False) for i in range(n)]).astype(np.int32)
        source[::7, :3] = -1
        bp, bi, bw, ip, ii, candidates, tied = topology(z, source)
        dense = csr_matrix((bw, bi, bp), shape=(n, n)).toarray()
        a = np.zeros((n, n))
        for i in range(n):
            a[i, source[i][source[i] >= 0]] = 1
        def full(p):
            return float((a*dense[p[:, None], p[None, :]]).sum())
        perm = rng.permutation(n)
        for size in (2, 3, 4):
            for _ in range(100):
                move = rng.choice(n, size, replace=False)
                q = perm.copy()
                q[move] = perm[np.roll(move, -1)]
                predicted = cycle_gain(move, size, perm, source, ip, ii, bp, bi, bw)
                errors.append(abs(predicted-(full(q)-full(perm))))
                if size == 2:
                    assert abs(predicted-gain(move[0], move[1], perm, source, ip, ii, bp, bi, bw)) < 1e-10
        for depth in (2, 4):
            p, before, after, accepted, zero, used, attempts = optimize(source, ip, ii, bp, bi, bw, candidates, 10000, 42, depth)
            assert abs(after-full(p)) < 1e-9 and after >= before and used == 10000
            np.testing.assert_array_equal(np.sort(p), np.arange(n))
            examples.append(dict(dimension=dimension, depth=depth, before=before, after=after,
                accepted_by_cycle_size=accepted.tolist(), plateau_moves=int(zero), gain_evaluations=int(used)))
    assert max(errors) < 1e-9
    write(ROOT/'reports/round10-chain-qualification-v1.json', dict(status='passed',
        full_dense_gain_max_error=max(errors), fixtures=examples, two_point_gain_matches_qualified_core=True,
        monotone_objective_and_permutation_bijection=True, fractional_ties_and_missing_source_edges=True,
        source=bind(Path(__file__)), registration=bind(ROOT/'registrations/round10-v1.json'), completed_utc=now()))
    print('COMPOUND EXCHANGES QUALIFIED', max(errors), flush=True)


if __name__ == '__main__':
    qualify()
