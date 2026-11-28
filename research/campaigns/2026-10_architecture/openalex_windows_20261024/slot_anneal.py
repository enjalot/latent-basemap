"""Temperature-assisted coordinate-slot search, retaining the best sampled state."""
from .common import *
from .slot_swap import gain, objective, topology, optimize as greedy
from numba import njit
import numpy as np


@njit(cache=True)
def optimize(source, inptr, incoming, bptr, bids, bweights, candidates, proposals, seed, temperature):
    np.random.seed(seed)
    n = len(source)
    perm, inverse = np.arange(n), np.arange(n)
    original = objective(perm, source, bptr, bids, bweights)
    current, best = original, original
    best_perm = perm.copy()
    positive = negative = zero = 0
    for step in range(proposals):
        a = np.random.randint(n)
        if np.random.random() < .8:
            neighbor = source[a, np.random.randint(source.shape[1])]
            if neighbor < 0:
                continue
            b = inverse[candidates[perm[neighbor], np.random.randint(candidates.shape[1])]]
        else:
            b = inverse[candidates[perm[a], np.random.randint(candidates.shape[1])]]
        if a == b:
            continue
        change = gain(a, b, perm, source, inptr, incoming, bptr, bids, bweights)
        accepted = change > 1e-10
        if abs(change) < 1e-10:
            accepted = np.random.random() < .05
        elif change < -1e-10 and temperature > 0 and step < .75*proposals:
            t = temperature*(1-step/(.75*proposals))**2
            accepted = np.random.random() < np.exp(change/max(t, 1e-300))
        if accepted:
            pa, pb = perm[a], perm[b]
            perm[a], perm[b] = pb, pa
            inverse[pa], inverse[pb] = b, a
            current += change
            positive += int(change > 1e-10)
            negative += int(change < -1e-10)
            zero += int(abs(change) < 1e-10)
        if (step+1) % n == 0 and current >= best-1e-10:
            best, best_perm = current, perm.copy()
    final = objective(perm, source, bptr, bids, bweights)
    assert abs(final-current) < 1e-5
    if current >= best-1e-10:
        best, best_perm = current, perm.copy()
    retained = objective(best_perm, source, bptr, bids, bweights)
    assert abs(retained-best) < 1e-5 and retained >= original-1e-8
    return best_perm, original, retained, final, positive, negative, zero


def qualify():
    rng = np.random.default_rng(41)
    records = []
    for dimension in (2, 3):
        n = 48
        z = rng.normal(size=(n, dimension))
        z[4] = z[3]
        source = np.stack([rng.choice(np.delete(np.arange(n), i), 12, replace=False) for i in range(n)]).astype(np.int32)
        source[::7, -3:] = -1
        bp, bi, bw, ip, ii, candidates, _ = topology(z, source)
        baseline = greedy(source, ip, ii, bp, bi, bw, candidates, 6000, 42, True)
        zero = optimize(source, ip, ii, bp, bi, bw, candidates, 6000, 42, 0.)
        np.testing.assert_array_equal(baseline[0], zero[0])
        assert abs(baseline[2]-zero[2]) < 1e-10
        for temperature in (.25, .75):
            p, before, after, last, pos, neg, flat = optimize(source, ip, ii, bp, bi, bw, candidates, 6000, 42, temperature)
            np.testing.assert_array_equal(np.sort(p), np.arange(n))
            assert after >= before and after >= last-1e-8
            from scipy.sparse import csr_matrix
            dense = csr_matrix((bw, bi, bp), shape=(n, n)).toarray()
            scalar = sum(dense[p[i], p[j]] for i in range(n) for j in source[i] if j >= 0)
            assert abs(after-scalar) < 1e-10
            assert neg > 0
            records.append(dict(dimension=dimension, temperature=temperature, before=before, retained=after,
                final_before_restore=last, positive=pos, negative=neg, plateau=flat))
    write(ROOT/'reports/round16-anneal-qualification-v1.json', dict(status='passed', cases=records,
        zero_temperature_matches_qualified_greedy_permutation=True, dense_retained_objective_replayed=True,
        original_state_retained_as_lower_bound=True, negative_moves_exercised=True,
        source=bind(Path(__file__)), registration=bind(ROOT/'registrations/round16-v1.json'), completed_utc=now()))
    print('SLOT ANNEALING QUALIFIED', flush=True)


if __name__ == '__main__':
    qualify()
