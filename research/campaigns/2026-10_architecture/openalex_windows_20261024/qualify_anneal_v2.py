from .common import *
from .slot_anneal import optimize, topology, greedy
import numpy as np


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
        for temperature in (.25, .75, 2.):
            p, before, after, last, pos, neg, flat = optimize(source, ip, ii, bp, bi, bw, candidates, 6000, 42, temperature)
            np.testing.assert_array_equal(np.sort(p), np.arange(n))
            assert after >= before and after >= last-1e-8
            from scipy.sparse import csr_matrix
            dense = csr_matrix((bw, bi, bp), shape=(n, n)).toarray()
            scalar = sum(dense[p[i], p[j]] for i in range(n) for j in source[i] if j >= 0)
            assert abs(after-scalar) < 1e-10
            if temperature == 2.:
                assert neg > 0
            records.append(dict(dimension=dimension, temperature=temperature, before=before, retained=after,
                final_before_restore=last, positive=pos, negative=neg, plateau=flat))
    write(ROOT/'reports/round16-anneal-qualification-v2.json', dict(status='passed', cases=records,
        zero_temperature_matches_qualified_greedy_permutation=True, dense_retained_objective_replayed=True,
        original_state_retained_as_lower_bound=True, negative_moves_exercised=True,
        source=bind(Path(__file__)), core=bind(Path(__file__).with_name('slot_anneal.py')), registration=bind(ROOT/'registrations/round16-v2.json'), completed_utc=now()))
    print('SLOT ANNEALING QUALIFIED', flush=True)


if __name__ == '__main__':
    qualify()
