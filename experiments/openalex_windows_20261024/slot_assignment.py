"""Small linear-assignment proposals accepted by the exact quadratic objective."""
from .slot_swap import edge_weight, objective, topology
from numba import njit
import numpy as np


@njit(cache=True)
def matrix(members, slots, perm, source, inptr, incoming, bptr, bids, weights):
    result = np.zeros((len(members), len(slots)))
    for i, point in enumerate(members):
        for j, slot in enumerate(slots):
            total = 0.
            for neighbor in source[point]:
                if neighbor >= 0:
                    total += edge_weight(bptr, bids, weights, slot, perm[neighbor])
            for k in range(inptr[point], inptr[point+1]):
                neighbor = incoming[k]
                total += edge_weight(bptr, bids, weights, perm[neighbor], slot)
            result[i, j] = total
    return result


@njit(cache=True)
def proposal_gain(members, newslots, perm, source, inptr, incoming, bptr, bids, weights, mark, affected, stamp):
    length = 0
    for point in members:
        if mark[point] != stamp:
            mark[point] = stamp
            affected[length] = point
            length += 1
        for k in range(inptr[point], inptr[point+1]):
            other = incoming[k]
            if mark[other] != stamp:
                mark[other] = stamp
                affected[length] = other
                length += 1
    before = 0.
    for i in range(length):
        src = affected[i]
        for dst in source[src]:
            if dst >= 0:
                before += edge_weight(bptr, bids, weights, perm[src], perm[dst])
    previous = perm[members].copy()
    perm[members] = newslots
    after = 0.
    for i in range(length):
        src = affected[i]
        for dst in source[src]:
            if dst >= 0:
                after += edge_weight(bptr, bids, weights, perm[src], perm[dst])
    perm[members] = previous
    return after-before


def optimize(source, inptr, incoming, bptr, bids, weights, candidates, appearances, seed, semantic):
    from scipy.optimize import linear_sum_assignment
    rng = np.random.default_rng(seed)
    n = len(source)
    width = min(32, n)
    perm, inverse = np.arange(n), np.arange(n)
    mark, affected = np.zeros(n, np.int64), np.empty(n, np.int32)
    original = objective(perm, source, bptr, bids, weights)
    count = int(np.ceil(n*appearances/width))
    accepted = plateau = unchanged = 0
    gain_sum = 0.
    changed_per_move = []
    for step in range(count):
        center = int(rng.integers(n))
        selected = [center]
        if semantic:
            near = source[center]
            near = near[near >= 0]
            for point in rng.permutation(near)[:width//2-1]:
                if int(point) not in selected:
                    selected.append(int(point))
        local = inverse[candidates[perm[center]]]
        for point in rng.permutation(local):
            if int(point) not in selected:
                selected.append(int(point))
                if len(selected) == width:
                    break
        assert len(selected) == width
        members = np.asarray(selected, np.int32)
        slots = perm[members].copy()
        cost = matrix(members, slots, perm, source, inptr, incoming, bptr, bids, weights)
        rows, assignment = linear_sum_assignment(cost, maximize=True)
        np.testing.assert_array_equal(rows, np.arange(width))
        if np.array_equal(assignment, rows):
            unchanged += 1
            continue
        proposal = slots[assignment]
        delta = proposal_gain(members, proposal, perm, source, inptr, incoming, bptr, bids, weights, mark, affected, step+1)
        if delta > 1e-10 or (abs(delta) <= 1e-10 and rng.random() < .05):
            perm[members] = proposal
            inverse[proposal] = members
            accepted += int(delta > 1e-10)
            plateau += int(abs(delta) <= 1e-10)
            gain_sum += delta
            changed_per_move.append(int((assignment != rows).sum()))
    final = objective(perm, source, bptr, bids, weights)
    assert final >= original-1e-8 and abs(final-original-gain_sum) < 1e-5
    np.testing.assert_array_equal(np.sort(perm), np.arange(n))
    np.testing.assert_array_equal(inverse[perm], np.arange(n))
    detail = dict(block_size=width, proposals=count, expected_appearances_per_point=appearances,
        positive_moves=accepted, plateau_moves=plateau, identity_assignments=unchanged,
        changed_points_per_accepted_move_quantiles=np.quantile(changed_per_move, [0, .5, 1]).tolist() if changed_per_move else [])
    return perm, original, final, detail


def qualify():
    from .common import ROOT, Path, bind, write, now
    from scipy.sparse import csr_matrix
    rng = np.random.default_rng(20261024)
    errors, matrix_errors = [], []
    for tied in (False, True):
        n = 64
        points = np.zeros((n, 2)) if tied else rng.normal(size=(n, 2))
        source = np.stack([rng.choice(np.delete(np.arange(n), i), 15, replace=False) for i in range(n)]).astype(np.int32)
        source[rng.random(source.shape) < .1] = -1
        bp, bi, bw, ip, ii, candidates, _ = topology(points, source)
        dense = csr_matrix((bw, bi, bp), shape=(n, n)).toarray()
        a = np.zeros((n, n))
        for row in range(n):
            for neighbor in source[row]:
                if neighbor >= 0:
                    a[row, neighbor] = 1
        perm = rng.permutation(n)
        mark, affected = np.zeros(n, np.int64), np.empty(n, np.int32)
        def score(p):
            return float((a*dense[p[:, None], p[None, :]]).sum())
        for step in range(250):
            members = rng.choice(n, 32, replace=False).astype(np.int32)
            slots = perm[members]
            if step == 0:
                actual = matrix(members, slots, perm, source, ip, ii, bp, bi, bw)
                expected = np.empty_like(actual)
                for i, node in enumerate(members):
                    for j, slot in enumerate(slots):
                        expected[i, j] = sum(a[node, k]*dense[slot, perm[k]]+a[k, node]*dense[perm[k], slot] for k in range(n))
                matrix_errors.append(float(abs(actual-expected).max()))
            proposed = slots[rng.permutation(len(slots))]
            new = perm.copy(); new[members] = proposed
            unchanged = perm.copy()
            gain = proposal_gain(members, proposed, perm, source, ip, ii, bp, bi, bw, mark, affected, step+1)
            errors.append(abs(gain-(score(new)-score(perm))))
            np.testing.assert_array_equal(perm, unchanged)
        for semantic in (False, True):
            result, before, after, detail = optimize(source, ip, ii, bp, bi, bw, candidates, 16, 42, semantic)
            assert after >= before and abs(after-score(result)) < 1e-10
    assert max(errors) < 1e-9 and max(matrix_errors) < 1e-10
    write(ROOT/'reports/round23-assignment-qualification-v1.json', dict(status='passed',
        full_dense_500_compound_gain_max_error=max(errors), independent_dense_linear_matrix_max_error=max(matrix_errors),
        tied_and_untied_objectives=True, permutation_inverse_exact=True, accepted_objective_nondecreasing=True,
        source=bind(Path(__file__)), inherited_topology=bind(Path(__file__).with_name('slot_swap.py')),
        registration=bind(ROOT/'registrations/round23-v1.json'), completed_utc=now()))
    print('BLOCK ASSIGNMENT QUALIFIED', max(errors), flush=True)


if __name__ == '__main__':
    qualify()
