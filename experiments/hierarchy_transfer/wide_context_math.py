"""Sparse-view credit and fixed-truth overlap for the density transfer."""
import numpy as np
from common import read, sha
from context_budget_math import decomposition, witness, fixture as base_fixture
from context_budget_decomposition import local_truth
from score_math import map_recall, audit

OLD, NREF, NQ = 262144, 1048576, 2048


def bound(root, filename, receipt=None, mmap=False):
    receipt = read(root/'complete.json') if receipt is None else receipt
    assert sha(root/filename) == receipt['files'][filename]
    return np.load(root/filename, mmap_mode='r' if mmap else None)


def artifact_bytes(roots):
    seen, total = set(), 0
    for root in roots:
        for p in root.rglob('*'):
            if p.is_file():
                s = p.stat(); key = (s.st_dev, s.st_ino)
                if key not in seen:
                    total += s.st_blocks*512
                    seen.add(key)
    return total


def sparse_scores(points, queries, truth, budgets, workers=2, witness_count=8):
    if not len(points):
        assert len(truth[1]) == len(truth[2]) == 0 and np.all(truth[0] == 0)
        return np.zeros((len(queries), len(budgets))), {'empty_view': True, 'all_truth_missed': True}
    effective = [min(b, len(points)) for b in budgets]
    values, ties = map_recall(points, queries, *truth, workers=workers, budgets=effective)
    checked = audit(points, queries, *truth, values, count=min(witness_count, len(queries)), budgets=effective)
    return values, {'requested_budgets': budgets, 'effective_budgets': effective, 'ties': ties,
                    'full_distance_witnesses': checked, 'denominator': 'global source15, including omitted truth'}


def coverage(truth):
    ip, _, mass = truth
    return np.asarray([float(mass[ip[q]:ip[q+1]].sum()/15) for q in range(len(ip)-1)])


def overlap(left, right):
    lp, li, lw = left
    rp, ri, rw = right
    assert len(lp) == len(rp)
    values = []
    for q in range(len(lp)-1):
        old = dict(zip(li[lp[q]:lp[q+1]].tolist(), lw[lp[q]:lp[q+1]].tolist()))
        value = sum(min(old.get(int(i), 0.), float(w)) for i, w in zip(ri[rp[q]:rp[q+1]], rw[rp[q]:rp[q+1]]))/15
        values.append(value)
    result = np.asarray(values)
    assert np.all(result >= 0) and np.all(result <= 1+2e-13)
    return result


def fixture():
    base = base_fixture()
    records = []
    for d in [2, 3]:
        points = np.zeros((4, d)); points[:, 0] = [0, 1, 1, 3]
        queries = np.zeros((2, d)); queries[1, 0] = 1
        truth = (np.array([0, 3, 6]), np.tile([0, 1, 3], 2), np.tile([1., .5, 1.], 2))
        budgets = [1, 3, 7, 20]
        result = decomposition(points, queries, *truth, 2, budgets, workers=1)
        check = witness(points, queries, *truth, 2, budgets, result[:4], count=2)
        expected, direct = sparse_scores(points, queries, truth, budgets, workers=1, witness_count=2)
        np.testing.assert_array_equal(result[0], expected)
        np.testing.assert_allclose(result[0][:, 2:], 2.5/15, rtol=0, atol=2e-13)
        np.testing.assert_array_equal(result[3][:, 2:], np.full((2, 2), .5))
        all_extra = decomposition(points, queries, *truth, 0, budgets, workers=1)
        assert np.all(all_extra[1] == 0) and np.all(all_extra[3] == 1)
        no_truth = (np.zeros(3, np.int64), np.empty(0, np.int32), np.empty(0))
        empty = decomposition(np.empty((0, d)), queries, *no_truth, 0, budgets, workers=1)
        assert all(np.all(v == 0) for v in empty[:4])
        witness(np.empty((0, d)), queries, *no_truth, 0, budgets, empty[:4])
        sparse, _ = sparse_scores(np.empty((0, d)), queries, no_truth, budgets, workers=1)
        assert np.all(sparse == 0)
        mapped = local_truth(np.array([2, 7, 11]), np.array([0]),
                             (np.array([0, 4]), np.array([1, 2, 7, 11]), np.array([1., 2., 3., 4.])), nref=12)
        np.testing.assert_array_equal(mapped[1], [0, 1, 2])
        np.testing.assert_array_equal(mapped[2], [2., 3., 4.])
        records.append({'dimension': d, 'sparse_budget_does_not_change_global_denominator': True,
                        'no_primary_and_empty_view_passed': True, 'general_reference_ID_remapping_exact': True,
                        'scalar_witness': check, 'score_math_agreement': direct})
    left = (np.array([0, 3]), np.array([1, 2, 4]), np.array([1., .5, .5]))
    right = (np.array([0, 3]), np.array([2, 4, 9]), np.array([.25, 1., 1.]))
    np.testing.assert_array_equal(overlap(left, right), [.75/15])
    return {'status': 'passed', 'original_dense_fixtures': base, 'sparse_fixtures': records,
            'partial_tie_mass_overlap_exact': True}
