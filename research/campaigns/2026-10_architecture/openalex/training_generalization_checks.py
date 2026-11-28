"""Independent geometry witnesses for the training/unseen query diagnostic."""
import numpy as np
from score_validation import map_recall
from validation_truth import boundary_members


def map_witnesses(reference, queries, offsets, ids, mass, values, budgets, k=15):
    reference = np.asarray(reference, dtype=np.float64)
    fractional = np.flatnonzero(np.any(abs(values * k - np.rint(values * k)) > 1e-10, axis=1))
    selected = sorted(set([i for i in [0, 1, 271, 511, 512, 513, 783, 1023]
        if i < len(queries)] + fractional[:4].tolist()))
    for i in selected:
        distances = np.linalg.norm(reference - np.asarray(queries[i], dtype=np.float64), axis=1)
        ordered = np.sort(distances)
        a, b = int(offsets[i]), int(offsets[i + 1])
        for column, budget in enumerate(budgets):
            radius = ordered[budget - 1]
            eps = 8 * np.finfo(np.float64).eps * max(1, radius)
            inside = distances <= radius - eps
            tied = (distances > radius - eps) & (distances <= radius + eps)
            inclusion = inside[ids[a:b]].astype(float) + tied[ids[a:b]] * (budget - inside.sum()) / tied.sum()
            np.testing.assert_allclose(values[i, column], np.dot(mass[a:b], inclusion) / k,
                atol=1e-14, rtol=0)
    return {'status': 'passed', 'query_indices': selected, 'budgets': budgets,
        'reference_count': len(reference), 'fractional_cases': fractional[:4].tolist()}


def qualifications():
    ids, mass, radius = boundary_members(np.array([1., .9, .9, .1]), k=2)
    np.testing.assert_array_equal(ids, [0, 1, 2])
    np.testing.assert_array_equal(mass, [1., .5, .5])
    references = np.array([[0.], [0.], [1.], [2.], [3.], [4.]])
    queries = np.array([[0.], [1.]])
    offsets = np.array([0, 2, 4], dtype=np.uint64)
    ids = np.array([0, 5, 1, 2], dtype=np.uint32)
    mass = np.ones(4)
    values, _ = map_recall(references, queries, offsets, ids, mass, 2, [1, 3, 5])
    map_witnesses(references, queries, offsets, ids, mass, values, [1, 3, 5], 2)
    np.testing.assert_allclose(values[0, 0], .25, atol=0, rtol=0)
    return {'status': 'passed', 'source_boundary_ties': 'passed',
        'map_ties_and_disjoint_query_roles': 'passed'}
