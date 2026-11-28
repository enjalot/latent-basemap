import numpy as np

from validation_truth import boundary_members


def test_boundary_ties_share_only_the_remaining_mass():
    scores = np.array([1., .9, .8, .8, .8, .1])
    ids, mass, boundary = boundary_members(scores, k=3)
    np.testing.assert_array_equal(ids, [0, 1, 2, 3, 4])
    np.testing.assert_allclose(mass, [1, 1, 1/3, 1/3, 1/3])
    assert boundary == .8
    assert np.isclose(mass.sum(), 3)


def test_tolerance_does_not_add_extra_total_neighbor_mass():
    ids, mass, _ = boundary_members(np.array([1., .9, .8 + 5e-13, .8, .1]), k=3)
    np.testing.assert_array_equal(ids, [0, 1, 2, 3])
    np.testing.assert_allclose(mass, [1, 1, .5, .5])
