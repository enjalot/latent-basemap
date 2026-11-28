import numpy as np

from score_validation import map_recall


def test_complete_coordinate_collision_gets_fractional_budget_credit():
    ref = np.zeros((5, 2))
    result, ties = map_recall(ref, np.zeros((1, 2)), np.array([0, 2]), np.array([0, 4]),
                              np.ones(2), 2, budgets=[2, 3])
    np.testing.assert_allclose(result, [[.4, .6]])
    assert ties[0]['largest_boundary_tie'] == 5


def test_map_tie_and_source_tie_mass_compose_without_overcounting():
    ref = np.array([[0., 0.], [1., 0.], [-1., 0.], [9., 0.]])
    result, _ = map_recall(ref, np.zeros((1, 2)), np.array([0, 3]), np.array([0, 1, 2]),
                           np.array([1., .5, .5]), 2, budgets=[1, 2, 3])
    np.testing.assert_allclose(result, [[.5, .75, 1.]])
