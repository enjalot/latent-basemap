import numpy as np
import pytest

from experiments.benchmark_20261019.review_score import reconstruct


def test_independent_fractional_membership_and_exclusion():
    recall, coverage = reconstruct([0, 3], [5., 7., 3.], [0, 2, -1], [2, 4, 0], [[1, 4, 100]])
    np.testing.assert_allclose(recall, [[2.5/15, (5+3.5)/15, 12/15]])
    np.testing.assert_allclose(coverage, [12/15])
    with pytest.raises(ValueError, match='mass'):
        reconstruct([0, 1], [14.], [0], [1], [[15]])
