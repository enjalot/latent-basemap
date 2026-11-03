from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent))
from cluster_sample import coupled_order, density_weights


def test_constant_cluster_weights_preserve_exact_uniform_control_and_nesting():
    labels = np.arange(1000) % 3
    order = coupled_order(labels, np.ones(3))
    assert np.array_equal(order, np.arange(1000))
    assert len(np.unique(order)) == len(order)
    assert np.array_equal(order[:200], order[:400][:200])


def test_capped_density_weights_enrich_minor_cluster_without_excluding_majority():
    labels = np.zeros(10000, dtype=np.int32)
    labels[::100] = 1
    counts = np.bincount(labels, minlength=3)
    weights = density_weights(counts)
    assert .5 <= weights[0] < weights[1] <= 4
    assert weights[2] == 0
    selected = coupled_order(labels, weights)[:1000]
    assert np.count_nonzero(labels[selected] == 1) > 10
    assert np.count_nonzero(labels[selected] == 0) > 500
    assert len(np.unique(selected)) == 1000


def test_invalid_sampling_cells_fail():
    with pytest.raises(ValueError):
        density_weights([0, 0])
    with pytest.raises(ValueError):
        coupled_order(np.array([0, 1]), np.array([1, 0]))
