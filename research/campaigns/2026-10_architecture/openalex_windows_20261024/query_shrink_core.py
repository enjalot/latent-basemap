"""Fixed shrinkage and cell projection of independently computed displacements."""
import numpy as np


def shrink(initial, optimized, alpha):
    assert 0 <= alpha <= 1
    return initial+alpha*(optimized-initial)


def project_ball(value, center, radius):
    delta = value-center
    squared = np.zeros(len(delta), np.float64)
    for column in range(delta.shape[1]): squared += delta[:,column]*delta[:,column]
    length = np.sqrt(squared)
    factor = np.minimum(1., radius/np.maximum(length, 1e-300))
    return center+factor[:,None]*delta
