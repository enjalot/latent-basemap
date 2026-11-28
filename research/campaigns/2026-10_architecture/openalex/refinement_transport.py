"""Interpolate training-anchor movements while retaining the original map.

This is a local translation interpolation, not LAMP's affine Procrustes fit.
The same independent pointwise rule applies to reference and query rows.
"""
import numpy as np


def transport(direct, anchor_displacements, nearest, similarity, radius=None, multiplier=None):
    direct = np.asarray(direct)
    moves = np.asarray(anchor_displacements, dtype=np.float64)
    nearest = np.asarray(nearest)
    similarity = np.asarray(similarity, dtype=np.float64)
    if (direct.ndim != 2 or direct.dtype != np.float32 or moves.ndim != 2
        or moves.shape[1] != direct.shape[1] or nearest.shape != similarity.shape
        or nearest.shape != (len(direct), 30) or not np.issubdtype(nearest.dtype, np.integer)):
        raise ValueError('Invalid transport shapes/dtypes')
    if nearest.min() < 0 or nearest.max() >= len(moves):
        raise ValueError('Invalid anchor index')
    if not all(np.isfinite(a).all() for a in [direct, moves, similarity]):
        raise ValueError('Nonfinite transport input')
    weights = np.exp((similarity-similarity.max(axis=1, keepdims=True))/.05)
    weights /= weights.sum(axis=1, keepdims=True)
    shift = np.einsum('ij,ijk->ik', weights, moves[nearest])
    norm = np.linalg.norm(shift, axis=1)
    fraction = np.ones(len(direct), dtype=np.float64)
    if multiplier is not None:
        radius = np.asarray(radius, dtype=np.float64)
        if radius.shape != (len(direct),) or not np.isfinite(radius).all() or np.any(radius < 0):
            raise ValueError('Invalid fixed native radius')
        if not np.isfinite(multiplier) or multiplier <= 0:
            raise ValueError('Invalid displacement cap')
        np.divide(multiplier*radius, norm, out=fraction, where=norm > 0)
        fraction = np.minimum(fraction, 1.)
    points = (direct.astype(np.float64)+fraction[:, None]*shift).astype(np.float32)
    # Retain all original float bits, including signed zeros, at zero movement.
    points[norm == 0] = direct[norm == 0]
    if not np.isfinite(points).all():
        raise ValueError('Nonfinite transported coordinates')
    return points, fraction
