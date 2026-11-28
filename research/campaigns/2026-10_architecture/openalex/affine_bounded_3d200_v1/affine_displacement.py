"""Regularized local displacement with a control-variation bound on its linear term.

This is an MLS-inspired adaptation. Source-cosine weights and finite source
neighbors differ from spatial inverse-distance MLS and from LAMP Procrustes.
"""
import numpy as np


def affine_displacement(direct, positions, movements, neighbors, similarity, ridge, cap_factor=2.):
    direct = np.asarray(direct)
    positions = np.asarray(positions, dtype=np.float64)
    movements = np.asarray(movements, dtype=np.float64)
    neighbors = np.asarray(neighbors)
    similarity = np.asarray(similarity, dtype=np.float64)
    if (direct.ndim != 2 or direct.shape[1] != 3 or direct.dtype != np.float32
        or positions.ndim != 2 or positions.shape[1] != 3 or movements.shape != positions.shape
        or neighbors.shape != similarity.shape or neighbors.shape != (len(direct), 30)
        or not np.issubdtype(neighbors.dtype, np.integer)
        or not np.isfinite(ridge) or ridge < 0):
        raise ValueError('Invalid affine-displacement input')
    if len(direct) == 0 or neighbors.min() < 0 or neighbors.max() >= len(positions):
        raise ValueError('Invalid control indices')
    if cap_factor is not None and (not np.isfinite(cap_factor) or cap_factor<=0):
        raise ValueError('Invalid linear correction bound')
    p, delta = positions[neighbors], movements[neighbors]
    if not all(np.isfinite(a).all() for a in [direct, p, delta, similarity]):
        raise ValueError('Nonfinite selected geometry')
    weights = np.exp((similarity-similarity.max(axis=1, keepdims=True))/.05)
    weights /= weights.sum(axis=1, keepdims=True)
    # Relative origins reduce cancellation and make identical controls exactly
    # degenerate. They do not change the centered least-squares objective.
    p0, delta0 = p[:, 0].copy(), delta[:, 0].copy()
    p -= p0[:, None]; delta -= delta0[:, None]
    pmean = np.einsum('nk,nkd->nd', weights, p)
    dmean = np.einsum('nk,nkd->nd', weights, delta)
    p -= pmean[:, None]; delta -= dmean[:, None]
    covariance = np.einsum('nk,nki,nkj->nij', weights, p, p)
    cross = np.einsum('nk,nki,nkj->nij', weights, p, delta)
    variance = np.trace(covariance, axis1=1, axis2=2)/3
    regularized = covariance+ridge*variance[:, None, None]*np.eye(3)
    coefficient = np.zeros_like(cross)
    nondegenerate = variance > 0
    coefficient[nondegenerate] = np.linalg.solve(regularized[nondegenerate], cross[nondegenerate])
    linear = np.einsum('ni,nij->nj', direct.astype(np.float64)-p0-pmean, coefficient)
    linear_before = np.linalg.norm(linear, axis=1)
    dispersion = np.sqrt(np.einsum('nk,nkd,nkd->n', weights, delta, delta))
    limit = np.full(len(dispersion), np.inf) if cap_factor is None else cap_factor*dispersion
    multiplier = np.ones(len(linear))
    if cap_factor is not None:
        np.divide(limit, linear_before, out=multiplier, where=linear_before>0)
        multiplier = np.minimum(multiplier, 1.)
        linear *= multiplier[:, None]
    translation = delta0+dmean
    displacement = translation+linear
    points = (direct.astype(np.float64)+displacement).astype(np.float32)
    zero = np.all(displacement == 0, axis=1)
    points[zero] = direct[zero]
    if not np.isfinite(points).all() or not np.isfinite(coefficient).all():
        raise ValueError('Nonfinite affine solution')
    return points, {'zero_geometry_rows': int(np.sum(~nondegenerate)),
        'linear_norm': np.linalg.norm(linear, axis=1),
        'linear_norm_before':linear_before, 'cap_limit':limit, 'cap_active':multiplier<1,
        'movement_dispersion':dispersion,
        'translation_norm': np.linalg.norm(translation, axis=1),
        'displacement_norm': np.linalg.norm(displacement, axis=1)}


def scalar_lstsq(direct, positions, movements, neighbors, similarity, ridge, cap_factor=2.):
    """Independent weighted augmented-design least-squares oracle."""
    result = []
    for v, ids, sim in zip(direct, neighbors, similarity):
        p, delta = positions[ids].astype(np.float64), movements[ids].astype(np.float64)
        w = np.array([np.exp((float(s)-float(max(sim)))/.05) for s in sim])
        w /= sum(w)
        p0, d0 = p[0].copy(), delta[0].copy()
        relative, changes = p-p0, delta-d0
        center = np.array([sum(w[i]*relative[i, j] for i in range(30)) for j in range(3)])
        dcenter = np.array([sum(w[i]*changes[i, j] for i in range(30)) for j in range(3)])
        x, y = relative-center, changes-dcenter
        variance = sum(w[i]*float(x[i]@x[i]) for i in range(30))/3
        if variance == 0:
            predicted = d0+dcenter
        else:
            design = np.vstack([np.sqrt(w)[:, None]*x, np.sqrt(ridge*variance)*np.eye(3)])
            response = np.vstack([np.sqrt(w)[:, None]*y, np.zeros((3, 3))])
            linear = np.linalg.lstsq(design, response, rcond=None)[0]
            correction = (v.astype(np.float64)-p0-center)@linear
            radius = np.sqrt(sum(w[i]*float(y[i]@y[i]) for i in range(30)))
            length = np.linalg.norm(correction)
            if cap_factor is not None and length>cap_factor*radius:
                correction *= cap_factor*radius/length
            predicted = d0+dcenter+correction
        result.append(v.astype(np.float64)+predicted)
    return np.asarray(result, dtype=np.float32)
