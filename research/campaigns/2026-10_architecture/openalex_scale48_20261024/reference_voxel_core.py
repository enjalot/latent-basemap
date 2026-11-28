"""A fixed PCA plane of an independently fitted three-dimensional chart."""
import numpy as np


def pca_plane(points):
    points = np.asarray(points, np.float64)
    assert points.ndim == 2 and points.shape[1] == 3 and len(points) >= 3
    assert np.isfinite(points).all()
    center = points.mean(axis=0); centered = points-center
    covariance_sum = centered.T@centered
    values, vectors = np.linalg.eigh(covariance_sum)
    order = np.argsort(-values, kind='stable'); values = values[order]; vectors = vectors[:, order]
    assert values.min() >= -1e-12*max(float(np.trace(covariance_sum)), 1.)
    values = np.maximum(values, 0.)
    basis = vectors[:, :2].copy()
    for column in range(2):
        pivot = int(np.argmax(np.abs(basis[:, column])))
        if basis[pivot, column] < 0: basis[:, column] *= -1
    np.testing.assert_allclose(basis.T@basis, np.eye(2), rtol=0, atol=1e-12)
    plane = (centered@basis).astype(np.float32)
    assert plane.shape == (len(points), 2) and np.isfinite(plane).all()
    total = float(values.sum())
    return plane, dict(center=center.tolist(), basis=basis.tolist(), covariance_eigenvalues=values.tolist(),
        retained_variance_fraction=float(values[:2].sum()/total) if total > 0 else None,
        tied_eigenvalues=bool(np.any(np.abs(np.diff(values)) <= 1e-12*max(total, 1e-300))),
        axis_sign_convention='Largest absolute component positive; first component wins an exact pivot tie.',
        coordinate_dtype='float32', plane_selected_without_queries_or_quality_outcomes=True)
