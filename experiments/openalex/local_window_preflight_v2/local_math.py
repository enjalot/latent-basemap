"""Window fit and weighted similarity alignment; no evaluation or file writes."""
import time
import numpy as np
from scipy.linalg import orthogonal_procrustes
import umap


def similarity(source, target, weights):
    source = np.asarray(source, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    weights = np.asarray(weights, dtype=np.float64)
    weights = weights / weights.sum()
    mz, my = weights @ source, weights @ target
    z, y = source - mz, target - my
    covariance = z.T @ (weights[:, None] * y)
    left, singular, right = np.linalg.svd(covariance)
    rotation = left @ right
    denominator = np.sum(weights * np.sum(z*z, axis=1))
    assert denominator > 0
    scale = singular.sum() / denominator
    offset = my - scale * (mz @ rotation)
    aligned = scale * source @ rotation + offset
    np.testing.assert_allclose(rotation.T @ rotation, np.eye(source.shape[1]), atol=2e-12, rtol=0)
    loss = np.sum(weights * np.sum((aligned - target)**2, axis=1))
    baseline = np.sum(weights * np.sum(y*y, axis=1))
    assert loss <= baseline + 1e-10 and np.isfinite(aligned).all() and scale > 0
    return aligned, {'scale': float(scale), 'rotation': rotation.tolist(), 'offset': offset.tolist(),
                     'weighted_squared_error': float(loss), 'constant_fit_squared_error': float(baseline)}


def alignment_fixture():
    rng = np.random.default_rng(2026101813)
    records = {}
    for d in [2, 3]:
        source = rng.normal(size=(107, d))
        q, _ = np.linalg.qr(rng.normal(size=(d, d)))
        target = 2.3 * source @ q + rng.normal(size=d)
        weights = np.exp(rng.normal(size=107))
        output, transform = similarity(source, target, weights)
        np.testing.assert_allclose(output, target, atol=1e-12, rtol=0)
        noisy = target + .2 * rng.normal(size=target.shape)
        output, transform = similarity(source, noisy, weights)
        normalized = weights / weights.sum()
        sz = source - normalized @ source
        sy = noisy - normalized @ noisy
        rotation, trace = orthogonal_procrustes(sz * np.sqrt(normalized)[:, None], sy * np.sqrt(normalized)[:, None])
        scale = trace / np.sum(normalized * np.sum(sz*sz, axis=1))
        oracle = scale * sz @ rotation + normalized @ noisy
        np.testing.assert_allclose(output, oracle, atol=2e-12, rtol=0)
        records[str(d)] = {'known_similarity_and_reflection_recovered': True,
                           'scipy_weighted_oracle_max_error': float(abs(output-oracle).max())}
    return records


def parameters(d, center_id, initialization):
    return dict(n_components=d, n_neighbors=15, metric='cosine', n_epochs=200,
                init=initialization, random_state=center_id, n_jobs=4,
                min_dist=.1, spread=1., learning_rate=1., low_memory=True,
                set_op_mix_ratio=1., local_connectivity=1., repulsion_strength=1.,
                negative_sample_rate=5, unique=False, densmap=False,
                compatibility_layout=False, optimizer='adam', negative_selection_range=200000,
                negative_sample_scale=None, exclude_graph_neighbors=False,
                negative_sample_scale_adaptation_samples=128, verbose=False)


def fit_window(features, native, center, center_id, precomputed):
    d = native.shape[1]
    local = native.astype(np.float64) - native.mean(axis=0, dtype=np.float64)
    initial = (local / abs(local).max() * 10).astype(np.float32)
    tick = time.monotonic()
    model = umap.UMAP(**parameters(d, center_id, initial), precomputed_knn=(np.array(precomputed[0], copy=True), np.array(precomputed[1], copy=True), None))
    fitted = np.asarray(model.fit_transform(features), dtype=np.float32)
    fit_seconds = time.monotonic() - tick
    assert fitted.shape == native.shape and np.isfinite(fitted).all()
    radii = np.linalg.norm(native.astype(np.float64) - center, axis=1)
    bandwidth = float(np.median(radii))
    assert bandwidth > 0
    weights = np.exp(-(radii/bandwidth)**2)
    aligned, transform = similarity(fitted, native, weights)
    return fitted, aligned, transform, model, fit_seconds, bandwidth
