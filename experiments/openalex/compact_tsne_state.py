"""Full-embedding t-SNE state with externally bound immutable affinities.

Only full-embedding optimization is supported. Partial-transform interpolation
grids are deliberately rejected. Reconstructing this format requires the same
affinities and qualified openTSNE runtime specified by the caller's binding.
"""
import os
import pickle
import numpy as np


def capture(embedding, completed, binding):
    assert set(vars(embedding.optimizer)) == {'gains', 'update'}
    assert all(getattr(embedding, name) is None for name in
               ['interp_coeffs', 'box_x_lower_bounds', 'box_y_lower_bounds'])
    assert embedding.gradient_descent_params.get('callbacks') is None
    assert embedding.random_state == 0
    points = np.array(embedding, dtype=np.float64, order='C', copy=True)
    assert points.ndim == 2 and np.isfinite(points).all()
    optimizer = {key: None if value is None else np.array(value, copy=True)
                 for key, value in vars(embedding.optimizer).items()}
    for value in optimizer.values():
        if value is not None:
            assert value.shape == points.shape and value.dtype == np.float64 and np.isfinite(value).all()
    return {'schema': 'external-affinity-full-tsne-v1', 'binding': dict(binding),
        'completed_updates': int(completed), 'coordinates': points,
        'optimizer': optimizer, 'gradient_descent_params': dict(embedding.gradient_descent_params),
        'random_state': 0, 'kl_divergence': embedding.kl_divergence}


def restore(saved, affinities, binding):
    from openTSNE import TSNEEmbedding
    assert saved['schema'] == 'external-affinity-full-tsne-v1' and saved['binding'] == binding
    assert saved['coordinates'].shape[0] == affinities.P.shape[0]
    embedding = TSNEEmbedding(saved['coordinates'], affinities,
        random_state=saved['random_state'], **saved['gradient_descent_params'])
    for name, value in saved['optimizer'].items():
        setattr(embedding.optimizer, name, None if value is None else np.array(value, copy=True))
    embedding.kl_divergence = saved['kl_divergence']
    return embedding


def same(left, right, kl_atol=0.):
    assert left.keys() == right.keys()
    for key in ['schema', 'binding', 'completed_updates', 'gradient_descent_params', 'random_state']:
        assert left[key] == right[key], key
    np.testing.assert_array_equal(left['coordinates'], right['coordinates'])
    assert left['optimizer'].keys() == right['optimizer'].keys()
    for name in left['optimizer']:
        a, b = left['optimizer'][name], right['optimizer'][name]
        if a is None or b is None:
            assert a is b
        else:
            np.testing.assert_array_equal(a, b)
    a, b = left['kl_divergence'], right['kl_divergence']
    if a is None or b is None:
        assert a is b
        return 0.
    # Parallel error reduction may differ while coordinates and optimizer state
    # are bit-identical. This diagnostic scalar is never fed into optimization.
    assert np.isfinite(a) and np.isfinite(b) and abs(a-b) <= kl_atol
    return float(abs(a-b))


def save(path, payload):
    temporary = path.with_suffix('.tmp')
    with temporary.open('wb') as stream:
        pickle.dump(payload, stream, protocol=pickle.HIGHEST_PROTOCOL)
        stream.flush(); os.fsync(stream.fileno())
    temporary.replace(path)
