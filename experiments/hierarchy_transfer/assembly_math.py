"""Qualified frozen similarities and interpolation; no evaluation-fitted geometry."""
import math
import numpy as np


def transform(points, parameters):
    rotation = np.asarray(parameters['rotation'], np.float64)
    scale = float(parameters['scale'])
    offset = np.asarray(parameters['offset'], np.float64)
    assert scale > 0 and np.isfinite(scale)
    np.testing.assert_allclose(rotation.T @ rotation, np.eye(len(rotation)), atol=2e-12, rtol=0)
    return scale * np.asarray(points, np.float64) @ rotation + offset


def qualify_transform(points, parameters, count=32, observed=None):
    """Direct scalar arithmetic, plus similarity distance and rounding bounds."""
    points = np.asarray(points, np.float64)
    positions = np.unique(np.linspace(0, len(points)-1, min(count, len(points))).astype(int))
    chosen = points[positions]
    value = transform(chosen, parameters)
    if observed is not None:
        assert observed.shape == points.shape and np.isfinite(observed).all()
        value = np.asarray(observed, np.float64)[positions]
    scale = float(parameters['scale'])
    rotation = np.asarray(parameters['rotation'], np.float64)
    offset = np.asarray(parameters['offset'], np.float64)
    oracle = np.asarray([[math.fsum(scale*float(row[k])*float(rotation[k, j])
                                    for k in range(len(row)))+float(offset[j])
                          for j in range(len(row))] for row in chosen])
    tol = 2e-12 * max(1., float(np.max(abs(value))))
    error = float(np.max(abs(value-oracle)))
    assert error <= tol
    expected = scale*np.linalg.norm(chosen-np.roll(chosen, 1, axis=0), axis=1)
    distance = np.linalg.norm(value-np.roll(value, 1, axis=0), axis=1)
    pair_error = float(np.max(abs(expected-distance)))
    assert pair_error <= 2*tol
    rounded = value.astype(np.float32).astype(np.float64)
    row_error = np.linalg.norm(rounded-value, axis=1)
    rounded_distance = np.linalg.norm(rounded-np.roll(rounded, 1, axis=0), axis=1)
    rounded_error = abs(rounded_distance-expected)
    bound = row_error+np.roll(row_error, 1)+pair_error+tol
    assert np.all(rounded_error <= bound)
    return {'positions': positions.tolist(), 'scalar_max_error': error,
            'FP64_scaled_distance_max_error': pair_error,
            'FP32_rounding_max_norm': float(row_error.max()),
            'FP32_scaled_distance_max_error': float(rounded_error.max()),
            'rounding_triangle_bound_passed': True}


def blend(left, right, alpha):
    assert 0 <= alpha <= 1 and left.shape == right.shape
    return ((1-alpha)*left.astype(np.float64)+alpha*right.astype(np.float64)).astype(np.float32)


def qualify_blend(left, right, alpha):
    positions = np.unique(np.linspace(0, len(left)-1, min(32, len(left))).astype(int))
    a, b = left[positions], right[positions]
    result = blend(a, b, alpha)
    oracle = np.asarray([[(1-alpha)*float(x)+alpha*float(y) for x, y in zip(row_a, row_b)]
                         for row_a, row_b in zip(a, b)], np.float32)
    np.testing.assert_array_equal(result, oracle)
    exact = (1-alpha)*a.astype(np.float64)+alpha*b.astype(np.float64)
    return {'positions': positions.tolist(), 'scalar_FP32_bit_exact': True,
            'FP32_rounding_max_norm': float(np.linalg.norm(result.astype(np.float64)-exact, axis=1).max())}


def fixture():
    rng = np.random.default_rng(202610182042)
    records = []
    for d in [2, 3]:
        x, y = rng.normal(size=(97, d)), rng.normal(size=(97, d))
        q, _ = np.linalg.qr(rng.normal(size=(d, d)))
        p = {'scale': 2.3, 'rotation': q.tolist(), 'offset': rng.normal(size=d).tolist()}
        records.append({'dimension': d, 'transform': qualify_transform(x, p),
                        'blends': [qualify_blend(x.astype(np.float32), y.astype(np.float32), a)
                                   for a in [0, .25, .5, .75, 1.]]})
        np.testing.assert_array_equal(blend(x.astype(np.float32), y.astype(np.float32), 0), x.astype(np.float32))
        np.testing.assert_array_equal(blend(x.astype(np.float32), y.astype(np.float32), 1), y.astype(np.float32))
    return {'status': 'passed', 'fixtures': records}
