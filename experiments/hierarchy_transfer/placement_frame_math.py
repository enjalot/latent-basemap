"""Scale by rigid-frame factorial; delivery coordinates share one final frame."""
import numpy as np
from assembly_math import transform, qualify_transform
from common import H
from wide_context_math import artifact_bytes

CELLS = ['raw', 'scale_only', 'rigid_only', 'full']
NEW = ['scale_only', 'rigid_only']
EFFECTS = ['scale_without_rigid', 'scale_with_rigid', 'rigid_without_scale',
           'rigid_with_scale', 'scale_by_rigid_interaction']
BUDGETS = [15, 250, 2000, 16000]


def frames(parameters, arm):
    s = float(parameters['scale'])
    r = np.asarray(parameters['rotation'], np.float64)
    t = np.asarray(parameters['offset'], np.float64)
    identity = {'scale': 1., 'rotation': np.eye(len(t)).tolist(), 'offset': np.zeros(len(t)).tolist()}
    if arm == 'raw':
        return identity, parameters
    if arm == 'full':
        return parameters, identity
    if arm == 'scale_only':
        return {**identity, 'scale': s}, {**parameters, 'scale': 1.}
    assert arm == 'rigid_only'
    return {**parameters, 'scale': 1.}, {**identity, 'scale': s, 'offset': ((1-s)*t).tolist()}


def columns():
    return [{'contrast': e, 'space': space, 'budget': b}
            for space, bs in [('global', BUDGETS), ('exclusive_fine', [15, 250])]
            for e in EFFECTS for b in bs]


def effects(scores):
    a, b, c, d = [scores[k] for k in CELLS]
    return [b-a, d-c, c-a, d-b, (d-c)-(b-a)]


def deltas(global_scores, fine_scores):
    return np.concatenate(effects(global_scores)+effects(fine_scores), axis=1)


def fixture():
    rng = np.random.default_rng(202610183101)
    geometry_checks = 0
    for d in [2, 3]:
        points = rng.normal(size=(41, d))
        rotation, _ = np.linalg.qr(rng.normal(size=(d, d)))
        for scale in [.08, .3, 1., 2.5]:
            parameters = {'scale': scale, 'rotation': rotation.tolist(), 'offset': rng.normal(size=d).tolist()}
            final = transform(points, parameters)
            for arm in CELLS:
                before, after = frames(parameters, arm)
                middle = transform(points, before)
                observed = transform(middle, after)
                np.testing.assert_allclose(observed, final, atol=2e-12, rtol=0)
                qualify_transform(points, before, observed=middle)
                qualify_transform(middle, after, observed=observed)
                geometry_checks += 1
    g = {c: rng.random((17, 4)) for c in CELLS}
    f = {c: rng.random((17, 2)) for c in CELLS}
    result = deltas(g, f)
    coefficients = [[-1, 1, 0, 0], [0, 0, -1, 1], [-1, 0, 1, 0],
                    [0, -1, 0, 1], [1, -1, -1, 1]]
    for j, col in enumerate(columns()):
        table, bs = (g, BUDGETS) if col['space'] == 'global' else (f, [15, 250])
        weights = coefficients[EFFECTS.index(col['contrast'])]
        expected = [sum(w*float(table[c][i, bs.index(col['budget'])]) for c, w in zip(CELLS, weights)) for i in range(17)]
        np.testing.assert_allclose(result[:, j], expected, atol=1e-14, rtol=0)
    assert result.shape == (17, 30) and len({tuple(c.items()) for c in columns()}) == 30
    return {'status': 'passed', 'composed_geometry_cases': geometry_checks,
            'independent_scalar_contrast_values': result.size,
            'scope': 'Frame composition and factorial arithmetic only; actual insertion witnesses required at runtime.'}


def bytes_guard():
    amount = artifact_bytes([H/'placement-frame-evaluation-v1', H/'placement-frame-report-v1'])
    assert amount < 1.5*2**30, 'frame factorial1.5GiB incremental cap'
    return amount
