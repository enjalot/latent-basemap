"""Fixed confidence attenuation and its dose/allocation controls."""
import math
import numpy as np
from common import H

OLD, NQ = 262144, 2048
ARMS = ['confidence_gated', 'training_mean', 'within_route_shuffled']
PAIRS = [('confidence_gated', 'local_fraction0.5'), ('confidence_gated', 'flat413_long'),
         ('confidence_gated', 'training_mean'), ('confidence_gated', 'within_route_shuffled'),
         ('training_mean', 'local_fraction0.5'), ('training_mean', 'flat413_long')]


def vote(owner, neighbors):
    labels = np.asarray(owner)[np.asarray(neighbors)[:, :15]]
    counts = np.column_stack([np.sum(labels == w, axis=1) for w in range(16)])
    return counts.argmax(1).astype(np.uint8), counts.max(1)/15


def gate(confidence):
    return .5*np.maximum(0., 2*np.asarray(confidence, np.float64)-1)


def shuffle(weights, route, nref, dimension, seed):
    result = np.empty_like(weights)
    blocks = [(0, OLD, 0), (OLD, nref, 1), (nref, nref+NQ, 2)]
    for start, end, block in blocks:
        for owner in range(16):
            ids = np.flatnonzero(route[start:end] == owner)+start
            rng = np.random.default_rng(seed+dimension*100000+block*100+owner)
            result[ids] = weights[rng.permutation(ids)]
            np.testing.assert_array_equal(np.sort(result[ids]), np.sort(weights[ids]))
    return result


def compose(parent, raw, route, transforms, weights):
    weights = np.broadcast_to(np.asarray(weights, np.float64), (len(parent),))
    assert np.all((weights >= 0) & (weights <= .5))
    result = np.empty(parent.shape, np.float32)
    for owner, transform in enumerate(transforms):
        ids = np.flatnonzero(route == owner)
        aligned = (transform['scale']*np.asarray(raw[ids], np.float64)@
                   np.asarray(transform['rotation'])+np.asarray(transform['offset']))
        alpha = weights[ids, None]
        result[ids] = (1-alpha)*np.asarray(parent[ids], np.float64)+alpha*aligned
    assert np.isfinite(result).all()
    return result


def columns(budgets):
    return [dict(candidate=candidate, control=control, budget=budget, space='static_global')
            for candidate, control in PAIRS for budget in budgets]


def inputs(a, kind, name, d):
    case = f'{name}-{d}d'
    if kind == 'main':
        nref = OLD; source = H/'large-source-search-v1'/name
        nearest = a.array(source, 'nearest-support.i32.npy')
        parent = a.array(H/'large-evaluation-v1'/case, 'flat263-long-projected.f32.npy')
        local = H/'backbone-hierarchy-evaluation-v1'/case
        controls = H/'backbone-static-blend-evaluation-v1'/case
        truth_root = H/'source-search-v1'/name
    else:
        assert kind == 'wide'; nref = 1048576; source = H/'wide-source-v2'/name
        nearest = a.array(source, 'large-nearest.i32.npy')
        parent = a.array(H/'wide-evaluation-v2'/case, 'large_flat263long-projected.f32.npy')
        local = H/'hierarchy-wide-extension-evaluation-v2'/case/'fine263long'
        controls = H/'backbone-wide-blend-evaluation-v1'/case
        truth_root = source
    raw = a.array(local, 'per-view-raw.f32.npy'); route = a.array(local, 'route.u8.npy')
    owner = a.array(H/'backbone-hierarchy-parents-v1'/case/'parent263_local100', 'owner.i16.npy')
    train_nn = a.array(H/'scale-profiles-v1'/name, 'neighbors.i32.npy')
    fits = a.receipt(H/'backbone-hierarchy-maps-v1'/case/'parent263_local100')
    transforms = [v['alignment'] for v in fits['fits']]
    assert parent.shape == raw.shape == (nref+NQ, d)
    assert len(owner) == OLD and len(train_nn) == OLD and len(nearest) == nref+NQ
    routed, confidence = vote(owner, nearest)
    np.testing.assert_array_equal(routed, route)
    _, train_confidence = vote(owner, train_nn)
    training_mean = math.fsum(gate(train_confidence))/OLD
    truth = tuple(a.array(truth_root, f) for f in
                  ['truth-indptr.i64.npy', 'truth-indices.i32.npy', 'truth-weights.f64.npy'])
    scores = {label: a.array(controls, label+'-recall.f64.npy')
              for label in ['flat413_long', 'local_fraction0.5']}
    return dict(nref=nref, parent=parent, raw=raw, route=route, owner=owner, nearest=nearest,
                train_nn=train_nn, transforms=transforms, confidence=confidence,
                training_mean=training_mean, truth=truth, controls=controls, scores=scores)


def fixtures():
    owner = np.arange(32, dtype=np.int16) % 16
    nn = np.tile(np.arange(15), (4, 1)); nn[1] = 1; nn[2, :8] = 7; nn[3] = 0
    routes, confidence = vote(owner, nn)
    assert routes.tolist() == [0, 1, 7, 0]
    np.testing.assert_array_equal(confidence, [1/15, 1, 8/15, 1])
    np.testing.assert_allclose(gate([0, .5, .75, 1]), [0, 0, .25, .5], atol=0, rtol=0)
    parent = np.array([[1., 2.], [3., 4.]], np.float32)
    raw = np.array([[2., 3.], [4., 5.]], np.float32)
    transforms = [dict(scale=2., rotation=np.eye(2).tolist(), offset=[1., -1.])]
    route = np.zeros(2, np.uint8)
    np.testing.assert_array_equal(compose(parent, raw, route, transforms, [0, .5]), [[1, 2], [6, 6.5]])
    return dict(status='passed', gate_endpoint_and_vote_ties=True, variable_composition_scalar_fixture=True)
