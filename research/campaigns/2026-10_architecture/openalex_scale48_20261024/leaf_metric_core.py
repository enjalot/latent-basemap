"""Finite anisotropic chart metrics with leaf and whole-root safeguards."""
import numpy as np
from .adaptive_reference_core import recall

ARMS = ['axis_metric', 'oriented_metric']
EXPONENTS = [-.5, .5, -1., 1., -2., 2.]
CANDIDATES = [dict(id=0, exponent=0., angle=0)] + [
    dict(id=1+2*i+j, exponent=e, angle=angle)
    for i, e in enumerate(EXPONENTS) for j, angle in enumerate([0, 45])]
GAIN_TOLERANCE_PER_POINT = 1e-12


def deform(points, lower, upper, candidate):
    points = np.asarray(points, np.float64)
    if candidate['id'] == 0:
        return points.copy(), dict(scale=1., matrix=np.eye(2).tolist())
    ratio = 2.**candidate['exponent']; a = np.sqrt(ratio); b = 1/a
    if candidate['angle'] == 0:
        matrix = np.diag([a, b])
    else:
        assert candidate['angle'] == 45
        matrix = .5*np.array([[a+b, a-b], [a-b, a+b]])
    center = (lower+upper)/2
    delta = (points-center)@matrix.T
    maximum = np.max(np.abs(delta), axis=0)
    scale = min(1., float(np.min(.98*(upper-lower)/2/np.maximum(maximum, 1e-300))))
    value = center+scale*delta
    assert 0 < scale <= 1 and np.isfinite(value).all()
    assert np.all((value >= lower) & (value < upper))
    return value, dict(scale=scale, matrix=(scale*matrix).tolist())


def select(before, source, labels, lower, upper):
    before = np.asarray(before, np.float64); source = np.asarray(source, np.int32)
    labels = np.asarray(labels, np.int32); n = len(before)
    assert before.shape == (n, 2) and source.shape == (n, 15) and labels.shape == (n,)
    assert (source >= -1).all() and (source < n).all() and np.isfinite(before).all()
    assert not (source == np.arange(n)[:, None]).any()
    assert np.all((before >= lower[labels]) & (before < upper[labels]))
    baseline = recall(before, source)
    coordinates = {arm: before.copy() for arm in ARMS}
    states = {arm: {} for arm in ARMS}; history = []
    for label in np.unique(labels):
        label = int(label); rows = np.flatnonzero(labels == label); assert len(rows) >= 16
        mapping = np.full(n, -1, np.int32); mapping[rows] = np.arange(len(rows))
        target = np.full((len(rows), 15), -1, np.int32); valid = source[rows] >= 0
        target[valid] = mapping[source[rows][valid]]
        original = recall(before[rows], target); initial_total = float(original.sum())
        best = {arm: dict(id=0, total=initial_total, coordinates=before[rows].copy()) for arm in ARMS}
        candidates = []
        for candidate in CANDIDATES:
            value, transform = deform(before[rows], lower[label], upper[label], candidate)
            score = original if candidate['id'] == 0 else recall(value, target)
            total = float(score.sum())
            candidates.append(dict(candidate, source_recall_sum=total, **transform))
            for arm in ARMS:
                if arm == 'axis_metric' and candidate['angle'] != 0: continue
                if total > best[arm]['total']+len(rows)*GAIN_TOLERANCE_PER_POINT:
                    best[arm] = dict(id=candidate['id'], total=total, coordinates=value)
        assert best['oriented_metric']['total'] >= best['axis_metric']['total'] >= initial_total
        for arm in ARMS:
            states[arm][label] = best[arm]['id']; coordinates[arm][rows] = best[arm]['coordinates']
        history.append(dict(leaf=label, population=len(rows), baseline_score_sum=initial_total,
            candidates=candidates, proposed={arm: dict(candidate_id=best[arm]['id'], score_sum=best[arm]['total']) for arm in ARMS}))
    arms = {}; guards = []; rejections = []; initial_root_total = float(baseline.sum())
    for arm in ARMS:
        scores = recall(coordinates[arm], source); proposed = float(scores.sum())
        accept = proposed > initial_root_total+n*GAIN_TOLERANCE_PER_POINT
        guards.append(dict(arm=arm, before=initial_root_total, proposed=proposed, accepted=accept))
        if not accept:
            coordinates[arm] = before.copy(); scores = baseline.copy()
            states[arm] = {label: 0 for label in states[arm]}
            rejections.append(dict(arm=arm, reason='whole_root_gain_not_positive'))
        assert scores.sum() >= initial_root_total
        arms[arm] = dict(coordinates=coordinates[arm], scores=scores, states=states[arm])
    return dict(baseline_scores=baseline, arms=arms, history=history, root_guards=guards,
                candidate_rejections=rejections, within_leaf_source_recall_nondecreasing=True)
