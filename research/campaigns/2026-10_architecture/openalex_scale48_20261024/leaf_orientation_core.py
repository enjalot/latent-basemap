"""Discrete interface alignment without changing tile membership or leaf scale."""
import numpy as np
from .adaptive_reference_core import recall

ARMS = ['one_sweep', 'two_sweeps']
GAIN_TOLERANCE_PER_POINT = 1e-12


def reflect(points, lower, upper, orientation):
    assert orientation in (0, 1, 2, 3)
    result = np.asarray(points, np.float64).copy()
    for axis in range(2):
        if orientation & (1 << axis):
            result[:, axis] = (lower[axis]+upper[axis])-result[:, axis]
    # Reject an unrepresentable boundary reflection; never clip or repack.
    if not np.all((result >= lower) & (result < upper)):
        return None
    return result


def select(before, source, labels, lower, upper):
    before = np.asarray(before, np.float64)
    source = np.asarray(source, np.int32)
    labels = np.asarray(labels, np.int32)
    assert before.ndim == 2 and before.shape[1] == 2 and len(before) >= 16
    assert source.shape == (len(before), 15) and labels.shape == (len(before),)
    assert np.isfinite(before).all() and (source >= -1).all() and (source < len(before)).all()
    assert not (source == np.arange(len(before))[:, None]).any()
    assert np.all((before >= lower[labels]) & (before < upper[labels]))
    leaves = np.unique(labels); candidates = {}; rejections = []; internal = {}
    for label in leaves:
        rows = np.flatnonzero(labels == label)
        assert len(rows) >= 16
        mapping = np.full(len(before), -1, np.int32); mapping[rows] = np.arange(len(rows))
        targets = np.full((len(rows), 15), -1, np.int32)
        good = source[rows] >= 0
        targets[good] = mapping[source[rows][good]]
        baseline = recall(before[rows], targets)
        internal[int(label)] = baseline
        candidates[int(label)] = {0: before[rows].copy()}
        for orientation in [1, 2, 3]:
            value = reflect(before[rows], lower[label], upper[label], orientation)
            reason = None
            if value is None:
                reason = 'half_open_boundary'
            elif not np.array_equal(recall(value, targets), baseline):
                reason = 'within_leaf_source_recall_changed_by_floating_point_ties'
            if reason:
                rejections.append(dict(leaf=int(label), orientation=orientation, reason=reason))
            else:
                candidates[int(label)][orientation] = value
    coordinates = before.copy(); baseline = recall(before, source); score = baseline.copy()
    states = {int(label): 0 for label in leaves}; snapshots = {}; history = []
    for sweep in range(2):
        order = leaves if sweep == 0 else leaves[::-1]
        for label in order:
            label = int(label); rows = np.flatnonzero(labels == label)
            initial_state = states[label]; best_state = initial_state
            current_total = best_total = float(score.sum()); best_scores = score.copy()
            tested = []
            for orientation, value in sorted(candidates[label].items()):
                if orientation == initial_state:
                    tested.append(dict(orientation=orientation, score_sum=current_total))
                    continue
                coordinates[rows] = value
                trial = recall(coordinates, source); total = float(trial.sum())
                tested.append(dict(orientation=orientation, score_sum=total))
                if total > best_total+len(before)*GAIN_TOLERANCE_PER_POINT:
                    best_total = total; best_state = orientation; best_scores = trial
            coordinates[rows] = candidates[label][best_state]
            states[label] = best_state; score = best_scores
            assert best_total >= current_total
            history.append(dict(sweep=sweep+1, leaf=label, before=initial_state, after=best_state,
                score_sum_before=current_total, score_sum_after=best_total, candidates=tested))
        arm = ARMS[sweep]
        snapshots[arm] = dict(coordinates=coordinates.copy(), scores=score.copy(), states=states.copy())
    assert np.all((coordinates >= lower[labels]) & (coordinates < upper[labels]))
    return dict(baseline_scores=baseline, arms=snapshots, history=history,
                candidate_rejections=rejections, within_leaf_source_recall_preserved=True)
