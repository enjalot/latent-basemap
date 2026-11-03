"""Finite, source-checked convex steps within one immutable leaf."""
import numpy as np
from .adaptive_reference_core import recall

ALPHAS = [.125, .25, .5, 1.]
DOSES = [100, 250]


def blend(before, after, alpha):
    assert before.shape == after.shape and 0 <= alpha <= 1
    if alpha == 0:
        return before.copy()
    if alpha == 1:
        return after.copy()
    return (1-alpha)*before + alpha*after


def select(before, proposals, targets, lower, upper):
    assert set(proposals) == set(DOSES)
    assert before.ndim == 2 and before.shape[1] == 2 and len(before) >= 16
    assert targets.shape == (len(before), 15)
    for value in [before, *proposals.values()]:
        assert value.shape == before.shape and np.isfinite(value).all()
        assert np.all((value >= lower) & (value < upper))
    baseline = recall(before, targets)
    start = dict(alpha=0., updates=0, score_sum=float(baseline.sum()))
    selections = {name: dict(start) for name in ['endpoint_guard', 'convex_guard']}
    coordinates = {name: before.copy() for name in selections}
    scores = {name: baseline.copy() for name in selections}
    candidates = []
    # Baseline wins exact ties; thereafter smaller step and then fewer updates.
    for alpha in ALPHAS:
        for dose in DOSES:
            value = blend(before, proposals[dose], alpha)
            assert np.all((value >= lower) & (value < upper))
            measured = recall(value, targets); total = float(measured.sum())
            record = dict(alpha=alpha, updates=dose, score_sum=total)
            candidates.append(record)
            for name in selections:
                if name == 'endpoint_guard' and alpha != 1:
                    continue
                if total > selections[name]['score_sum']:
                    selections[name] = dict(record)
                    coordinates[name] = value.copy(); scores[name] = measured.copy()
    assert selections['convex_guard']['score_sum'] >= selections['endpoint_guard']['score_sum'] >= start['score_sum']
    return dict(coordinates=coordinates, scores=scores, selections=selections,
                baseline_scores=baseline, candidates=candidates)
