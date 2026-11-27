"""Count scheduled UMAP edge events, without claiming nonzero gradients.

The event clocks are independent of coordinates for the pinned large-map Adam
path. Qualification instruments that actual kernel and compares its clocks and
coordinates with the unchanged kernel, then checks this event-jumping counter.
"""
import numpy as np
import numba


@numba.njit(fastmath=True, parallel=True, cache=True)
def scheduled_events(positive_interval, negative_interval, epochs):
    count = len(positive_interval)
    events = np.zeros((count, 2), dtype=np.int64)
    final_positive = np.empty(count, dtype=np.float64)
    final_negative = np.empty(count, dtype=np.float64)
    for i in numba.prange(count):
        step = positive_interval[i]
        neg_step = negative_interval[i]
        next_positive = step
        next_negative = neg_step
        # There is at most one activation per edge per epoch: step >= 1.
        epoch = int(np.ceil(next_positive))
        while epoch < epochs:
            events[i, 0] += 1
            next_positive += step
            negatives = int((epoch-next_negative)/neg_step)
            if negatives > 0:
                events[i, 1] += negatives
            next_negative += negatives*neg_step
            epoch = max(epoch+1, int(np.ceil(next_positive)))
        final_positive[i] = next_positive
        final_negative[i] = next_negative
    return events, final_positive, final_negative


def count(weights, multiplicities, epochs, negative_rate):
    from umap.umap_ import make_epochs_per_sample
    weights = np.asarray(weights)
    multiplicities = np.asarray(multiplicities, np.int64)
    assert weights.ndim == 1 and weights.shape == multiplicities.shape and len(weights)
    assert weights.dtype == np.float32 and np.isfinite(weights).all() and (weights > 0).all()
    assert (multiplicities > 0).all() and negative_rate in (5, 60) and epochs == 200
    assert weights.min() >= weights.max()/float(epochs)
    intervals = make_epochs_per_sample(weights, epochs)
    assert intervals.dtype == np.float64 and (intervals >= 1).all()
    negatives = intervals/negative_rate
    negatives *= 1.5
    events, _, _ = scheduled_events(intervals, negatives, epochs)
    totals = (events*multiplicities[:, None]).sum(axis=0, dtype=np.int64)
    return dict(positive_edge_activations=int(totals[0]),
                negative_candidate_attempts=int(totals[1]),
                inactive_directed_edges=int(multiplicities[events[:, 0] == 0].sum()),
                unique_fp32_weights=len(weights), directed_edges=int(multiplicities.sum()),
                effective_attempts_per_positive=float(totals[1]/totals[0]))
