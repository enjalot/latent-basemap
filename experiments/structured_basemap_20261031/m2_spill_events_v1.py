"""M2 R3 arm-specific frozen edge/view tables driven by shared Philox variates."""
import numpy as np
from numba import njit
from .owner_m2_events_v1 import words, word64


@njit(cache=False, fastmath=False, parallel=False)
def event(update, a, b, edge_indices, event_views, cdf, membership, postings, offsets, inverse):
    left = np.empty(10240, np.int64)
    right = np.empty(10240, np.int64)
    view = np.empty(10240, np.int64)
    edges = np.empty(1024, np.int64)
    selected_events = np.empty(1024, np.int64)
    attempts = 0
    total = cdf[-1]
    for slot in range(1024):
        uniform = np.float64(word64(update, slot, 0, 0) >> np.uint64(11)) / (1 << 53)
        value = uniform * total
        if value >= total:
            value = np.nextafter(total, 0.)
        selected = np.searchsorted(cdf, value, side='right')
        edge = edge_indices[selected]
        p = event_views[selected]
        selected_events[slot] = selected
        edges[slot] = edge
        first, second = a[edge], b[edge]
        if words(update, slot, 1, 0)[0] & np.uint64(1):
            first, second = second, first
        left[slot], right[slot], view[slot] = first, second, p
        which = 0 if membership[first, 0] == p else 1
        if membership[first, which] != p:
            raise ValueError('Positive anchor outside sampled view')
        anchor_position = inverse[first, which]
        bound = np.uint64(offsets[p + 1] - offsets[p] - 1)
        if bound < 1 or anchor_position < 0:
            raise ValueError('Missing nonself negative pool')
        maximum = np.uint64(0xffffffffffffffff)
        remainder = ((maximum % bound) + np.uint64(1)) % bound
        limit = maximum - remainder + np.uint64(1) if remainder else np.uint64(0)
        for negative in range(9):
            accepted = False
            word = np.uint64(0)
            for retry in range(10000):
                attempts += 1
                word = word64(update, slot, 2 + negative, retry)
                if remainder == 0 or word < limit:
                    accepted = True
                    break
            if not accepted:
                raise ValueError('Philox unbiased rejection guard exhausted')
            position = np.int64(word % bound)
            if position >= anchor_position:
                position += 1
            at = 1024 + 9 * slot + negative
            left[at], right[at], view[at] = first, postings[offsets[p] + position], p
    return left, right, view, edges, selected_events, attempts
