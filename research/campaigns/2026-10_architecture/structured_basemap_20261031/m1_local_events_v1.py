"""Original M1 common-top1 chart event law; no overlap or radius rejection."""
import hashlib
import numpy as np
from numba import njit
from .owner_m1_events_v1 import integer53, uniform53


@njit(cache=False, fastmath=False, parallel=False)
def local_pack(update, left_edges, right_edges, edge_rows, edge_offsets,
               edge_threshold, edge_alias, positive_charts, positive_threshold,
               positive_alias, negative_charts, negative_threshold, negative_alias,
               members, member_offsets, k0, k1):
    left = np.empty(16384, np.int64)
    right = np.empty(16384, np.int64)
    charts = np.empty(16384, np.int32)
    edges = np.empty(1638, np.int64)
    attempts = 0
    for slot in range(1638):
        col, used = integer53(update, slot, 0, 0, len(positive_charts), k0, k1)
        attempts += used
        j = col if uniform53(update, slot, 0, 1, k0, k1) < positive_threshold[col] else positive_alias[col]
        chart = positive_charts[j]
        start, end = edge_offsets[chart], edge_offsets[chart + 1]
        col, used = integer53(update, slot, 0, 2, end-start, k0, k1)
        attempts += used
        selected = col if uniform53(update, slot, 0, 3, k0, k1) < edge_threshold[start+col] else edge_alias[start+col]
        edge = edge_rows[start+selected]
        edges[slot] = edge
        left[slot], right[slot], charts[slot] = left_edges[edge], right_edges[edge], chart
    for slot in range(14746):
        col, used = integer53(update, slot, 1, 0, len(negative_charts), k0, k1)
        attempts += used
        j = col if uniform53(update, slot, 1, 1, k0, k1) < negative_threshold[col] else negative_alias[col]
        chart = negative_charts[j]
        start, end = member_offsets[chart], member_offsets[chart+1]
        a, used = integer53(update, slot, 1, 2, end-start, k0, k1)
        attempts += used
        b, used = integer53(update, slot, 1, 3, end-start-1, k0, k1)
        attempts += used
        left[1638+slot] = members[start+a]
        right[1638+slot] = members[start+b+(b >= a)]
        charts[1638+slot] = chart
    return left, right, charts, edges, attempts


def pack_digest(update, left, right, charts, ids, key):
    h = hashlib.sha256(b'M1-accepted-event-pack-v1\0')
    h.update(int(key[0]).to_bytes(4, 'little') + int(key[1]).to_bytes(4, 'little'))
    h.update(int(update).to_bytes(8, 'little'))
    for v in (np.asarray(ids[left], dtype='<u8'), np.asarray(ids[right], dtype='<u8'),
              np.r_[np.ones(1638, np.uint8), np.zeros(14746, np.uint8)],
              np.asarray(charts, dtype='<i4'), np.ones(16384, dtype='<f8')):
        h.update(v.tobytes())
    return h.hexdigest()
