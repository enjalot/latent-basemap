"""Global-ID-preserving support remapping and matched placement initialization."""
import numpy as np

ARMS = ['A_restricted_neighbors', 'B_local_stitched', 'C_local_aligned', 'D_raw_sorted_then_align']
CHAIN = ['S_global_stitched']+ARMS+['E_raw_original_then_align']


def remap(window_ids, nearest):
    ids = np.asarray(window_ids, np.int32)
    assert len(np.unique(ids)) == len(ids)
    assert np.all((nearest >= 0) & (nearest < len(ids)))
    order = np.argsort(ids)
    sorted_ids = ids[order]
    inverse = np.empty(len(ids), np.int32)
    inverse[order] = np.arange(len(ids))
    local = inverse[nearest]
    global_ids = ids[nearest]
    np.testing.assert_array_equal(sorted_ids[local], global_ids)
    return order, sorted_ids, local, global_ids


def remap_audit(window_ids, nearest, order, sorted_ids, local, global_ids, count=64):
    chosen = np.unique(np.linspace(0, len(nearest)-1, min(count, len(nearest))).astype(int))
    python_sorted = sorted(int(x) for x in window_ids)
    assert python_sorted == sorted_ids.tolist()
    for q in chosen:
        for j in range(nearest.shape[1]):
            global_id = int(window_ids[int(nearest[q, j])])
            local_id = python_sorted.index(global_id)
            assert int(global_ids[q, j]) == global_id and int(local[q, j]) == local_id
    assert all(int(window_ids[int(i)]) == int(s) for i, s in zip(order, sorted_ids))
    return {'rows': chosen.tolist(), 'scalar_neighbor_endpoint_checks': len(chosen)*nearest.shape[1],
            'global_ID_sort_and_remapping_exact': True}


def initialization_probe(global_coordinates, local_coordinates, sorted_ids, global_nn, local_nn, cosine):
    # The inherited transform's CSR initializer sorts by column ID. Ascending
    # global IDs make the A/B reduction order identical before restricting negatives.
    from projection import insert
    from umap_frozen_transform import uu, ul
    from common import guard
    chosen = np.unique(np.r_[np.arange(min(4, len(global_nn))), np.arange(max(0, len(global_nn)-4), len(global_nn))])
    if not len(chosen):
        return {'no_inputs': True}
    _, a = insert(global_coordinates, global_nn[chosen], cosine[chosen], query_parallel=False, check=guard)
    _, b = insert(local_coordinates, local_nn[chosen], cosine[chosen], query_parallel=False, check=guard)
    np.testing.assert_array_equal(a['initial'], b['initial'])
    np.testing.assert_array_equal(a['head'], b['head'])
    np.testing.assert_array_equal(a['tail'], sorted_ids[b['tail']])
    np.testing.assert_array_equal(a['epochs_per_sample'], b['epochs_per_sample'])
    for key in ['query_sigmas', 'query_rhos']:
        np.testing.assert_array_equal(a['membership'][key], b['membership'][key])
    np.testing.assert_array_equal(global_coordinates[a['tail']], local_coordinates[b['tail']])
    rng = np.random.RandomState(42).randint(uu.INT32_MIN, uu.INT32_MAX, 3).astype(np.int64)
    states = [ul._initialize_euclidean_compatibility(m['initial'], rng, False, None, n)['rng_state_per_sample']
              for m, n in [(a, len(global_coordinates)), (b, len(local_coordinates))]]
    np.testing.assert_array_equal(states[0], states[1])
    assert a['fixed_reference_unchanged'] and b['fixed_reference_unchanged']
    return {'rows': chosen.tolist(), 'initial_points_bit_exact': True,
            'initial_coordinate_dependent_RNG_states_bit_exact': True,
            'positive_endpoint_coordinates_and_order_bit_exact': True,
            'membership_bandwidths_and_positive_schedules_bit_exact': True,
            'negative_pool_sizes': [len(global_coordinates), len(local_coordinates)]}


def fixture():
    rng = np.random.default_rng(202610182231)
    records = []
    for d in [2, 3]:
        reference = rng.normal(size=(113, d)).astype(np.float32)
        ids = rng.choice(113, 37, replace=False).astype(np.int32)
        nearest = np.asarray([rng.choice(37, 30, replace=False) for _ in range(7)], np.int32)
        order, sorted_ids, local, global_ids = remap(ids, nearest)
        check = remap_audit(ids, nearest, order, sorted_ids, local, global_ids)
        # Independent dense positive endpoints and CSR-style ordered accumulation.
        weight = rng.random((7, 30)).astype(np.float32)
        for q in range(7):
            pairs = sorted((int(ids[int(i)]), float(w)) for i, w in zip(nearest[q], weight[q]))
            lhs = np.zeros(d, np.float32)
            rhs = np.zeros(d, np.float32)
            left_weight, right_weight = np.float32(0), np.float32(0)
            for global_id, w in pairs:
                lhs += np.float32(w)*reference[global_id]
                left_weight += np.float32(w)
            for j in np.argsort(local[q]):
                rhs += weight[q, j]*reference[sorted_ids][local[q, j]]
                right_weight += weight[q, j]
            np.testing.assert_array_equal(lhs/left_weight, rhs/right_weight)
        records.append({'dimension': d, 'remapping': check, 'FP32_sorted_accumulation_matches': True})
    return {'status': 'passed', 'fixtures': records,
            'actual_insert_initialization_and_RNG_equality': 'Required separately on real inputs at runtime.'}
