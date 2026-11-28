"""UNADMITTED architecture rank adapter with whole-family exclusions.

Derived from the qualified benchmark map-rank tree; new dimensional/family
paths require registered numerical qualification before scoring outcomes.

Exact CPU spatial-tree accelerator for map rank counts.

The tree only prunes candidates. Every returned candidate is reranked with the
same ordered FP64 coordinate-subtraction arithmetic as the exhaustive oracle.
Query radii are expanded by multiple representable steps so cKDTree's norm
rounding cannot omit a point on an exact oracle boundary; the expanded shell is
then checked by that oracle arithmetic.
"""
from __future__ import annotations

import hashlib
import json
import numpy as np

from experiments.benchmark_20261019.metrics import _map_distance, _validate_truth
from experiments.benchmark_20261019.truth import array_sha256


def truth_identity(truth):
    """Order-sensitive truth, including the measure applied to rank intervals."""
    arrays={key:array_sha256(np.asarray(truth[key])) for key in ('offsets','ids','weights','eligible_counts','cutoff') if key in truth}
    metadata={key:truth.get(key) for key in ('query_ids_sha256','reference_ids_set_sha256',
        'metric','backend','distance_arithmetic','tie_policy','scope','original_truth_binding','registered_density_pair')}
    # A digest cannot change if a caller later mutates nested provenance.
    encoded=json.dumps(dict(arrays=arrays,metadata=metadata),sort_keys=True,separators=(',',':'),allow_nan=False).encode()
    return hashlib.sha256(encoded).hexdigest()


def validate_architecture_truth(truth,query_ids,reference_ids,k=15):
    """Additional integrity guards for the new architecture scorer only."""
    for key in ('offsets','ids'):
        raw=np.asarray(truth[key])
        if raw.ndim!=1 or raw.dtype.kind not in 'iu':
            raise ValueError('Truth CSR identities must be one-dimensional integers')
    if np.asarray(truth['weights']).ndim!=1:
        raise ValueError('Truth weights must be one-dimensional')
    offsets,ids,weights=_validate_truth(truth,query_ids,reference_ids,k)
    if np.any(weights>1):raise ValueError('Individual truth weights must be within [0,1]')
    for q in range(len(query_ids)):
        lo,hi=offsets[q:q+2];row=ids[lo:hi]
        if len(np.unique(row))!=len(row):raise ValueError('Duplicate truth identity within a query')
        if np.any(row==query_ids[q]):raise ValueError('Self in source truth')
    return offsets,ids,weights


def _expanded_radius(radius: float, dimensions: int) -> float:
    r = float(radius)
    if not np.isfinite(r) or r < 0:
        raise ValueError("tree search radius must be finite and nonnegative")
    # The source truth threshold and tree distances use different, but both
    # IEEE-754, reduction paths. Enclose their boundary before exact recheck.
    for _ in range(16 + 8 * int(dimensions)):
        r = float(np.nextafter(r, np.inf))
    return r


def _per_query_eligible(candidates: np.ndarray, ids: np.ndarray,
                        eligible_ids: np.ndarray | None) -> np.ndarray:
    if eligible_ids is None:
        return np.ones(len(candidates), dtype=bool)
    if not len(candidates) or not len(eligible_ids):
        return np.zeros(len(candidates), dtype=bool)
    return np.isin(ids[candidates], eligible_ids, assume_unique=False)


def _stable_topk(dist: np.ndarray, positions: np.ndarray, ids: np.ndarray,
                 k: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Select exact top-k by distance, resolving the boundary by stable ID."""
    if not len(dist) or not k:
        return (np.empty(0, dtype=np.float64), np.empty(0, dtype=np.int64),
                np.empty(0, dtype=np.int64))
    take = min(int(k), len(dist))
    cutoff = np.partition(dist, take - 1)[take - 1]
    inner = np.flatnonzero(dist < cutoff)
    border = np.flatnonzero(dist == cutoff)
    needed = take - len(inner)
    if needed:
        border = border[np.argsort(ids[border], kind="stable")[:needed]]
        selected = np.concatenate((inner, border))
    else:
        selected = inner
    return dist[selected], positions[selected], ids[selected]


def exact_map_rank_tree(query_map, reference_map, query_ids, reference_ids, truth,
                        *, eligible_ref_mask=None, eligible_offsets=None,
                        eligible_ids=None, k=15, dense_candidate_fraction=0.5,
                        dense_chunk_rows=65536, query_families=None, reference_families=None):
    """Compute exact source-truth rank intervals using a CPU cKDTree.

    ``cKDTree`` supplies a conservative candidate set only. For each query,
    exact FP64 distances are recomputed for all candidates within both the
    farthest eligible truth-neighbor radius and the map top-15 cutoff radius.
    Stable IDs determine the deterministic map-top-15 tie order. A count-only
    radius preflight dispatches dense queries (at least ``dense_candidate_fraction``
    of globally eligible references) to bounded exhaustive chunks, avoiding a
    large Python candidate list while retaining the same exact arithmetic.
    """
    try:
        from scipy.spatial import cKDTree
    except ImportError as exc:
        raise RuntimeError("SciPy is required for exact CPU tree map ranking") from exc

    qm = np.asarray(query_map)
    rm = np.asarray(reference_map)
    qraw, rraw = np.asarray(query_ids), np.asarray(reference_ids)
    if qraw.dtype.kind not in "iu" or rraw.dtype.kind not in "iu":
        raise TypeError("stable IDs must be integer arrays")
    qi = qraw.astype(np.int64, copy=False)
    ri = rraw.astype(np.int64, copy=False)
    if qm.ndim != 2 or rm.ndim != 2 or qm.shape[1] != rm.shape[1]:
        raise ValueError("map coordinates must be 2D with matching dimensions")
    if qi.shape != (len(qm),) or ri.shape != (len(rm),):
        raise ValueError("stable IDs must align with coordinates")
    if len(np.unique(ri)) != len(ri):
        raise ValueError("reference stable IDs must be unique")
    if not np.isfinite(qm).all() or not np.isfinite(rm).all():
        raise ValueError("map coordinates must be finite")
    if (eligible_offsets is None) != (eligible_ids is None):
        raise ValueError("eligible_offsets and eligible_ids must be supplied together")
    if not 0.0 < float(dense_candidate_fraction) <= 1.0:
        raise ValueError("dense_candidate_fraction must be in (0, 1]")
    if int(dense_chunk_rows) <= 0:
        raise ValueError("dense_chunk_rows must be positive")
    if eligible_ref_mask is None:
        global_mask = np.ones(len(rm), dtype=bool)
    else:
        global_mask = np.asarray(eligible_ref_mask, dtype=bool)
        if global_mask.shape != (len(rm),):
            raise ValueError("eligible_ref_mask must have one bool per reference")
    if eligible_offsets is not None:
        eligible_offsets = np.asarray(eligible_offsets, dtype=np.int64)
        eligible_ids = np.asarray(eligible_ids, dtype=np.int64)
        if (eligible_offsets.shape != (len(qm) + 1,) or eligible_offsets[0] != 0 or
                eligible_offsets[-1] != len(eligible_ids) or
                np.any(eligible_offsets[1:] < eligible_offsets[:-1])):
            raise ValueError("malformed per-query eligibility CSR")

    if (query_families is None)!=(reference_families is None):
        raise ValueError("Both family arrays are required")
    qfamily=rfamily=None
    if query_families is not None:
        qfamily=np.asarray(query_families);rfamily=np.asarray(reference_families)
        if qfamily.shape!=qi.shape or rfamily.shape!=ri.shape:
            raise ValueError("Family arrays must align with stable IDs")
        if qfamily.dtype.kind not in "iu" or rfamily.dtype.kind not in "iu":
            raise ValueError("Registered integer family components required")
    offsets, truth_ids, _ = validate_architecture_truth(truth, qi, ri, k)
    order = np.argsort(ri, kind="stable")
    sorted_ids = ri[order]
    truth_pos = np.searchsorted(sorted_ids, truth_ids)
    if (np.any(truth_pos >= len(ri)) or
            np.any(sorted_ids[np.minimum(truth_pos, max(len(ri) - 1, 0))] != truth_ids)):
        raise ValueError("source-truth ID is absent from map references")
    truth_pos = order[truth_pos]

    eligible_positions = np.flatnonzero(global_mask)
    tree_map = np.asarray(rm[eligible_positions], dtype=np.float64)
    tree_ids = ri[eligible_positions]
    sorted_tree_ids = np.sort(tree_ids)
    tree_family=rfamily[eligible_positions] if rfamily is not None else None
    family_values,family_counts=(np.unique(tree_family,return_counts=True) if tree_family is not None else (None,None))
    def eligible_candidates(candidates,allowed,q):
        keep=_per_query_eligible(candidates,tree_ids,allowed)
        if tree_family is not None:keep &= tree_family[candidates]!=qfamily[q]
        return keep
    eligible_counts=np.zeros(len(qm),np.int64)
    tree = cKDTree(tree_map, compact_nodes=True, balanced_tree=True) if len(tree_map) else None
    nq, nref = len(qm), len(rm)
    diag_k = min(15, nref)
    rank_strict = np.full(len(truth_ids), -1, dtype=np.int64)
    rank_ties = np.zeros(len(truth_ids), dtype=np.int64)
    top_pos = np.full((nq, diag_k), -1, dtype=np.int64)
    top_dist = np.full((nq, diag_k), np.inf, dtype=np.float64)
    dense_query_count = 0
    sparse_query_count = 0
    candidate_count_total = 0
    dense_threshold = max(1, int(np.ceil(float(dense_candidate_fraction) * len(tree_map))))

    for q in range(nq):
        lo, hi = offsets[q:q + 2]
        tpos = truth_pos[lo:hi]
        allowed_truth = global_mask[tpos] & (ri[tpos] != qi[q])
        if rfamily is not None:
            if np.any(rfamily[tpos]==qfamily[q]):
                raise ValueError("Source truth violates its registered family exclusion")
            allowed_truth &= rfamily[tpos]!=qfamily[q]
            self_position=np.searchsorted(sorted_ids,qi[q])
            if self_position<len(ri) and sorted_ids[self_position]==qi[q] and rfamily[order[self_position]]!=qfamily[q]:
                raise ValueError("One stable ID has conflicting query/reference families")
        query_allowed_ids = None
        if eligible_offsets is not None:
            query_allowed_ids = np.sort(eligible_ids[eligible_offsets[q]:eligible_offsets[q + 1]])
            allowed_truth &= np.isin(truth_ids[lo:hi], query_allowed_ids, assume_unique=False)
        active_ix = np.flatnonzero(allowed_truth) + lo
        target_dist = (_map_distance(qm[q], rm[truth_pos[active_ix]])
                       if len(active_ix) else np.empty(0, dtype=np.float64))
        target_max = float(target_dist.max()) if len(target_dist) else 0.0

        if tree is None or diag_k == 0:
            continue

        # Get a cutoff radius for enough eligible map candidates. If per-query
        # eligibility is narrow, expand k until the eligible top-k is present.
        k_search = min(len(tree_map), max(16, diag_k + 1))
        map_radius = 0.0
        if query_allowed_ids is None:
            eligible_count = len(tree_ids)
            self_pos = np.searchsorted(sorted_tree_ids, qi[q])
            if self_pos < len(sorted_tree_ids) and sorted_tree_ids[self_pos] == qi[q]:
                eligible_count -= 1
        else:
            eligible_count = int(np.intersect1d(sorted_tree_ids, query_allowed_ids,
                                                assume_unique=False).size)
            eligible_count -= int(qi[q] in query_allowed_ids and qi[q] in sorted_tree_ids)
        if tree_family is not None:
            if query_allowed_ids is None:
                family_position=np.searchsorted(family_values,qfamily[q])
                family_count=int(family_counts[family_position]) if family_position<len(family_values) and family_values[family_position]==qfamily[q] else 0
                # Whole-family exclusion already removes the stable-ID self.
                eligible_count=len(tree_ids)-family_count
            else:
                eligible_count=int(np.count_nonzero(eligible_candidates(np.arange(len(tree_ids)),query_allowed_ids,q)&(tree_ids!=qi[q])))
        eligible_counts[q]=eligible_count
        needed = min(diag_k, max(0, eligible_count))
        if needed==0:continue
        while k_search:
            dknn, iknn = tree.query(np.asarray(qm[q], dtype=np.float64), k=k_search, workers=1)
            dknn = np.atleast_1d(dknn)
            iknn = np.atleast_1d(iknn)
            valid = iknn < len(tree_map)
            if valid.any():
                candidate_indices = iknn[valid].astype(np.int64, copy=False)
                accepted = candidate_indices[tree_ids[candidate_indices] != qi[q]]
                accepted = accepted[eligible_candidates(accepted, query_allowed_ids, q)]
                if len(accepted) >= needed:
                    map_radius = float(np.max(dknn[valid]))
                    break
            if k_search >= len(tree_map):
                map_radius = float(np.max(dknn[valid])) if valid.any() else 0.0
                break
            k_search = min(len(tree_map), max(k_search + 1, k_search * 2))

        radius = _expanded_radius(max(np.sqrt(target_max), map_radius), qm.shape[1])
        # Query only the count first. In a dense radius, returning the indices
        # would allocate a large Python list that is immediately converted.
        candidate_count = int(tree.query_ball_point(
            np.asarray(qm[q], dtype=np.float64), radius, eps=0, workers=1,
            return_length=True))
        candidate_count_total += candidate_count
        if candidate_count >= dense_threshold:
            dense_query_count += 1
            strict_counts = np.zeros(len(active_ix), dtype=np.int64)
            tie_counts = np.zeros(len(active_ix), dtype=np.int64)
            current_top_ids = np.empty(0, dtype=np.int64)
            current_top_pos = np.empty(0, dtype=np.int64)
            current_top_dist = np.empty(0, dtype=np.float64)
            for begin in range(0, len(eligible_positions), int(dense_chunk_rows)):
                chunk_pos = eligible_positions[begin:begin + int(dense_chunk_rows)]
                chunk_ids = ri[chunk_pos]
                keep = chunk_ids != qi[q]
                if rfamily is not None:keep &= rfamily[chunk_pos]!=qfamily[q]
                if query_allowed_ids is not None:
                    keep &= np.isin(chunk_ids, query_allowed_ids, assume_unique=False)
                chunk_pos = chunk_pos[keep]
                chunk_ids = chunk_ids[keep]
                if not len(chunk_pos):
                    continue
                chunk_dist = _map_distance(qm[q], rm[chunk_pos])
                if len(active_ix):
                    truth_tile = max(1, min(len(target_dist),
                                            1_000_000 // max(len(chunk_dist), 1)))
                    for tbegin in range(0, len(target_dist), truth_tile):
                        tend = min(tbegin + truth_tile, len(target_dist))
                        block = target_dist[tbegin:tend]
                        strict_counts[tbegin:tend] += np.count_nonzero(
                            chunk_dist[:, None] < block[None, :], axis=0)
                        tie_counts[tbegin:tend] += np.count_nonzero(
                            chunk_dist[:, None] == block[None, :], axis=0)
                if diag_k:
                    cand_d, cand_pos, cand_ids = _stable_topk(
                        chunk_dist, chunk_pos, chunk_ids, diag_k)
                    merge_ids = np.concatenate((current_top_ids, cand_ids))
                    merge_pos = np.concatenate((current_top_pos, cand_pos))
                    merge_dist = np.concatenate((current_top_dist, cand_d))
                    (current_top_dist, current_top_pos, current_top_ids) = _stable_topk(
                        merge_dist, merge_pos, merge_ids, diag_k)
            if len(active_ix):
                rank_strict[active_ix] = strict_counts
                rank_ties[active_ix] = tie_counts
                if np.any(tie_counts <= 0):
                    raise AssertionError("eligible source-truth map point missing from exact tie interval")
            count = len(current_top_pos)
            final_order = np.lexsort((current_top_ids, current_top_dist))
            top_pos[q, :count] = current_top_pos[final_order]
            top_dist[q, :count] = current_top_dist[final_order]
            continue

        sparse_query_count += 1
        candidate_tree_ix = np.asarray(tree.query_ball_point(np.asarray(qm[q], dtype=np.float64),
                                                              radius, eps=0, workers=1), dtype=np.int64)
        candidate_ids = tree_ids[candidate_tree_ix]
        accepted = eligible_candidates(candidate_tree_ix, query_allowed_ids, q)
        accepted &= candidate_ids != qi[q]
        candidate_tree_ix = candidate_tree_ix[accepted]
        candidate_ids = tree_ids[candidate_tree_ix]
        candidate_pos = eligible_positions[candidate_tree_ix]
        exact_dist = _map_distance(qm[q], rm[candidate_pos])

        # If cKDTree's own kNN arithmetic excluded an exact-boundary point,
        # the expanded radius still guarantees it is in the candidate set.
        if len(active_ix):
            for truth_ix, target in zip(active_ix, target_dist):
                rank_strict[truth_ix] = int(np.count_nonzero(exact_dist < target))
                rank_ties[truth_ix] = int(np.count_nonzero(exact_dist == target))
                if rank_ties[truth_ix] <= 0:
                    raise AssertionError("eligible source-truth map point missing from exact tie interval")
        if len(candidate_pos):
            top_order = np.lexsort((candidate_ids, exact_dist))[:diag_k]
            count = len(top_order)
            top_pos[q, :count] = candidate_pos[top_order]
            top_dist[q, :count] = exact_dist[top_order]

    return {
        "eligible_reference_count":eligible_counts,
        "query_families_sha256":array_sha256(qfamily) if qfamily is not None else None,
        "reference_families_aligned_sha256":array_sha256(rfamily) if rfamily is not None else None,
        "rank_strictly_closer": rank_strict,
        "rank_tie_count": rank_ties,
        "map_top15_reference_positions": top_pos,
        "map_top15_distance_squared": top_dist,
        "query_ids_sha256": array_sha256(qi),
        "reference_ids_ordered_sha256":array_sha256(ri),
        "reference_ids_set_sha256": array_sha256(np.sort(ri)),
        "truth_identity":truth_identity(truth),
        "backend": "architecture-family-cKDTree-count-preflight+dense-chunked-FP64-fallback-v1",
        "dispatch": {
            "dense_candidate_fraction": float(dense_candidate_fraction),
            "dense_candidate_count_threshold": int(dense_threshold),
            "dense_query_count": int(dense_query_count),
            "sparse_query_count": int(sparse_query_count),
            "candidate_count_total": int(candidate_count_total),
            "dense_chunk_rows": int(dense_chunk_rows),
        },
        "distance_arithmetic": "FP64 coordinate subtraction; sequential FP64 squared-component sum in dimension order",
        "candidate_radius_policy": "cKDTree eps=0 radii expanded by 16+8*d nextafter steps; count-only preflight; dense radii scanned in bounded chunks, sparse candidates exact-reranked",
        "tie_policy": "exact-float64-distance-equality; rank strict/tie interval; top15 sorted by exact distance then stable ID",
    }
