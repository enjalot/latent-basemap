"""Exact exhaustive GPU ranks for saved low-dimensional map coordinates.

Distances are formed from FP64 coordinate subtraction and sequential FP64
squared-component accumulation, avoiding cancellation from norm/dot identities.
The CPU implementation in metrics.py is the oracle. Ties mean exact equality
of these FP64 squared distances; all rank intervals are reported as strict
count and tie count. Only reference chunks and small query/truth tiles reside
on device.
"""
from __future__ import annotations

import time

import numpy as np

from .metrics import _map_distance, _validate_truth
from .truth import array_sha256


def _device_distances(torch, q, refs):
    # Explicitly accumulate dimensions in order to mirror scalar subtraction
    # and sum, while avoiding cancellation-prone norm2 + norm2 - 2*dot.
    qn, rn, dim = q.shape[0], refs.shape[0], q.shape[1]
    if dim == 0:
        return torch.zeros((qn, rn), dtype=torch.float64, device=q.device)
    delta = refs[:, 0][None, :] - q[:, 0, None]
    distances = delta * delta
    for j in range(1, dim):
        delta = refs[:, j][None, :] - q[:, j, None]
        distances = distances + delta * delta
    return distances


def _select_lex15(torch, distance, ids, positions, k):
    """Return up to k members ordered by (exact distance, stable ID)."""
    n = int(distance.numel())
    if n <= k:
        order = torch.argsort(ids, stable=True)
        order = order[torch.argsort(distance[order], stable=True)]
        return distance[order], ids[order], positions[order]
    cutoff = torch.kthvalue(distance, k).values
    strict = torch.nonzero(distance < cutoff, as_tuple=False).flatten()
    tie = torch.nonzero(distance == cutoff, as_tuple=False).flatten()
    needed = k - int(strict.numel())
    if needed:
        # topk on negative signed int64 IDs would overflow at INT64_MIN; sort
        # only the boundary candidates by ID, which normally contains one row.
        tied_ids = ids[tie]
        chosen = torch.argsort(tied_ids, stable=True)[:needed]
        selected = torch.cat((strict, tie[chosen]))
    else:
        selected = strict
    order = torch.argsort(ids[selected], stable=True)
    order = order[torch.argsort(distance[selected][order], stable=True)]
    selected = selected[order]
    return distance[selected], ids[selected], positions[selected]


def exact_map_rank_gpu(query_map, reference_map, query_ids, reference_ids,
                       truth, *, eligible_ref_mask=None, eligible_offsets=None,
                       eligible_ids=None, k=15, query_batch=8,
                       reference_chunk_rows=262144, threshold_chunk=64,
                       device="cuda:0"):
    """Return exact rank-count arrays and deterministic map top-15 diagnostics.

    Coordinates and truth IDs are consumed in their declared artifact order.
    Query truth rows are identity-checked; the reference IDs must be exactly
    the truth set, but may be permuted. Eligibility is global by default and
    may instead be passed as a bool reference mask or per-query ID CSR.
    """
    try:
        import torch
    except ImportError as exc:
        raise RuntimeError("PyTorch is required for GPU map ranking") from exc
    try:
        from basemap.run_controller import require_active_lease
        lease = require_active_lease()
    except Exception as exc:
        raise RuntimeError("GPU map ranking requires an active benchmark GPU lease") from exc
    if not torch.cuda.is_available() or not str(device).startswith("cuda"):
        raise RuntimeError("GPU map rank requested but CUDA is unavailable")
    qm, rm = np.asanyarray(query_map), np.asanyarray(reference_map)
    qraw, rraw = np.asarray(query_ids), np.asarray(reference_ids)
    if qraw.dtype.kind not in "iu" or rraw.dtype.kind not in "iu":
        raise TypeError("stable IDs must be integer arrays")
    qi, ri = qraw.astype(np.int64, copy=False), rraw.astype(np.int64, copy=False)
    if qm.ndim != 2 or rm.ndim != 2 or qm.shape[1] != rm.shape[1]:
        raise ValueError("map coordinates must be 2D with matching dimensions")
    if qi.shape != (len(qm),) or ri.shape != (len(rm),):
        raise ValueError("stable IDs must align with coordinates")
    if len(np.unique(ri)) != len(ri):
        raise ValueError("reference stable IDs must be unique")
    if query_batch <= 0 or reference_chunk_rows <= 0 or threshold_chunk <= 0:
        raise ValueError("tile sizes must be positive")
    if not np.isfinite(qm).all():
        raise ValueError("query map coordinates must be finite")
    for rb in range(0, len(rm), reference_chunk_rows):
        if not np.isfinite(rm[rb:rb + reference_chunk_rows]).all():
            raise ValueError("reference map coordinates must be finite")
    toff, tids, tw = _validate_truth(truth, qi, ri, k)
    if (eligible_offsets is None) != (eligible_ids is None):
        raise ValueError("eligible_offsets and eligible_ids must be supplied together")
    if eligible_ref_mask is not None:
        eligible_ref_mask = np.asarray(eligible_ref_mask, dtype=bool)
        if eligible_ref_mask.shape != (len(rm),):
            raise ValueError("eligible_ref_mask must have one bool per reference")
    if eligible_offsets is not None:
        eligible_offsets = np.asarray(eligible_offsets, dtype=np.int64)
        eligible_ids = np.asarray(eligible_ids, dtype=np.int64)
        if (eligible_offsets.shape != (len(qm) + 1,) or eligible_offsets[0] != 0 or
                eligible_offsets[-1] != len(eligible_ids) or
                np.any(eligible_offsets[1:] < eligible_offsets[:-1])):
            raise ValueError("malformed per-query eligibility CSR")

    sorted_order = np.argsort(ri, kind="stable")
    sorted_ids = ri[sorted_order]
    truth_pos = np.searchsorted(sorted_ids, tids)
    if (np.any(truth_pos >= len(ri)) or
            np.any(sorted_ids[np.minimum(truth_pos, max(len(ri)-1, 0))] != tids)):
        raise ValueError("every source-truth stable ID must exist in map references")
    truth_pos = sorted_order[truth_pos]
    # The upper bound supports top-15 diagnostics independent of source truth k.
    diag_k = min(15, len(rm))
    rank_strict = np.full(len(tids), -1, dtype=np.int64)
    rank_ties = np.zeros(len(tids), dtype=np.int64)
    top_pos = np.full((len(qm), diag_k), -1, dtype=np.int64)
    top_dist = np.full((len(qm), diag_k), np.inf, dtype=np.float64)

    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    dev = torch.device(device)
    torch.cuda.reset_peak_memory_stats()
    started = time.monotonic()
    for qb in range(0, len(qm), query_batch):
        qe = min(qb + query_batch, len(qm))
        qdev = torch.as_tensor(np.asarray(qm[qb:qe], dtype=np.float64), device=dev)
        qtop_d = [torch.empty(0, dtype=torch.float64, device=dev) for _ in range(qe-qb)]
        qtop_i = [torch.empty(0, dtype=torch.int64, device=dev) for _ in range(qe-qb)]
        qtop_p = [torch.empty(0, dtype=torch.int64, device=dev) for _ in range(qe-qb)]
        q_thresholds = []
        q_inverse = []
        q_strict = []
        q_tied = []
        q_flat_ix = []
        for local, qrow in enumerate(range(qb, qe)):
            lo, hi = toff[qrow:qrow+2]
            pos = truth_pos[lo:hi]
            allowed_truth = np.ones(len(pos), dtype=bool)
            if eligible_ref_mask is not None:
                allowed_truth &= eligible_ref_mask[pos]
            if eligible_offsets is not None:
                allow = eligible_ids[eligible_offsets[qrow]:eligible_offsets[qrow+1]]
                allowed_truth &= np.isin(tids[lo:hi], np.sort(allow), assume_unique=False)
            allowed_truth &= ri[pos] != qi[qrow]
            flat_ix = np.flatnonzero(allowed_truth) + lo
            q_flat_ix.append(flat_ix)
            if len(flat_ix):
                p = truth_pos[flat_ix]
                td = _map_distance(qm[qrow], rm[p])
                unique, inverse = np.unique(td, return_inverse=True)
            else:
                unique, inverse = np.empty(0), np.empty(0, dtype=np.int64)
            q_thresholds.append(torch.as_tensor(unique, dtype=torch.float64, device=dev))
            q_inverse.append(inverse)
            q_strict.append(np.zeros(len(unique), dtype=np.int64))
            q_tied.append(np.zeros(len(unique), dtype=np.int64))

        for rb in range(0, len(rm), reference_chunk_rows):
            re = min(rb + reference_chunk_rows, len(rm))
            rdev = torch.as_tensor(np.asarray(rm[rb:re], dtype=np.float64), device=dev)
            rid_np = ri[rb:re]
            rid = torch.as_tensor(np.array(rid_np, copy=True), dtype=torch.int64, device=dev)
            distances = _device_distances(torch, qdev, rdev)
            if not torch.isfinite(distances).all():
                raise ValueError("nonfinite GPU map distances")
            for local, qrow in enumerate(range(qb, qe)):
                emask = np.ones(re-rb, dtype=bool)
                if eligible_ref_mask is not None:
                    emask &= eligible_ref_mask[rb:re]
                if eligible_offsets is not None:
                    allow = np.sort(eligible_ids[eligible_offsets[qrow]:eligible_offsets[qrow+1]])
                    emask &= np.isin(rid_np, allow, assume_unique=False)
                emask &= rid_np != qi[qrow]
                if not emask.any():
                    continue
                candidate_ix = np.flatnonzero(emask)
                d = distances[local, torch.as_tensor(candidate_ix, device=dev)]
                ids = rid[torch.as_tensor(candidate_ix, device=dev)]
                pos = torch.as_tensor(rb + candidate_ix, dtype=torch.int64, device=dev)
                if diag_k:
                    nd, ni, np_ = _select_lex15(torch, d, ids, pos, diag_k)
                    qtop_d[local], qtop_i[local], qtop_p[local] = _select_lex15(
                        torch, torch.cat((qtop_d[local], nd)), torch.cat((qtop_i[local], ni)),
                        torch.cat((qtop_p[local], np_)), diag_k)
                thresholds = q_thresholds[local]
                for tb in range(0, int(thresholds.numel()), threshold_chunk):
                    te = min(tb + threshold_chunk, int(thresholds.numel()))
                    t = thresholds[tb:te]
                    q_strict[local][tb:te] += (d[:, None] < t[None, :]).sum(dim=0).cpu().numpy()
                    q_tied[local][tb:te] += (d[:, None] == t[None, :]).sum(dim=0).cpu().numpy()
        for local, qrow in enumerate(range(qb, qe)):
            flat_ix = q_flat_ix[local]
            inverse = q_inverse[local]
            if len(flat_ix):
                rank_strict[flat_ix] = q_strict[local][inverse]
                rank_ties[flat_ix] = q_tied[local][inverse]
                if np.any(rank_ties[flat_ix] == 0):
                    raise AssertionError("an eligible truth member must tie with itself")
            nd, ni, np_ = qtop_d[local], qtop_i[local], qtop_p[local]
            n = int(nd.numel())
            if n:
                top_dist[qrow, :n] = nd.cpu().numpy()
                top_pos[qrow, :n] = np_.cpu().numpy()
    return {
        "rank_strictly_closer": rank_strict,
        "rank_tie_count": rank_ties,
        "map_top15_reference_positions": top_pos,
        "map_top15_distance_squared": top_dist,
        "query_ids_sha256": array_sha256(qi),
        "reference_ids_set_sha256": array_sha256(np.sort(ri)),
        "backend": "pytorch-cuda-exhaustive-fp64-coordinate-difference",
        "distance_arithmetic": "FP64 coordinate subtraction; sequential FP64 squared-component sum in dimension order; no norm-dot identity",
        "tie_policy": "exact-float64-distance-equality; rank strict/tie interval; top15 cutoff ties selected by ascending stable ID",
        "cuda_receipt": {
            "device": str(dev), "torch_version": torch.__version__, "cuda_version": torch.version.cuda,
            "lease_controller_id": lease.get("controller_id"), "query_batch": query_batch,
            "reference_chunk_rows": reference_chunk_rows, "threshold_chunk": threshold_chunk,
            "seconds": time.monotonic() - started,
            "cuda_peak_memory_allocated_bytes": int(torch.cuda.max_memory_allocated()),
            "cuda_peak_memory_reserved_bytes": int(torch.cuda.max_memory_reserved()),
            "strict_truth_members": int(np.count_nonzero(rank_strict >= 0)),
            "ineligible_truth_members": int(np.count_nonzero(rank_strict < 0)),
        },
    }
