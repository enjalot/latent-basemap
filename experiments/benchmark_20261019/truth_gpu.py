"""Batched CUDA exact-exhaustive source truth backend.

The selected arithmetic is FP32 GEMM with TF32 disabled. For cosine, distance
is ``1 - dot(q,r)/(||q||2 ||r||2)``; squared L2 uses
``||q||2^2 + ||r||2^2 - 2 dot(q,r)`` clipped at zero. The reference tile,
query tile, PyTorch/CUDA versions, and tie equality are recorded because GEMM
reduction order is part of this backend's numerical contract. The CPU oracle in
``truth.py`` remains available for scalar and witness checks.
"""
from __future__ import annotations

import os
import time

import numpy as np

from .truth import array_sha256


def _cuda_distance(torch, q, r, metric, qnorm, rnorm):
    # q: [Q,D], r: [R,D]. TF32 is disabled by the caller.
    dot = torch.matmul(q, r.T)
    if metric == "cosine":
        similarity = torch.clamp(dot / (qnorm[:, None] * rnorm[None, :]), -1.0, 1.0)
        return 1.0 - similarity
    if metric == "squared_l2":
        q2 = (q * q).sum(dim=1, dtype=torch.float32)
        r2 = (r * r).sum(dim=1, dtype=torch.float32)
        return torch.clamp(q2[:, None] + r2[None, :] - 2.0 * dot, min=0.0)
    raise ValueError(f"unsupported source metric {metric!r}")


def _truth_cutoff_gpu(torch, qrows, rrows, qids, rids, metric, k,
                      query_batch, reference_chunk_rows, device,
                      resident_reference_bytes):
    nq, nr = len(qrows), len(rrows)
    cutoffs = np.empty(nq, dtype=np.float32)
    qcpu = np.asarray(qrows, dtype=np.float32)
    resident = nr * qrows.shape[1] * np.dtype(np.float32).itemsize <= resident_reference_bytes
    if not resident:
        # Reference-outer traversal: each streamed role tile is read and
        # transferred once per exhaustive pass, then reused for every query
        # batch. Running top-k state is small and is checkpointed on the host.
        qdev_all = torch.as_tensor(qcpu, device=device)
        qnorm_all = torch.sqrt((qdev_all * qdev_all).sum(dim=1, dtype=torch.float32))
        if metric == "cosine" and torch.any(qnorm_all == 0):
            raise ValueError("zero query vector is invalid for cosine distance")
        best_host = np.full((nq, k), np.inf, dtype=np.float32)
        for rb in range(0, nr, reference_chunk_rows):
            re = min(rb + reference_chunk_rows, nr)
            rd_host = np.asarray(rrows[rb:re], dtype=np.float32)
            if not np.isfinite(rd_host).all():
                raise ValueError("source reference vectors must be finite")
            rd = torch.as_tensor(np.array(rd_host, copy=True), device=device)
            rn = (torch.linalg.vector_norm(rd, ord=2, dim=1) if metric == "cosine" else
                  torch.ones(len(rd), dtype=torch.float32, device=device))
            if metric == "cosine" and torch.any(rn == 0):
                raise ValueError("zero reference vector is invalid for source cosine/distance normalization")
            ids = torch.as_tensor(np.array(rids[rb:re], dtype=np.int64, copy=True), device=device)
            for qb in range(0, nq, query_batch):
                qe = min(qb + query_batch, nq)
                qdev = qdev_all[qb:qe]
                qnorm = qnorm_all[qb:qe]
                distance = _cuda_distance(torch, qdev, rd, metric, qnorm, rn)
                if not torch.isfinite(distance).all():
                    raise ValueError("nonfinite CUDA source distances")
                self_mask = torch.as_tensor(qids[qb:qe], device=device)[:, None] == ids[None, :]
                distance = distance.masked_fill(self_mask, float("inf"))
                prior = torch.as_tensor(best_host[qb:qe], device=device)
                best = torch.topk(torch.cat((prior, distance), dim=1), k,
                                  dim=1, largest=False, sorted=False).values
                best_host[qb:qe] = best.cpu().numpy()
        if not np.isfinite(best_host).all():
            raise ValueError("a query has fewer than k nonself references")
        return best_host.max(axis=1).astype(np.float32, copy=False)
    rdev_all = torch.as_tensor(np.array(rrows, dtype=np.float32, copy=True), device=device) if resident else None
    rids_dev_all = torch.as_tensor(np.array(rids, dtype=np.int64, copy=True), device=device) if resident else None
    rnorm_all = (torch.linalg.vector_norm(rdev_all, ord=2, dim=1)
                 if resident and metric == "cosine" else None)
    for qb in range(0, nq, query_batch):
        qe = min(qb + query_batch, nq)
        qdev = torch.as_tensor(qcpu[qb:qe], device=device)
        qnorm = torch.sqrt((qdev * qdev).sum(dim=1, dtype=torch.float32))
        if metric == "cosine" and torch.any(qnorm == 0):
            raise ValueError("zero query vector is invalid for cosine distance")
        if resident and metric == "cosine" and torch.any(rnorm_all == 0):
            raise ValueError("zero reference vector is invalid for source cosine/distance normalization")
        best = torch.full((qe-qb, k), float("inf"), dtype=torch.float32, device=device)
        for rb in range(0, nr, reference_chunk_rows):
            re = min(rb + reference_chunk_rows, nr)
            rd = (rdev_all[rb:re] if resident else
                  torch.as_tensor(np.asarray(rrows[rb:re], dtype=np.float32), device=device))
            rn = (rnorm_all[rb:re] if resident and metric == "cosine" else
                  (torch.linalg.vector_norm(rd, ord=2, dim=1) if metric == "cosine" else
                   torch.ones(len(rd), dtype=torch.float32, device=device)))
            if metric == "cosine" and torch.any(rn == 0):
                raise ValueError("zero reference vector is invalid for cosine distance")
            distance = _cuda_distance(torch, qdev, rd, metric, qnorm, rn)
            if not torch.isfinite(distance).all():
                raise ValueError("nonfinite CUDA source distances")
            ids = (rids_dev_all[rb:re] if resident else
                   torch.as_tensor(np.asarray(rids[rb:re], dtype=np.int64), device=device))
            self_mask = torch.as_tensor(qids[qb:qe], device=device)[:, None] == ids[None, :]
            distance = distance.masked_fill(self_mask, float("inf"))
            merged = torch.cat((best, distance), dim=1)
            best = torch.topk(merged, k, dim=1, largest=False, sorted=False).values
        if not torch.isfinite(best).all():
            raise ValueError("a query has fewer than k nonself references")
        cutoffs[qb:qe] = best.max(dim=1).values.float().cpu().numpy()
    return cutoffs


def _cuda_elementwise_distance(torch, q, refs, metric):
    """Independent rowwise CUDA reduction used to audit the GEMM result."""
    if metric == "squared_l2":
        return ((refs - q[None, :]) ** 2).sum(dim=1, dtype=torch.float32)
    dot = (refs * q[None, :]).sum(dim=1, dtype=torch.float32)
    qnorm = torch.linalg.vector_norm(q)
    rnorm = torch.linalg.vector_norm(refs, ord=2, dim=1)
    similarity = torch.clamp(dot / (qnorm * rnorm), -1.0, 1.0)
    return 1.0 - similarity


def _audit_full_truth_scalar(torch, qrows, rrows, qids, rids, metric, k, truth,
                             query_indices, reference_chunk_rows, device):
    """Recompute full-role witnesses, streaming each tile once per pass."""
    offsets = truth["offsets"]
    source_ids = truth["ids"]
    source_weights = truth["weights"]
    query_indices = np.asarray(query_indices, dtype=np.int64)
    q_witness = torch.as_tensor(np.asarray(qrows[query_indices], dtype=np.float32), device=device)
    best = torch.full((len(query_indices), k), float("inf"), dtype=torch.float32, device=device)
    # First reference-outer pass: independent scalar distances, running top-k.
    for rb in range(0, len(rrows), reference_chunk_rows):
        re = min(rb + reference_chunk_rows, len(rrows))
        rd_host = np.asarray(rrows[rb:re], dtype=np.float32)
        if not np.isfinite(rd_host).all():
            raise ValueError("source reference vectors must be finite")
        rd = torch.as_tensor(np.array(rd_host, copy=True), device=device)
        ids = torch.as_tensor(np.array(rids[rb:re], dtype=np.int64, copy=True), device=device)
        for local, row in enumerate(query_indices):
            d = _cuda_elementwise_distance(torch, q_witness[local], rd, metric)
            d = d.masked_fill(ids == qids[row], float("inf"))
            best[local] = torch.topk(torch.cat((best[local], d)), k,
                                     largest=False, sorted=False).values
    cutoffs = best.max(dim=1).values.cpu().numpy().astype(np.float32)
    strict_counts = np.zeros(len(query_indices), dtype=np.int64)
    tie_counts = np.zeros(len(query_indices), dtype=np.int64)
    selected_ids = [[] for _ in query_indices]
    selected_ties = [[] for _ in query_indices]
    # Second reference-outer pass records all boundary members and flags.
    for rb in range(0, len(rrows), reference_chunk_rows):
        re = min(rb + reference_chunk_rows, len(rrows))
        rd_host = np.asarray(rrows[rb:re], dtype=np.float32)
        if not np.isfinite(rd_host).all():
            raise ValueError("source reference vectors must be finite")
        rd = torch.as_tensor(np.array(rd_host, copy=True), device=device)
        ids = torch.as_tensor(np.array(rids[rb:re], dtype=np.int64, copy=True), device=device)
        for local, row in enumerate(query_indices):
            d = _cuda_elementwise_distance(torch, q_witness[local], rd, metric)
            keep = ids != qids[row]
            strict = (d < float(cutoffs[local])) & keep
            ties = (d == float(cutoffs[local])) & keep
            match = (d <= float(cutoffs[local])) & keep
            strict_counts[local] += int(strict.sum().item())
            tie_counts[local] += int(ties.sum().item())
            if torch.any(match):
                selected_ids[local].append(ids[match].cpu().numpy().astype(np.int64, copy=False))
                selected_ties[local].append(ties[match].cpu().numpy())
    witnesses = []
    max_cutoff_delta = 0.0
    max_weight_l1 = 0.0
    exact_id_witnesses = 0
    for local, row in enumerate(query_indices):
        cutoff = float(cutoffs[local])
        strict_n, tie_n = int(strict_counts[local]), int(tie_counts[local])
        gpu_ids = np.concatenate(selected_ids[local]) if selected_ids[local] else np.empty(0, dtype=np.int64)
        gpu_ties = np.concatenate(selected_ties[local]) if selected_ties[local] else np.empty(0, dtype=bool)
        gpu_weights = np.ones(len(gpu_ids), dtype=np.float64)
        if tie_n <= 0 or strict_n >= k:
            raise AssertionError("scalar CUDA witness has invalid top-k boundary")
        gpu_weights[gpu_ties] = (k - strict_n) / tie_n
        lo, hi = offsets[row:row+2]
        production = {int(i): float(w) for i, w in zip(source_ids[lo:hi], source_weights[lo:hi])}
        scalar = {int(i): float(w) for i, w in zip(gpu_ids, gpu_weights)}
        same_ids = production.keys() == scalar.keys()
        if same_ids:
            weight_l1 = sum(abs(production[i] - scalar[i]) for i in production)
            max_weight_l1 = max(max_weight_l1, weight_l1)
        else:
            weight_l1 = float("inf")
        max_cutoff_delta = max(max_cutoff_delta, abs(float(truth["cutoff"][row]) - cutoff))
        exact_id_witnesses += int(same_ids)
        witnesses.append({"query_row": int(row), "production_cutoff": float(truth["cutoff"][row]),
                          "cuda_scalar_cutoff": cutoff, "cutoff_abs_delta": abs(float(truth["cutoff"][row]) - cutoff),
                          "strict_count": strict_n, "tie_count": tie_n,
                          "production_scalar_ids_exact": bool(same_ids), "fractional_weight_l1": weight_l1})
    if exact_id_witnesses != len(witnesses) or max_weight_l1 > 1e-12:
        raise RuntimeError("production CUDA GEMM CSR disagrees with full-reference elementwise CUDA scalar witnesses")
    return {"queries": witnesses, "exact_id_witnesses": exact_id_witnesses,
            "max_cutoff_abs_delta": max_cutoff_delta, "max_fractional_weight_l1": max_weight_l1,
            "passed": True, "arithmetic": "independent elementwise CUDA FP32 reductions over the full declared reference role"}


def _capture_streamed_reference_outer(torch, q, r, qi, ri, cutoffs, metric, k,
                                      query_batch, reference_chunk_rows, device):
    """Second exact pass for nonresident references, tiled reference-outer."""
    ids_parts_all = [[] for _ in range(len(q))]
    ties_parts_all = [[] for _ in range(len(q))]
    strict_counts = np.zeros(len(q), dtype=np.int64)
    tie_counts = np.zeros(len(q), dtype=np.int64)
    eligible_counts = np.zeros(len(q), dtype=np.int64)
    qdev_all = torch.as_tensor(q, device=device)
    qnorm_all = torch.sqrt((qdev_all * qdev_all).sum(dim=1, dtype=torch.float32))
    for rb in range(0, len(r), reference_chunk_rows):
        re = min(rb + reference_chunk_rows, len(r))
        rd_host = np.asarray(r[rb:re], dtype=np.float32)
        if not np.isfinite(rd_host).all():
            raise ValueError("source reference vectors must be finite")
        rd = torch.as_tensor(np.array(rd_host, copy=True), device=device)
        rn = (torch.linalg.vector_norm(rd, ord=2, dim=1) if metric == "cosine" else
              torch.ones(len(rd), dtype=torch.float32, device=device))
        if metric == "cosine" and torch.any(rn == 0):
            raise ValueError("zero reference vector is invalid for source cosine/distance normalization")
        rid_np = np.asarray(ri[rb:re], dtype=np.int64)
        rid = torch.as_tensor(np.array(rid_np, copy=True), device=device)
        for qb in range(0, len(q), query_batch):
            qe = min(qb + query_batch, len(q))
            qdev, qnorm = qdev_all[qb:qe], qnorm_all[qb:qe]
            d = _cuda_distance(torch, qdev, rd, metric, qnorm, rn)
            if not torch.isfinite(d).all():
                raise ValueError("nonfinite CUDA source distances")
            qid = torch.as_tensor(np.array(qi[qb:qe], copy=True), device=device)
            keep = qid[:, None] != rid[None, :]
            d = d.masked_fill(~keep, float("inf"))
            cutoff = torch.as_tensor(cutoffs[qb:qe], dtype=torch.float32, device=device)[:, None]
            match = (d <= cutoff) & keep
            strict = (d < cutoff) & keep
            ties = (d == cutoff) & keep
            eligible_counts[qb:qe] += keep.sum(dim=1).cpu().numpy().astype(np.int64)
            strict_counts[qb:qe] += strict.sum(dim=1).cpu().numpy().astype(np.int64)
            tie_counts[qb:qe] += ties.sum(dim=1).cpu().numpy().astype(np.int64)
            match_np = match.cpu().numpy()
            ties_np = ties.cpu().numpy()
            for local, global_q in enumerate(range(qb, qe)):
                row_match = match_np[local]
                if row_match.any():
                    ids_parts_all[global_q].append(rid_np[row_match].copy())
                    ties_parts_all[global_q].append(ties_np[local, row_match].copy())
    offsets = [0]
    out_ids, out_weights = [], []
    for qrow in range(len(q)):
        if (eligible_counts[qrow] < k or strict_counts[qrow] >= k or tie_counts[qrow] == 0):
            raise AssertionError("invalid streamed source top-k cutoff partition")
        ids = (np.concatenate(ids_parts_all[qrow]) if ids_parts_all[qrow]
               else np.empty(0, dtype=np.int64))
        ties = (np.concatenate(ties_parts_all[qrow]) if ties_parts_all[qrow]
                else np.empty(0, dtype=bool))
        weights = np.ones(len(ids), dtype=np.float64)
        weights[ties] = (k - strict_counts[qrow]) / tie_counts[qrow]
        if not np.isclose(weights.sum(), k, atol=1e-10, rtol=0):
            raise AssertionError("streamed CUDA truth weights do not sum to k")
        out_ids.append(ids); out_weights.append(weights); offsets.append(offsets[-1] + len(ids))
    return (np.asarray(offsets, dtype=np.int64),
            np.concatenate(out_ids) if out_ids else np.empty(0, dtype=np.int64),
            np.concatenate(out_weights) if out_weights else np.empty(0, dtype=np.float64),
            eligible_counts, strict_counts, tie_counts)


def build_truth_gpu(query_vectors, reference_vectors, query_ids, reference_ids,
                    metric: str, k: int = 15, device: str = "cuda",
                    query_batch: int = 32, reference_chunk_rows: int = 262144,
                    max_resident_reference_bytes: int = 12 * 1024**3,
                    audit_query_count: int = 16, audit_reference_count: int = 4096,
                    global_audit_query_count: int = 4):
    """Build complete fractional-tie CSR truth using exact exhaustive CUDA.

    GPU output follows the declared FP32 GEMM arithmetic, independent of any
    ANN or candidate restriction. All source cutoff ties are retained. CPU
    FP64 scalar distance witnesses are attached to the receipt metadata.
    """
    try:
        import torch
    except ImportError as exc:
        raise RuntimeError("PyTorch is required for the CUDA truth backend") from exc
    try:
        from basemap.run_controller import require_active_lease
        lease = require_active_lease()
    except Exception as exc:
        raise RuntimeError("CUDA truth backend requires an active benchmark GPU lease") from exc
    # Query arrays are small enough to materialize; reference inputs may be
    # role-indexed source views whose __getitem__ materializes only a tile.
    q = np.asarray(query_vectors, dtype=np.float32)
    r = reference_vectors
    qi, ri = np.asarray(query_ids), np.asarray(reference_ids)
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    if not torch.cuda.is_available() or not str(device).startswith("cuda"):
        raise RuntimeError("CUDA truth requested but CUDA is not available")
    if q.ndim != 2 or r.ndim != 2 or q.shape[1] != r.shape[1]:
        raise ValueError("query/reference source vectors must be 2D with matching dimensions")
    if qi.shape != (len(q),) or ri.shape != (len(r),) or qi.dtype.kind not in "iu" or ri.dtype.kind not in "iu":
        raise ValueError("stable integer IDs must align with source vectors")
    qi, ri = qi.astype(np.int64, copy=False), ri.astype(np.int64, copy=False)
    if len(np.unique(ri)) != len(ri):
        raise ValueError("reference stable IDs must be unique")
    if not np.isfinite(q).all():
        raise ValueError("source query vectors must be finite")
    if k <= 0 or len(r) < k or query_batch <= 0 or reference_chunk_rows <= 0:
        raise ValueError("invalid k or tile dimensions")
    resident_bytes = int(len(r) * q.shape[1] * np.dtype(np.float32).itemsize)
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
    torch.use_deterministic_algorithms(True)
    dev = torch.device(device)
    torch.cuda.reset_peak_memory_stats()
    started = time.monotonic()
    cutoffs = _truth_cutoff_gpu(torch, q, r, qi, ri, metric, k,
                                query_batch, reference_chunk_rows, dev,
                                max_resident_reference_bytes)
    # Rerun the exact GEMM tiles and retain every exact FP32 cutoff tie.
    resident = resident_bytes <= max_resident_reference_bytes
    if resident:
        r_host = np.asarray(r, dtype=np.float32)
        if not np.isfinite(r_host).all():
            raise ValueError("source reference vectors must be finite")
        rdev_all = torch.as_tensor(np.array(r_host, copy=True), device=dev)
    else:
        rdev_all = None
    rids_dev_all = torch.as_tensor(np.array(ri, dtype=np.int64, copy=True), device=dev) if resident else None
    rnorm_all = (torch.linalg.vector_norm(rdev_all, ord=2, dim=1)
                 if resident and metric == "cosine" else None)
    offsets = [0]
    out_ids, out_weights = [], []
    eligible_counts = np.empty(len(q), dtype=np.int64)
    strict_counts = np.empty(len(q), dtype=np.int64)
    tie_counts = np.empty(len(q), dtype=np.int64)
    if resident:
        for qb in range(0, len(q), query_batch):
            qe = min(qb + query_batch, len(q))
            qdev = torch.as_tensor(np.asarray(q[qb:qe], dtype=np.float32), device=dev)
            qnorm = torch.sqrt((qdev * qdev).sum(dim=1, dtype=torch.float32))
            rows_ids_parts = [[] for _ in range(qe-qb)]
            rows_ties_parts = [[] for _ in range(qe-qb)]
            strict_n = np.zeros(qe-qb, dtype=np.int64)
            tie_n = np.zeros(qe-qb, dtype=np.int64)
            eligible_n = np.zeros(qe-qb, dtype=np.int64)
            qids_dev = torch.as_tensor(qi[qb:qe], device=dev)
            for rb in range(0, len(r), reference_chunk_rows):
                re = min(rb + reference_chunk_rows, len(r))
                rd = rdev_all[rb:re]
                rn = (rnorm_all[rb:re] if metric == "cosine" else
                      torch.ones(len(rd), dtype=torch.float32, device=dev))
                rid = rids_dev_all[rb:re]
                d = _cuda_distance(torch, qdev, rd, metric, qnorm, rn)
                if not torch.isfinite(d).all():
                    raise ValueError("nonfinite CUDA source distances")
                keep = qids_dev[:, None] != rid[None, :]
                d = d.masked_fill(~keep, float("inf"))
                eligible_n += keep.sum(dim=1).cpu().numpy().astype(np.int64)
                cutoff = torch.as_tensor(cutoffs[qb:qe], dtype=torch.float32, device=dev)[:, None]
                match = (d <= cutoff) & keep
                strict = (d < cutoff) & keep
                ties = (d == cutoff) & keep
                strict_n += strict.sum(dim=1).cpu().numpy().astype(np.int64)
                tie_n += ties.sum(dim=1).cpu().numpy().astype(np.int64)
                for local in range(qe-qb):
                    if torch.any(match[local]):
                        rows_ids_parts[local].append(rid[match[local]].cpu().numpy().astype(np.int64, copy=False))
                        rows_ties_parts[local].append(ties[local, match[local]].cpu().numpy())
            for local, global_q in enumerate(range(qb, qe)):
                ids_parts, ties_parts = rows_ids_parts[local], rows_ties_parts[local]
                if eligible_n[local] < k or strict_n[local] >= k or tie_n[local] == 0:
                    raise AssertionError("invalid source top-k cutoff partition")
                ids = np.concatenate(ids_parts) if ids_parts else np.empty(0, dtype=np.int64)
                ties = np.concatenate(ties_parts) if ties_parts else np.empty(0, dtype=bool)
                weights = np.ones(len(ids), dtype=np.float64)
                weights[ties] = (k - strict_n[local]) / tie_n[local]
                if not np.isclose(weights.sum(), k, atol=1e-10, rtol=0):
                    raise AssertionError("CUDA truth weights do not sum to k")
                out_ids.append(ids); out_weights.append(weights); offsets.append(offsets[-1] + len(ids))
                eligible_counts[global_q] = eligible_n[local]
                strict_counts[global_q] = strict_n[local]
                tie_counts[global_q] = tie_n[local]
    else:
        (offsets_array, ids_array, weights_array, eligible_counts,
         strict_counts, tie_counts) = _capture_streamed_reference_outer(
             torch, q, r, qi, ri, cutoffs, metric, k, query_batch,
             reference_chunk_rows, dev)
        offsets = offsets_array.tolist()
        out_ids = [ids_array]
        out_weights = [weights_array]

    # Real CUDA scalar audit: on fixed witnesses, recompute every candidate
    # distance by elementwise reduction (no GEMM), then compare full top-k ID
    # sets and fractional weights. A second FP64 CPU witness checks the same
    # rows to expose near-cutoff numerical sensitivity.
    audit_nq = min(audit_query_count, len(q))
    audit_qids = np.unique(np.linspace(0, len(q)-1, audit_nq).astype(np.int64)) if audit_nq else np.empty(0, np.int64)
    scalar_pass = 0
    max_abs_distance_error = 0.0
    scalar_id_exact = True
    cpu_fp64_id_exact = True
    for row in audit_qids:
        qg = torch.as_tensor(np.asarray(q[row], dtype=np.float32), device=dev)
        candidate_n = min(len(r), audit_reference_count)
        rg = (rdev_all[:candidate_n] if resident else
              torch.as_tensor(np.asarray(r[:candidate_n], dtype=np.float32), device=dev))
        audit_ids = ri[:candidate_n]
        eligible = audit_ids != qi[row]
        if metric == "squared_l2":
            scalar_dist = ((rg - qg[None, :]) ** 2).sum(dim=1, dtype=torch.float32)
        else:
            dot = (rg * qg[None, :]).sum(dim=1, dtype=torch.float32)
            qn = torch.sqrt((qg*qg).sum(dtype=torch.float32))
            rn = torch.sqrt((rg*rg).sum(dim=1, dtype=torch.float32))
            scalar_dist = 1.0 - torch.clamp(dot / (qn * rn), -1.0, 1.0)
        gemm_dist = _cuda_distance(torch, qg[None, :], rg, metric,
                                   torch.sqrt((qg*qg).sum(dtype=torch.float32))[None],
                                   torch.sqrt((rg*rg).sum(dim=1, dtype=torch.float32)))[0]
        max_abs_distance_error = max(max_abs_distance_error,
                                     float(torch.max(torch.abs(scalar_dist-gemm_dist)).item()))
        scalar_cpu = scalar_dist.cpu().numpy()[eligible]
        gemm_cpu = gemm_dist.cpu().numpy()[eligible]
        local_ids = audit_ids[eligible]
        if len(local_ids) < k:
            continue
        def tied_top_ids(dist):
            cutoff = np.partition(dist, k - 1)[k - 1]
            return set(local_ids[dist <= cutoff].tolist())
        scalar_ids = tied_top_ids(scalar_cpu)
        gemm_ids = tied_top_ids(gemm_cpu)
        scalar_id_exact &= scalar_ids == gemm_ids
        # Independent CPU FP64 reference for the sampled source subpopulation.
        q64 = np.asarray(q[row], dtype=np.float64)
        r64 = np.asarray(r[:candidate_n], dtype=np.float64)[eligible]
        if metric == "squared_l2":
            cpu64 = np.sum((r64-q64[None, :])**2, axis=1, dtype=np.float64)
        else:
            dot64 = np.sum(r64*q64[None, :], axis=1, dtype=np.float64)
            norm64 = np.linalg.norm(r64, axis=1) * np.linalg.norm(q64)
            cpu64 = 1.0 - np.clip(dot64/norm64, -1.0, 1.0)
        if metric == "cosine":
            # Match the declared physical cosine distance, including exact
            # duplicate vectors whose FP64 dot/norm ratio may round above 1.
            cpu64 = 1.0 - np.clip(1.0 - cpu64, -1.0, 1.0)
        cpu64_ids = tied_top_ids(cpu64)
        cpu_fp64_id_exact &= scalar_ids == cpu64_ids
        scalar_pass += 1
    if not scalar_id_exact:
        raise RuntimeError("CUDA GEMM top-k IDs disagree with actual CUDA elementwise scalar audit")

    truth = {
        "offsets": np.asarray(offsets, dtype=np.int64),
        "ids": np.concatenate(out_ids) if out_ids else np.empty(0, dtype=np.int64),
        "weights": np.concatenate(out_weights) if out_weights else np.empty(0, dtype=np.float64),
        "eligible_counts": eligible_counts,
        "cutoff": cutoffs.astype(np.float32),
        "k": int(k), "metric": metric,
        "backend": "pytorch-cuda-fp32-gemm-tf32-disabled",
        "distance_arithmetic": "FP32 matmul dot; explicit FP32 norms; cosine=1-dot/(norms); squared_l2=norm2+norm2-2dot clipped at zero",
        "tie_policy": "exact-float32-distance-equality; all cutoff-tied-stable-IDs-retained; fractional-boundary-mass",
        "query_ids_sha256": array_sha256(qi),
        "reference_ids_sha256": array_sha256(ri),
        "reference_ids_set_sha256": array_sha256(np.sort(ri)),
        "cuda_receipt": {
            "device": str(dev), "torch_version": torch.__version__,
            "cuda_version": torch.version.cuda, "tf32": False,
            "cublas_workspace_config": os.environ["CUBLAS_WORKSPACE_CONFIG"],
            "deterministic_algorithms": True,
            "lease_controller_id": lease.get("controller_id"),
            "query_batch": int(query_batch), "reference_chunk_rows": int(reference_chunk_rows),
            "resident_reference_bytes": resident_bytes,
            "reference_traversal": "resident-query-outer" if resident else "streamed-reference-outer",
            "scalar_audit": {"witness_queries": audit_qids.tolist(), "passed": scalar_pass,
                              "cuda_elementwise_topk_id_exact": bool(scalar_id_exact),
                              "cpu_fp64_subset_topk_id_exact": bool(cpu_fp64_id_exact),
                              "max_gemm_vs_elementwise_distance_abs_error": max_abs_distance_error,
                              "scope": "top-k ID sets from actual CUDA elementwise reduction, tiled CUDA GEMM, and a CPU FP64 oracle; CPU/GPU arithmetic may differ on numerically ambiguous boundaries"},
            "seconds": time.monotonic()-started,
            "cuda_peak_memory_allocated_bytes": int(torch.cuda.max_memory_allocated()),
            "cuda_peak_memory_reserved_bytes": int(torch.cuda.max_memory_reserved()),
        }
    }
    global_n = min(int(global_audit_query_count), len(q))
    global_rows = (np.unique(np.linspace(0, len(q)-1, global_n).astype(np.int64))
                   if global_n else np.empty(0, dtype=np.int64))
    global_witness = _audit_full_truth_scalar(
        torch, q, r, qi, ri, metric, k, truth, global_rows,
        reference_chunk_rows, dev)
    truth["cuda_receipt"]["global_scalar_witnesses"] = global_witness
    return truth
