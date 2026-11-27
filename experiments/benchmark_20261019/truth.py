"""Exact exhaustive source-space top-15 truth for benchmark 2026-10-19.

Truth is stored as CSR. Every reference ID tied at the kth source distance is
retained; its fractional mass makes the total truth mass exactly ``k``.
Distances follow the declared float32 arithmetic convention. This module is
deliberately small and independent of campaign-specific loaders.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np


def source_distances(query: np.ndarray, refs: np.ndarray, metric: str) -> np.ndarray:
    """Return float32 source distances using one explicit arithmetic path."""
    q = np.asarray(query, dtype=np.float32)
    r = np.asarray(refs, dtype=np.float32)
    if metric == "squared_l2":
        delta = np.subtract(r, q[None, :], dtype=np.float32)
        distance = np.sum(delta * delta, axis=1, dtype=np.float32)
        if np.any(~np.isfinite(distance)):
            raise ValueError("source vectors or squared-L2 distances are nonfinite")
        return distance
    if metric == "cosine":
        dot = np.sum(r * q[None, :], axis=1, dtype=np.float32)
        qnorm = np.sqrt(np.sum(q * q, dtype=np.float32), dtype=np.float32)
        rnorm = np.sqrt(np.sum(r * r, axis=1, dtype=np.float32), dtype=np.float32)
        denom = qnorm * rnorm
        sim = np.divide(dot, denom, out=np.full_like(dot, np.nan), where=denom != 0)
        # Cosine distance is clipped to its mathematical range. Inputs with a
        # zero vector are invalid for cosine truth instead of silently ranked.
        if np.any(~np.isfinite(sim)):
            raise ValueError("cosine source metric does not accept zero/nonfinite vectors")
        return np.subtract(np.float32(1), np.clip(sim, -1, 1), dtype=np.float32)
    raise ValueError(f"unsupported source metric: {metric!r}")


def _validate(query_vectors, reference_vectors, query_ids, reference_ids, k):
    q = np.asanyarray(query_vectors)
    r = np.asanyarray(reference_vectors)
    qi = np.asanyarray(query_ids)
    ri = np.asanyarray(reference_ids)
    if q.ndim != 2 or r.ndim != 2 or q.shape[1] != r.shape[1]:
        raise ValueError("query/reference source vectors must be 2D with matching dimensions")
    if not np.isfinite(q).all():
        raise ValueError("source query vectors must be finite")
    if qi.ndim != 1 or ri.ndim != 1 or len(qi) != len(q) or len(ri) != len(r):
        raise ValueError("stable ID arrays must match their vector row counts")
    if qi.dtype.kind not in "iu" or ri.dtype.kind not in "iu":
        raise TypeError("stable IDs must be integer arrays")
    if len(np.unique(ri)) != len(ri):
        raise ValueError("reference stable IDs must be unique")
    if not (1 <= k <= len(r)):
        raise ValueError("k must be between 1 and the reference count")
    return q, r, qi.astype(np.int64, copy=False), ri.astype(np.int64, copy=False)


def build_truth(query_vectors, reference_vectors, query_ids, reference_ids,
                metric: str, k: int = 15, chunk_rows: int = 65536):
    """Build exact CSR truth while streaming references for each query.

    Self is excluded by stable ID, even when the same vector appears under a
    different ID. All exact FP32 cutoff ties are retained and fractionally
    weighted. The returned IDs are stable IDs, not positional indices.
    """
    q, r, qi, ri = _validate(query_vectors, reference_vectors, query_ids, reference_ids, k)
    if chunk_rows <= 0:
        raise ValueError("chunk_rows must be positive")
    offsets = [0]
    all_ids: list[np.ndarray] = []
    all_weights: list[np.ndarray] = []
    eligible_counts = np.empty(len(q), dtype=np.int64)
    cutoff_values = np.empty(len(q), dtype=np.float32)

    for row, query in enumerate(q):
        best = np.empty(0, dtype=np.float32)
        eligible = 0
        for begin in range(0, len(r), chunk_rows):
            end = min(begin + chunk_rows, len(r))
            keep = ri[begin:end] != qi[row]
            if not keep.any():
                continue
            d = source_distances(query, r[begin:end][keep], metric)
            eligible += len(d)
            best = np.concatenate((best, d))
            if len(best) > k:
                best = np.partition(best, k - 1)[:k]
        if eligible < k:
            raise ValueError(f"query {row} has only {eligible} nonself references; need {k}")
        cutoff = np.partition(best, k - 1)[k - 1]
        cutoff_values[row] = cutoff
        eligible_counts[row] = eligible

        ids_parts = []
        tie_parts = []
        strict_count = 0
        tie_count = 0
        for begin in range(0, len(r), chunk_rows):
            end = min(begin + chunk_rows, len(r))
            keep = ri[begin:end] != qi[row]
            local_ids = ri[begin:end][keep]
            d = source_distances(query, r[begin:end][keep], metric)
            match = d <= cutoff
            if match.any():
                ids_parts.append(local_ids[match])
                tie_parts.append(d[match] == cutoff)
                strict_count += int(np.count_nonzero(d < cutoff))
                tie_count += int(np.count_nonzero(d == cutoff))
        if strict_count >= k or tie_count == 0:
            raise AssertionError("invalid top-k cutoff partition")
        ids = np.concatenate(ids_parts).astype(np.int64, copy=False)
        # Preserve every tied ID; deterministic reference order makes artifacts
        # stable under repeated scoring with the same input ordering.
        weights = np.ones(len(ids), dtype=np.float64)
        tie = np.concatenate(tie_parts)
        weights[tie] = (k - strict_count) / tie_count
        if not np.isclose(weights.sum(), k, rtol=0, atol=1e-12):
            raise AssertionError("source truth weights do not sum to k")
        all_ids.append(ids)
        all_weights.append(weights)
        offsets.append(offsets[-1] + len(ids))

    return {
        "offsets": np.asarray(offsets, dtype=np.int64),
        "ids": np.concatenate(all_ids) if all_ids else np.empty(0, dtype=np.int64),
        "weights": np.concatenate(all_weights) if all_weights else np.empty(0, dtype=np.float64),
        "eligible_counts": eligible_counts,
        "cutoff": cutoff_values,
        "k": int(k),
        "metric": metric,
        "backend": "numpy-cpu-fp32",
        "distance_arithmetic": "numpy-float32-explicit-squared-l2-or-cosine",
        "tie_policy": "exact-float32-distance-equality; all cutoff-tied-stable-IDs-retained; fractional-boundary-mass",
        "query_ids_sha256": array_sha256(qi),
        "reference_ids_sha256": array_sha256(ri),
        "reference_ids_set_sha256": array_sha256(np.sort(ri)),
    }


def array_sha256(array: np.ndarray) -> str:
    a = np.ascontiguousarray(array)
    h = hashlib.sha256()
    h.update(str(a.dtype).encode())
    h.update(json.dumps(a.shape).encode())
    h.update(memoryview(a).cast("B"))
    return h.hexdigest()


def save_truth(truth: dict, folder: str | Path) -> dict:
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    files = {}
    for name, key in (("offsets.i64.npy", "offsets"), ("ids.i64.npy", "ids"),
                      ("weights.f64.npy", "weights"), ("eligible-counts.i64.npy", "eligible_counts"),
                      ("source-cutoff.f32.npy", "cutoff")):
        path = folder / name
        np.save(path, truth[key], allow_pickle=False)
        files[name] = file_sha256(path)
    metadata = {k: v for k, v in truth.items() if k not in {"offsets", "ids", "weights", "eligible_counts", "cutoff"}}
    metadata["files_sha256"] = files
    (folder / "truth.json").write_text(json.dumps(metadata, indent=2, sort_keys=True) + "\n")
    return metadata


def file_sha256(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()
