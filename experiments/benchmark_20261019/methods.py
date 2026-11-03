"""Frozen baseline recipes and graph adapters for the 2026-10-19 benchmark."""

from __future__ import annotations

import hashlib
from typing import Any

import numpy as np


UMAP_VERSION = "0.6.0"
GRAPH_K = 15


def recipe(method: str, *, dimension: int | None = None, seed: int = 42,
           n_epochs: int | None = None) -> dict[str, Any]:
    """Return the benchmark's matched-graph UMAP recipe.

    Source graphs contain 15 non-self neighbors. The self column makes the
    UMAP API's requested neighbor count 16 while preserving those 15 edges.
    """
    if method not in {"U2-d", "U2-n60", "U3-d"}:
        raise ValueError(f"unknown baseline method: {method}")
    dimension_from_name = 3 if method == "U3-d" else 2
    if dimension is None:
        dimension = dimension_from_name
    if dimension != dimension_from_name:
        raise ValueError(f"{method} requires dimension={dimension_from_name}")
    return {
        "method": method,
        "implementation": "umap-learn",
        "version_required": UMAP_VERSION,
        "dimension": dimension,
        "n_neighbors": GRAPH_K + 1,
        "source_nonself_neighbors": GRAPH_K,
        # `vectors` is still N×D even when precomputed_knn is supplied. UMAP
        # uses metric during spectral/component operations, so preserve the
        # source-space cosine metric instead of mislabeling vectors as a matrix.
        "metric": "cosine",
        "min_dist": 0.1,
        "spread": 1.0,
        "negative_sample_rate": 60 if method == "U2-n60" else 5,
        "random_state": seed,
        "transform_seed": seed,
        "n_epochs": n_epochs,
        "init": "spectral",
        "graph_contract": "prepend_self_index_and_zero_distance",
    }


def array_sha256(array: np.ndarray) -> str:
    a = np.ascontiguousarray(array)
    return hashlib.sha256(memoryview(a).cast("B")).hexdigest()


def _cosine_distance_rows(vectors: np.ndarray, indices: np.ndarray,
                          batch_rows: int = 8192) -> np.ndarray:
    vectors = np.asarray(vectors)
    indices = np.asarray(indices)
    norms = np.linalg.norm(vectors.astype(np.float64), axis=1)
    if not np.isfinite(norms).all() or np.any(norms == 0):
        raise ValueError("cosine graph reconstruction requires finite nonzero vectors")
    result = np.empty(indices.shape, dtype=np.float32)
    for start in range(0, len(indices), batch_rows):
        end = min(start + batch_rows, len(indices))
        qids = np.arange(start, end, dtype=np.int64)[:, None]
        q = vectors[qids].astype(np.float64)
        r = vectors[indices[start:end]].astype(np.float64)
        denom = norms[qids] * norms[indices[start:end]]
        sim = np.einsum("bkd,bkd->bk", q, r, optimize=True) / denom
        result[start:end] = (1.0 - np.clip(sim, -1.0, 1.0)).astype(np.float32)
    return result


def adapt_graph(vectors: np.ndarray, indices: np.ndarray,
                distances: np.ndarray | None = None, *,
                distance_kind: str = "cosine", batch_rows: int = 8192,
                unit_norm_verified: bool = False
                ) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Return UMAP precomputed kNN arrays with self at column zero.

    `indices` must contain exactly 15 self-excluded graph neighbors. Distances
    may be absent for cosine graphs, squared Euclidean on unit vectors, or
    cosine distance. IDs refer to rows in `vectors`.
    """
    vectors = np.asarray(vectors)
    indices = np.asarray(indices)
    if vectors.ndim != 2 or indices.shape != (len(vectors), GRAPH_K):
        raise ValueError(f"expected vectors (n,d) and indices (n,{GRAPH_K})")
    if not np.issubdtype(indices.dtype, np.integer):
        raise ValueError("neighbor indices must be integer")
    if np.any(indices < 0) or np.any(indices >= len(vectors)):
        raise ValueError("neighbor index outside training rows")
    if np.any(indices == np.arange(len(vectors))[:, None]):
        raise ValueError("input graph must exclude self")
    if np.any(np.diff(np.sort(indices.astype(np.int64), axis=1), axis=1) == 0):
        raise ValueError("input graph contains duplicate neighbors")
    if distances is None:
        if distance_kind != "cosine":
            raise ValueError("missing distances can only be reconstructed as cosine")
        nonself_dist = _cosine_distance_rows(vectors, indices, batch_rows)
        conversion = "recomputed_cosine_from_source_vectors"
    else:
        distances = np.asarray(distances)
        if distances.shape != indices.shape:
            raise ValueError("graph distance shape does not match indices")
        if distance_kind == "cosine":
            nonself_dist = distances.astype(np.float32, copy=True)
            conversion = "identity_cosine_distance"
        elif distance_kind == "squared_euclidean_unit":
            if not unit_norm_verified:
                raise ValueError("unit-normalized squared-distance conversion requires a normalization audit")
            sample = np.unique(np.linspace(0, len(vectors) - 1, min(2048, len(vectors)), dtype=np.int64))
            sample_norms = np.linalg.norm(np.asarray(vectors[sample], dtype=np.float64), axis=1)
            norm_error = float(np.max(np.abs(sample_norms - 1.0)))
            if not np.isfinite(norm_error) or norm_error > 0.02:
                raise ValueError(f"unit-vector norm audit failed (maximum absolute error {norm_error})")
            nonself_dist = (distances.astype(np.float32) * 0.5)
            conversion = "squared_euclidean_on_unit_vectors_divided_by_2"
        else:
            raise ValueError(f"unsupported graph distance kind: {distance_kind}")
    if not np.isfinite(nonself_dist).all() or np.any(nonself_dist < 0):
        raise ValueError("graph distances must be finite and nonnegative")
    if np.any(np.diff(nonself_dist, axis=1) < -2e-6):
        raise ValueError("graph neighbors must be sorted by nondecreasing distance")
    self_ids = np.arange(len(vectors), dtype=np.int32)[:, None]
    knn_indices = np.concatenate([self_ids, indices.astype(np.int32, copy=False)], axis=1)
    knn_distances = np.concatenate([
        np.zeros((len(vectors), 1), dtype=np.float32), nonself_dist
    ], axis=1)
    if not np.array_equal(knn_indices[:, 0], self_ids[:, 0]):
        raise AssertionError("self index adapter failure")
    return knn_indices, knn_distances, {
        "input_k": GRAPH_K,
        "umap_k": GRAPH_K + 1,
        "distance_kind": distance_kind,
        "distance_conversion": conversion,
        "unit_norm_max_abs_error": norm_error if distance_kind == "squared_euclidean_unit" and distances is not None else None,
        "self_column_zero_count": int(len(vectors)),
        "indices_sha256": array_sha256(knn_indices),
        "distances_sha256": array_sha256(knn_distances),
    }


def umap_source_identity() -> dict[str, str]:
    """Identify the installed pinned UMAP implementation and primary modules."""
    import umap
    import umap.umap_ as umap_impl
    from umap import layouts

    source_root = __import__("pathlib").Path(umap.__file__).parent
    source_hash = hashlib.sha256()
    for path in sorted(source_root.rglob("*.py")):
        source_hash.update(str(path.relative_to(source_root)).encode())
        source_hash.update(path.read_bytes())

    return {
        "version": str(getattr(umap, "__version__", "unknown")),
        "package": str(umap.__file__),
        "umap_module_sha256": hashlib.sha256(open(umap_impl.__file__, "rb").read()).hexdigest(),
        "layout_module_sha256": hashlib.sha256(open(layouts.__file__, "rb").read()).hexdigest(),
        "all_python_sources_sha256": source_hash.hexdigest(),
    }
