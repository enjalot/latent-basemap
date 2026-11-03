"""Host-resident cuVS graph with native overlapping-cluster batching.

The CAGRA/NN-Descent build and exact qualification run under the benchmark
controller's inherited GPU lease. The final graph is reranked by FP32 cosine
distance, so cuVS candidate ordering and distances never become UMAP input.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import resource
import sys
import time
import traceback

# These must be set before CuPy/cuVS initialize CUDA math libraries.
os.environ.setdefault("NVIDIA_TF32_OVERRIDE", "0")
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np

HERE = Path(__file__).resolve().parent


def _sha_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _json(path: Path, obj: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(obj, indent=2, sort_keys=True, allow_nan=False) + "\n")
    temp.replace(path)


def rerank_candidates_numpy(vectors: np.ndarray, candidates: np.ndarray,
                            k: int = 15) -> tuple[np.ndarray, np.ndarray]:
    """Exact FP32 cosine rerank of a small candidate graph; useful for fixtures."""
    x = np.asarray(vectors, dtype=np.float32)
    c = np.asarray(candidates)
    if x.ndim != 2 or c.ndim != 2 or c.shape[0] != len(x):
        raise ValueError("vectors and candidates must have compatible row counts")
    if c.dtype.kind not in "iu" or np.any(c < 0) or np.any(c >= len(x)):
        raise ValueError("candidate IDs must be valid integer row indices")
    if k <= 0 or c.shape[1] < k + 1:
        raise ValueError("candidate width must include k neighbors plus possible self")
    norm = np.linalg.norm(x, axis=1, keepdims=True)
    if np.any(norm == 0) or not np.isfinite(norm).all():
        raise ValueError("cosine graph requires finite nonzero vectors")
    unit = x / norm
    ids = np.full((len(x), k), -1, dtype=np.int32)
    distances = np.empty((len(x), k), dtype=np.float32)
    for row in range(len(x)):
        cand = np.unique(c[row].astype(np.int64))
        cand = cand[cand != row]
        if len(cand) < k:
            raise ValueError(f"row {row} has fewer than k distinct non-self candidates")
        cosine = unit[cand] @ unit[row]
        order = np.argsort(-cosine, kind="stable")[:k]
        ids[row] = cand[order].astype(np.int32)
        distances[row] = 1.0 - cosine[order]
    return ids, distances


def audit_exact_sample_numpy(vectors: np.ndarray, graph: np.ndarray,
                             query_rows: np.ndarray, k: int = 15) -> dict[str, object]:
    """Exhaustive exact FP32 cosine top-k with fractional boundary ties."""
    x = np.asarray(vectors, dtype=np.float32)
    g = np.asarray(graph)
    qrows = np.asarray(query_rows, dtype=np.int64)
    if g.shape != (len(x), k):
        raise ValueError("graph shape does not match (n,k)")
    norm = np.linalg.norm(x, axis=1, keepdims=True)
    unit = x / norm
    recall = []
    for q in qrows:
        scores = unit @ unit[q]
        scores[q] = -np.inf
        threshold = np.partition(scores, len(scores) - k)[len(scores) - k]
        greater = scores > threshold
        tied = scores == threshold
        ids = g[q]
        strict_hits = int(greater[ids].sum())
        tied_hits = int(tied[ids].sum())
        boundary_slots = k - int(greater.sum())
        recall.append((strict_hits + tied_hits * boundary_slots / int(tied.sum())) / k)
    values = np.asarray(recall, dtype=np.float64)
    return {"queries": int(len(values)), "mean_recall_at_k": float(values.mean()),
            "p10_recall_at_k": float(np.quantile(values, 0.10)),
            "minimum_recall_at_k": float(values.min()),
            "fractional_boundary_ties": True, "k": k}


def _exact_sample_gpu(cp, data, graph, query_rows: np.ndarray, k: int,
                      tile_rows: int = 131072) -> dict[str, object]:
    """Brute-force exact source neighbors for sampled rows on the GPU."""
    graph = np.asarray(graph)
    values = []
    for q in query_rows:
        query = data[int(q)]
        running_scores = cp.empty((0,), dtype=cp.float32)
        running_ids = cp.empty((0,), dtype=cp.int32)
        for begin in range(0, len(data), tile_rows):
            end = min(begin + tile_rows, len(data))
            scores = data[begin:end] @ query
            if begin <= q < end:
                scores[int(q) - begin] = -cp.inf
            ids = cp.arange(begin, end, dtype=cp.int32)
            local_k = min(k, len(scores))
            take = cp.argpartition(scores, len(scores) - local_k)[-local_k:]
            running_scores = cp.concatenate([running_scores, scores[take]])
            running_ids = cp.concatenate([running_ids, ids[take]])
            keep = min(k, len(running_scores))
            top = cp.argpartition(running_scores, len(running_scores) - keep)[-keep:]
            running_scores = running_scores[top]
            running_ids = running_ids[top]
        order = cp.argsort(running_scores)[::-1]
        exact_scores = cp.asnumpy(running_scores[order]).astype(np.float32)
        threshold = exact_scores[k - 1]
        chosen = np.asarray(graph[int(q)], dtype=np.int64)
        if chosen.shape != (k,) or np.any(chosen < 0) or np.any(chosen >= len(data)):
            raise ValueError(f"invalid candidate graph row {q}")
        # Count all strict and boundary ties over the full support. Candidate
        # scores are read from these exact same tiled GEMM results, avoiding a
        # differently rounded GEMV for the graph IDs.
        candidate_scores = np.empty(k, dtype=np.float32)
        tie_total = 0
        strict_total = 0
        for begin in range(0, len(data), tile_rows):
            end = min(begin + tile_rows, len(data))
            s = cp.asnumpy(data[begin:end] @ query)
            if begin <= q < end:
                s[int(q) - begin] = -np.inf
            tie_total += int(np.count_nonzero(s == threshold))
            strict_total += int(np.count_nonzero(s > threshold))
            in_tile = (chosen >= begin) & (chosen < end)
            candidate_scores[in_tile] = s[chosen[in_tile] - begin]
        # Candidate IDs above threshold contribute full mass; boundary entries
        # share the remaining slots uniformly, preserving fractional ties.
        cand_scores = candidate_scores
        above = int(np.count_nonzero(cand_scores > threshold))
        on_boundary = int(np.count_nonzero(cand_scores == threshold))
        slots = max(0, k - strict_total)
        values.append((above + on_boundary * slots / max(tie_total, 1)) / k)
    arr = np.asarray(values, dtype=np.float64)
    return {"queries": int(len(arr)), "mean_recall_at_15": float(arr.mean()),
            "p10_recall_at_15": float(np.quantile(arr, .10)),
            "minimum_recall_at_15": float(arr.min()), "fractional_boundary_ties": True,
            "method": "exhaustive FP32 cosine dot products against full support"}


def build(spec_path: str) -> dict[str, object]:
    # This must run before importing cupy/cuvs, since import can initialize CUDA.
    sys.path.insert(0, str(HERE.parents[1]))
    from basemap.run_controller import require_active_lease
    lease = require_active_lease()
    started_utc = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    started = time.monotonic()
    spec_file = Path(spec_path).resolve()
    spec = json.loads(spec_file.read_text())
    if spec.get('required_host_qualification'):
        qualified = json.loads(Path(spec['required_host_qualification']).read_text())
        assert qualified['status'] == 'passed'
        assert qualified['core']['sha256'] == _sha_file(Path(__file__))
    import cupy as cp
    from cuvs.neighbors import nn_descent
    memory_cap = int(spec.get("gpu_memory_cap_bytes", 24 * 1024 ** 3))
    cp.get_default_memory_pool().set_limit(size=memory_cap)

    out = Path(spec["output_dir"]).resolve()
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"output directory must be empty: {out}")
    out.mkdir(parents=True, exist_ok=True)
    receipt_path = out / "graph_receipt.json"
    try:
        src = Path(spec["inputs"]["train_vectors"]).resolve()
        gather_receipt_binding = None
        if spec.get("gather_receipt_path"):
            gather_path = Path(spec["gather_receipt_path"]).resolve()
            gather_receipt = json.loads(gather_path.read_text())
            if gather_receipt.get("status") != "complete":
                raise ValueError("source gather receipt is not complete")
            if gather_receipt.get("output", {}).get("path") != str(src):
                raise ValueError("graph vectors do not match the gathered output path")
            if gather_receipt["output"].get("sha256") != _sha_file(src):
                raise ValueError("gathered source vectors changed since role materialization")
            if gather_receipt.get("role_manifest_id") != spec.get("source_manifest_id"):
                raise ValueError("gather receipt belongs to a different source manifest")
            if gather_receipt.get("role_identity") != spec.get("role_identity"):
                raise ValueError("graph role identity differs from gathered source vectors")
            gather_receipt_binding = {"path": str(gather_path), "sha256": _sha_file(gather_path),
                                      "output_sha256": gather_receipt["output"]["sha256"]}
        vectors = np.load(src, mmap_mode="r", allow_pickle=False)
        if vectors.ndim != 2 or vectors.dtype.kind not in "fiu":
            raise ValueError("training vectors must be a numeric rank-2 array")
        n, dim = vectors.shape
        if n < 32:
            raise ValueError("graph build requires at least 32 rows")
        k = int(spec.get("k", 15))
        graph_degree = int(spec.get("candidate_degree", 64))
        if graph_degree < k + 1:
            raise ValueError("candidate_degree must include k neighbors and possible self")
        # The legacy NN-Descent accepts host FP32 input. Keeping the input
        # on host avoids holding both a device input and its internal copy.
        x_host = np.empty((n, dim), np.float32)
        for first in range(0, n, 16384):
            last=min(first+16384,n)
            block=cp.asarray(vectors[first:last],dtype=cp.float32)
            norms=cp.linalg.norm(block,axis=1,keepdims=True)
            if bool(cp.any(norms==0)) or not bool(cp.isfinite(norms).all()):
                raise ValueError('nonfinite or zero source norm')
            block/=norms
            x_host[first:last]=cp.asnumpy(block)
            del block,norms
        import mmap
        vectors._mmap.madvise(mmap.MADV_DONTNEED)
        cp.get_default_memory_pool().free_all_blocks()
        index_params = nn_descent.IndexParams(
            metric="sqeuclidean", graph_degree=graph_degree,
            intermediate_graph_degree=int(spec.get("intermediate_graph_degree",128)),
            max_iterations=int(spec.get("max_iterations", 20)),
            termination_threshold=float(spec.get("termination_threshold", 0.001)),
            n_clusters=int(spec.get("n_clusters",8)))
        print('NN-DESCENT CLUSTERED BUILD START',n,dim,index_params.intermediate_graph_degree,index_params.n_clusters,flush=True)
        build_started = time.monotonic()
        index = nn_descent.build(index_params, x_host)
        cp.cuda.Stream.null.synchronize()
        build_seconds = time.monotonic() - build_started
        graph_host=np.asarray(index.graph).copy()
        del index
        import gc
        gc.collect();cp.get_default_memory_pool().free_all_blocks()
        print('NN-DESCENT BUILD COMPLETE',build_seconds,'uploading rerank substrate',flush=True)
        x=cp.asarray(x_host)
        del x_host
        raw_graph = cp.asarray(graph_host)
        del graph_host
        rows = int(spec.get("rerank_batch_rows", 256))
        neighbor_ids = np.empty((n, k), dtype=np.int32)
        cosine_distances = np.empty((n, k), dtype=np.float32)
        rerank_started = time.monotonic()
        for begin in range(0, n, rows):
            end = min(begin + rows, n)
            cand = raw_graph[begin:end].astype(cp.int64)
            q = x[begin:end]
            valid = (cand >= 0) & (cand < n)
            cand = cp.where(valid, cand, 0)
            candidate_vectors = x[cand]
            similarity = cp.einsum("bkd,bd->bk", candidate_vectors, q)
            # Sort candidate IDs first to identify duplicates and self, then
            # rank distinct candidates by exact cosine similarity.
            by_id = cp.argsort(cand, axis=1)
            sorted_ids = cp.take_along_axis(cand, by_id, axis=1)
            duplicate = cp.zeros(sorted_ids.shape, dtype=cp.bool_)
            duplicate[:, 1:] = sorted_ids[:, 1:] == sorted_ids[:, :-1]
            duplicate |= sorted_ids == cp.arange(begin, end, dtype=cp.int64)[:, None]
            sorted_sim = cp.take_along_axis(similarity, by_id, axis=1)
            sorted_sim[duplicate | ~cp.take_along_axis(valid, by_id, axis=1)] = -cp.inf
            order = cp.argsort(sorted_sim, axis=1)[:, -k:][:, ::-1]
            chosen_ids = cp.take_along_axis(sorted_ids, order, axis=1)
            chosen_sim = cp.take_along_axis(sorted_sim, order, axis=1)
            if not bool(cp.isfinite(chosen_sim).all()):
                raise RuntimeError(f"NN-Descent candidate graph lacks k distinct IDs in rows {begin}:{end}")
            neighbor_ids[begin:end] = cp.asnumpy(chosen_ids).astype(np.int32)
            cosine_distances[begin:end] = cp.asnumpy(1.0 - cp.clip(chosen_sim, -1.0, 1.0)).astype(np.float32)
        rerank_seconds = time.monotonic() - rerank_started
        if np.any(neighbor_ids == np.arange(n)[:, None]):
            raise AssertionError("self leaked into the self-excluded graph")
        if np.any(np.diff(np.sort(neighbor_ids, axis=1), axis=1) == 0):
            raise AssertionError("duplicate neighbor IDs in graph")
        if np.any(np.diff(cosine_distances, axis=1) < -2e-6):
            raise AssertionError("cosine distances are not sorted")

        sample_n = min(int(spec.get("audit_queries", 256)), n)
        seed = int(spec.get("audit_seed", 20261019))
        sample_rows = np.sort(np.random.default_rng(seed).choice(n, sample_n, replace=False)).astype(np.int32)
        audit_started = time.monotonic()
        audit = _exact_sample_gpu(cp, x, neighbor_ids, sample_rows, k,
                                  int(spec.get("exact_tile_rows", 131072)))
        audit["seconds"] = time.monotonic() - audit_started
        gate_mean = float(spec.get("gate_mean_recall", 0.95))
        gate_p10 = float(spec.get("gate_p10_recall", 0.90))
        audit["gate"] = {"mean_minimum": gate_mean, "p10_minimum": gate_p10,
                         "passed": audit["mean_recall_at_15"] >= gate_mean and audit["p10_recall_at_15"] >= gate_p10}
        np.save(out / "knn_indices.npy", neighbor_ids, allow_pickle=False)
        np.save(out / "knn_cosine_distances.npy", cosine_distances, allow_pickle=False)
        np.save(out / "audit_query_rows.npy", sample_rows, allow_pickle=False)
        input_hash_started = time.monotonic()
        input_sha = _sha_file(src)
        result = {
            "status": "complete" if audit["gate"]["passed"] else "quality_gate_failed",
            "started_utc": started_utc,
            "elapsed_seconds": time.monotonic() - started,
            "dataset": spec["dataset"], "rows": n, "dimensions": dim, "k": k,
            "source_manifest_id": spec.get("source_manifest_id"),
            "role_identity": spec.get("role_identity"),
            "gather_receipt": gather_receipt_binding,
            "source_vectors": {"path": str(src), "sha256": input_sha,
                               "bytes": src.stat().st_size,
                               "source_dtype": str(vectors.dtype),
                               "normalization": "FP32 L2-normalized for cosine ordering"},
            "cuVS": {"nn_descent_index_params": {"metric": "sqeuclidean",
                      "graph_degree": graph_degree,
                      "intermediate_graph_degree": int(spec.get("intermediate_graph_degree",128)),
                      "max_iterations": int(spec.get("max_iterations", 20)),
                      "n_clusters": int(spec.get("n_clusters",8)),
                      "termination_threshold": float(spec.get("termination_threshold", 0.001))},
                      "library_version": __import__("importlib.metadata", fromlist=["version"]).version("cuvs-cu12"),
                      "candidate_rerank_metric": "FP32 cosine dot product", "build_input_location": "host FP32; identical GPU row normalization"},
            "timing_seconds": {"cuVS_graph_build": build_seconds,
                               "candidate_rerank": rerank_seconds,
                               "exact_sample_qualification": audit["seconds"],
                               "source_hash": time.monotonic() - input_hash_started},
            "exact_sample_audit": audit,
            "artifacts": {name: {"path": str(out / name), "sha256": _sha_file(out / name),
                                  "bytes": (out / name).stat().st_size}
                          for name in ("knn_indices.npy", "knn_cosine_distances.npy", "audit_query_rows.npy")},
            "code_sha256": _sha_file(Path(__file__)),
            "lease": {"controller_id": lease.get("controller_id"),
                      "acquired_at": lease.get("acquired_at")},
            "resource": {"max_rss_bytes": int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024),
                         "cpu_seconds_user": resource.getrusage(resource.RUSAGE_SELF).ru_utime,
                         "cpu_seconds_system": resource.getrusage(resource.RUSAGE_SELF).ru_stime},
        }
        _json(receipt_path, result)
        return result
    except BaseException as exc:
        result = {"status": "failed", "output_dir": str(out), "error": repr(exc),
                  "traceback": traceback.format_exc(), "elapsed_seconds": time.monotonic() - started}
        _json(receipt_path, result)
        return result


def main() -> int:
    if len(sys.argv) != 2:
        print(f"usage: {sys.executable} {Path(__file__).name} SPEC.json", file=sys.stderr)
        return 2
    result = build(sys.argv[1])
    print(json.dumps({k: result.get(k) for k in
                      ("status", "dataset", "rows", "dimensions", "elapsed_seconds", "error")},
                     sort_keys=True), flush=True)
    return 0 if result.get("status") == "complete" else 1


if __name__ == "__main__":
    raise SystemExit(main())
