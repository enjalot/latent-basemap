"""Public-only CAGRA query-batch probe using one shared frozen index.

This diagnostic compares query batch sizes without changing the production
search path or its batching configuration. It uses the same train graph,
gather, query role, candidate generation, FP32 reranking, and exact-sample
qualification as ``projection_search.py``.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import sys
import time
import traceback

import numpy as np

os.environ.setdefault("NVIDIA_TF32_OVERRIDE", "0")
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]


def _sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _array_sha(value: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(value).view(np.uint8)).hexdigest()


def _array_identity(value: np.ndarray) -> dict:
    array = np.ascontiguousarray(value)
    return {"sha256": _array_sha(array), "dtype": array.dtype.str,
            "shape": list(array.shape), "bytes": int(array.nbytes)}


def run(spec_path: str) -> dict:
    spec_path = Path(spec_path).resolve()
    spec = json.loads(spec_path.read_text())
    if "test_queries" in spec.get("query_roles", []):
        raise ValueError("batch qualification is public-only; test role is forbidden")
    if spec.get("query_roles") != ["dev_queries"]:
        raise ValueError("probe must contain only the 4096-row dev query role")
    if [int(x) for x in spec.get("batch_sizes", [])] != [128, 1024, 4096]:
        raise ValueError("probe batch sizes must be the predeclared [128, 1024, 4096]")

    sys.path.insert(0, str(REPO))
    from basemap.run_controller import require_active_lease
    from experiments.benchmark_20261019.projection_search import (
        _array_role_identity, _audit_exact, _read_block, _role_matrix,
        audit_manifest, write,
    )
    lease = require_active_lease()
    manifest_binding = audit_manifest(spec)
    if spec.get("inputs", {}).get("source_vector_store_manifest") is not None:
        from experiments.benchmark_20261019.source_store import open_verified_store
        verified_source = open_verified_store(spec["inputs"]["source_vector_store_manifest"])
    else:
        verified_source = None

    started = time.monotonic()
    out = Path(spec["output_dir"]).resolve()
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"probe output directory must be empty: {out}")
    out.mkdir(parents=True, exist_ok=True)
    try:
        import cupy as cp
        from cuvs.neighbors import cagra

        cp.get_default_memory_pool().set_limit(size=int(spec["gpu_memory_cap_bytes"]))
        reference = {"name": "train", **spec["roles"]["train"]}
        query = {"name": "dev_queries", **spec["roles"]["dev_queries"]}
        reference_identity = _array_role_identity(reference)
        query_identity = _array_role_identity(query)
        # Match the production consumer: the reference is read from its
        # accepted materialized gather, while query rows come from the
        # verified source store in stable physical order.
        ref_store, ref_rows = _role_matrix(spec, reference, verified_source)
        q_store, query_rows = _role_matrix(spec, query, verified_source)

        n_ref, dim = int(reference["rows"]), int(ref_store.shape[1])
        n_query = int(query["rows"])
        if n_query != 4096 or int(q_store.shape[1]) != dim:
            raise ValueError("probe query/reference dimensions or dev row count differ")
        ref_order = (np.argsort(np.asarray(ref_rows), kind="stable").astype(np.int64)
                     if ref_rows is not None else np.arange(n_ref, dtype=np.int64))
        ref_inverse = np.empty(n_ref, dtype=np.int64)
        ref_inverse[ref_order] = np.arange(n_ref, dtype=np.int64)
        query_order = (np.argsort(np.asarray(query_rows), kind="stable").astype(np.int64)
                       if query_rows is not None else np.arange(n_query, dtype=np.int64))

        data = cp.empty((n_ref, dim), dtype=cp.float32)
        load_rows = int(spec.get("load_batch_rows", 16384))
        upload_start = time.monotonic()
        for begin in range(0, n_ref, load_rows):
            end = min(begin + load_rows, n_ref)
            data[begin:end] = cp.asarray(_read_block(ref_store, ref_rows, begin, end,
                                                       order=ref_order))
            require_active_lease()
        cp.cuda.Stream.null.synchronize()
        upload_seconds = time.monotonic() - upload_start

        build_start = time.monotonic()
        params = cagra.IndexParams(
            metric="sqeuclidean", graph_degree=int(spec.get("graph_degree", 64)),
            intermediate_graph_degree=int(spec.get("intermediate_graph_degree", 128)),
            build_algo=str(spec.get("build_algo", "nn_descent")),
            nn_descent_niter=int(spec.get("nn_descent_niter", 20)))
        index = cagra.build(params, data)
        cp.cuda.Stream.null.synchronize()
        index_build_seconds = time.monotonic() - build_start

        # Load and normalize each dev query exactly once; all batch-size arms
        # then consume the same FP32 query matrix and the same CAGRA index.
        query_host = np.empty((n_query, dim), dtype=np.float32)
        read_batch = int(spec.get("query_read_batch_rows", 128))
        query_read_start = time.monotonic()
        for begin in range(0, n_query, read_batch):
            end = min(begin + read_batch, n_query)
            query_host[query_order[begin:end]] = _read_block(
                q_store, query_rows, begin, end, order=query_order)
        query_source_read_seconds = time.monotonic() - query_read_start
        query_upload_start = time.monotonic()
        query_device = cp.asarray(query_host)
        cp.cuda.Stream.null.synchronize()
        query_upload_seconds = time.monotonic() - query_upload_start

        batch_runs = []
        arrays_by_batch = {}
        for batch in spec["batch_sizes"]:
            batch = int(batch)
            search_params = cagra.SearchParams(
                itopk_size=int(spec.get("itopk_size", 256)),
                search_width=int(spec.get("search_width", 8)), max_queries=batch)
            nearest = np.empty((n_query, 15), dtype=np.int32)
            cosine = np.empty((n_query, 15), dtype=np.float32)
            search_start = time.monotonic()
            for begin in range(0, n_query, batch):
                end = min(begin + batch, n_query)
                q = query_device[query_order[begin:end]]
                _, raw = cagra.search(search_params, index, q,
                                      int(spec.get("candidate_count", 128)))
                cand = cp.asarray(raw, dtype=cp.int64)
                if cand.shape != (end - begin, int(spec.get("candidate_count", 128))):
                    raise RuntimeError(f"unexpected CAGRA candidate shape {cand.shape}")
                if bool(cp.any((cand < 0) | (cand >= n_ref))):
                    raise RuntimeError("CAGRA returned invalid local reference IDs")
                cand.sort(axis=1)
                sims = cp.einsum("qkd,qd->qk", data[cand], q)
                duplicate = cp.zeros(cand.shape, dtype=cp.bool_)
                duplicate[:, 1:] = cand[:, 1:] == cand[:, :-1]
                sims[duplicate] = -cp.inf
                order = cp.argsort(-sims, axis=1, kind="stable")[:, :15]
                got = cp.take_along_axis(cand, order, axis=1)
                got_sims = cp.take_along_axis(sims, order, axis=1)
                if not bool(cp.isfinite(got_sims).all()):
                    raise RuntimeError("fewer than 15 unique candidates")
                original = query_order[begin:end]
                nearest[original] = ref_order[cp.asnumpy(got)].astype(np.int32)
                cosine[original] = cp.asnumpy(got_sims).astype(np.float32)
                require_active_lease()
            cp.cuda.Stream.null.synchronize()
            search_seconds = time.monotonic() - search_start

            audit_n = min(int(spec.get("audit_queries", 128)), n_query)
            audit_rows = np.sort(np.random.default_rng(
                int(spec.get("audit_seed", 20261019))).choice(
                    n_query, audit_n, replace=False)).astype(np.int32)
            q_audit = query_device[audit_rows]
            audit_start = time.monotonic()
            audit = _audit_exact(cp, data, q_audit,
                                 ref_inverse[nearest[audit_rows]],
                                 np.arange(audit_n, dtype=np.int32), 15)
            cp.cuda.Stream.null.synchronize()
            audit["seconds"] = time.monotonic() - audit_start
            audit["gate"] = {
                "mean_minimum": float(spec.get("gate_mean_recall", .95)),
                "p10_minimum": float(spec.get("gate_p10_recall", .90)),
                "passed": audit["mean_recall_at_15"] >= float(spec.get("gate_mean_recall", .95))
                and audit["p10_recall_at_15"] >= float(spec.get("gate_p10_recall", .90)),
            }
            arrays_by_batch[str(batch)] = (nearest, cosine)
            batch_runs.append({
                "query_batch_rows": batch, "query_search_and_rerank_seconds": search_seconds,
                "wall_seconds_including_audit": search_seconds + audit.get("seconds", 0),
                "neighbor_indices": _array_identity(nearest),
                "cosine_similarities": _array_identity(cosine),
                "exact_sample_audit": audit,
            })
            ids_path = out / f"dev_queries.nearest_indices.batch{batch}.npy"
            sims_path = out / f"dev_queries.cosine_similarities.batch{batch}.npy"
            np.save(ids_path, nearest,
                    allow_pickle=False)
            np.save(sims_path, cosine,
                    allow_pickle=False)
            batch_runs[-1]["artifacts"] = {
                "nearest_indices": {"path": str(ids_path), "sha256": _sha(ids_path),
                                     "bytes": ids_path.stat().st_size},
                "cosine_similarities": {"path": str(sims_path), "sha256": _sha(sims_path),
                                        "bytes": sims_path.stat().st_size},
            }

        base_ids, base_sims = arrays_by_batch["128"]
        equality = {}
        for batch in (1024, 4096):
            ids, sims = arrays_by_batch[str(batch)]
            base_ids_identity, ids_identity = _array_identity(base_ids), _array_identity(ids)
            base_sims_identity, sims_identity = _array_identity(base_sims), _array_identity(sims)
            equality[str(batch)] = {
                "neighbor_indices_byte_exact": base_ids_identity == ids_identity,
                "cosine_similarities_byte_exact": base_sims_identity == sims_identity,
                "batch128_neighbor_identity": base_ids_identity,
                "candidate_neighbor_identity": ids_identity,
                "batch128_similarity_identity": base_sims_identity,
                "candidate_similarity_identity": sims_identity,
            }
        passed = (all(x["neighbor_indices_byte_exact"] and x["cosine_similarities_byte_exact"]
                      for x in equality.values())
                  and all(x["exact_sample_audit"]["gate"]["passed"] for x in batch_runs))
        receipt = {
            "schema": "cagra-public-query-batch-probe-v1",
            "status": "complete" if passed else "qualification_failed",
            "dataset": spec["dataset"], "role_manifest": manifest_binding,
            "reference_identity": reference_identity, "query_identity": query_identity,
            "reference_rows": n_ref, "query_rows": n_query, "dimensions": dim,
            "query_roles": ["dev_queries"], "same_index_for_all_batches": True,
            "candidate_count": int(spec.get("candidate_count", 128)),
            "itopk_size": int(spec.get("itopk_size", 256)),
            "search_width": int(spec.get("search_width", 8)),
            "rerank": "FP32 cosine; candidate local-row stable tie-break",
            "batch_runs": batch_runs, "byte_exact_comparisons_vs_128": equality,
            "timing_seconds": {"reference_upload": upload_seconds,
                               "single_index_build": index_build_seconds,
                               "dev_query_source_read": query_source_read_seconds,
                               "dev_query_upload": query_upload_seconds,
                               "total_elapsed": time.monotonic() - started},
            "spec": {"path": str(spec_path), "sha256": _sha(spec_path)},
            "code": {"path": str(Path(__file__).resolve()),
                     "sha256": _sha(Path(__file__).resolve())},
            "gpu_lease_controller_id": lease.get("controller_id"),
        }
        write(out / "probe_receipt.json", receipt)
        return receipt
    except BaseException as exc:
        receipt = {"schema": "cagra-public-query-batch-probe-v1", "status": "failed",
                   "error": repr(exc), "traceback": traceback.format_exc(),
                   "elapsed_seconds": time.monotonic() - started}
        write(out / "probe_receipt.json", receipt)
        return receipt
    finally:
        if verified_source is not None:
            verified_source.close()


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit(f"usage: {sys.executable} {Path(__file__).name} SPEC.json")
    result = run(sys.argv[1])
    print(json.dumps({k: result.get(k) for k in
                      ("status", "dataset", "reference_rows", "query_rows", "elapsed_seconds", "error")},
                     sort_keys=True), flush=True)
    raise SystemExit(0 if result.get("status") == "complete" else 1)
