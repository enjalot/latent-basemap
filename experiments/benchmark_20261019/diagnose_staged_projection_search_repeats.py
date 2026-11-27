"""Diagnose same-index CAGRA repeatability vs staged-query effects on public DINO dev rows."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time

import numpy as np

os.environ.setdefault("NVIDIA_TF32_OVERRIDE", "0")
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]


def _sha(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(8 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _bits(a: np.ndarray) -> bytes:
    return np.ascontiguousarray(a).view(np.uint8).tobytes()


def preflight(spec_path: str | Path) -> dict:
    """Validate public metadata/source bindings without opening CUDA or query rows."""
    sys.path.insert(0, str(REPO))
    from experiments.benchmark_20261019 import projection_search
    from experiments.benchmark_20261019.staged_projection_search import _verify_stage
    from experiments.benchmark_20261019.source_store import open_verified_store

    spec_path = Path(spec_path).resolve()
    spec = json.loads(spec_path.read_text())
    adapter_module = __import__("experiments.benchmark_20261019.staged_projection_search", fromlist=["__file__"])
    if (_sha(Path(spec["stage_adapter_path"])) != spec["stage_adapter_sha256"]
            or Path(spec["stage_adapter_path"]).resolve() != Path(adapter_module.__file__).resolve()
            or _sha(Path(spec["qualifier_path"])) != spec["qualifier_sha256"]
            or Path(spec["qualifier_path"]).resolve() != Path(__file__).resolve()):
        raise ValueError("qualifier or staged consumer implementation path/SHA mismatch")
    search_path = Path(spec["search_spec_path"]).resolve()
    search_spec = json.loads(search_path.read_text())
    stage_path = Path(spec["stage_receipt_path"]).resolve()
    _verify_stage(spec, search_spec, stage_path)
    if Path(spec["output_dir"]).exists():
        raise FileExistsError(f"qualification output must be fresh: {spec['output_dir']}")
    if (search_spec["query_roles"] != ["dev_queries", "ref_heldout", "projection"]
            or int(search_spec["query_batch_rows"]) != 128
            or int(search_spec["audit_queries"]) != 128):
        raise ValueError("qualification must retain the frozen public query roles and batch size")
    binding = projection_search.audit_manifest(search_spec)
    source = open_verified_store(search_spec["inputs"]["source_vector_store_manifest"])
    try:
        expected_source_identity = {
            "vector_manifest_path": str(Path(search_spec["inputs"]["source_vector_store_manifest"]["vector_manifest_path"]).resolve()),
            "vector_manifest_sha256": search_spec["inputs"]["source_vector_store_manifest"]["vector_manifest_sha256"],
            "vector_receipt_path": str(Path(search_spec["inputs"]["source_vector_store_manifest"]["vector_receipt_path"]).resolve()),
            "vector_receipt_sha256": search_spec["inputs"]["source_vector_store_manifest"]["vector_receipt_sha256"],
        }
        if source.identity != expected_source_identity:
            raise ValueError("opened verified source identity differs from frozen search source")
        return {"status": "passed", "test_role_values_read": False,
                "spec_path": str(spec_path), "spec_sha256": _sha(spec_path),
                "search_spec_path": str(search_path), "search_spec_sha256": _sha(search_path),
                "stage_receipt_path": str(stage_path), "stage_receipt_sha256": _sha(stage_path),
                "role_manifest_id": search_spec["role_manifest_id"],
                "role_manifest_sha256": search_spec["role_manifest_sha256"],
                "source_identity": source.identity,
                "projection_search_path": str(Path(projection_search.__file__).resolve()),
                "projection_search_sha256": _sha(Path(projection_search.__file__).resolve()),
                "manifest_binding": binding}
    finally:
        source.close()


def qualify(spec_path: str | Path) -> dict:
    sys.path.insert(0, str(REPO))
    from basemap.run_controller import require_active_lease
    from experiments.benchmark_20261019 import projection_search
    from experiments.benchmark_20261019.staged_projection_search import _verify_stage
    from experiments.benchmark_20261019.source_store import open_verified_store

    spec_path = Path(spec_path).resolve()
    spec = json.loads(spec_path.read_text())
    adapter_module = __import__("experiments.benchmark_20261019.staged_projection_search", fromlist=["__file__"])
    if (_sha(Path(spec["stage_adapter_path"])) != spec["stage_adapter_sha256"]
            or Path(spec["stage_adapter_path"]).resolve() != Path(adapter_module.__file__).resolve()
            or _sha(Path(spec["qualifier_path"])) != spec["qualifier_sha256"]
            or Path(spec["qualifier_path"]).resolve() != Path(__file__).resolve()):
        raise ValueError("qualifier or staged consumer implementation path/SHA mismatch")
    search_path = Path(spec["search_spec_path"]).resolve()
    search_spec = json.loads(search_path.read_text())
    stage_path = Path(spec["stage_receipt_path"]).resolve()
    stage, role_bindings = _verify_stage(spec, search_spec, stage_path)
    if Path(spec["output_dir"]).exists():
        raise FileExistsError(f"qualification output must be fresh: {spec['output_dir']}")
    if (search_spec["query_roles"] != ["dev_queries", "ref_heldout", "projection"]
            or int(search_spec["query_batch_rows"]) != 128):
        raise ValueError("qualification must retain the frozen public query roles and batch size")
    contract = projection_search.audit_manifest(search_spec)
    lease = require_active_lease()

    import cupy as cp
    from cuvs.neighbors import cagra
    cp.get_default_memory_pool().set_limit(size=int(search_spec.get("gpu_memory_cap_bytes", 28 * 1024 ** 3)))
    source = open_verified_store(search_spec["inputs"]["source_vector_store_manifest"])
    out = Path(spec["output_dir"]).resolve()
    out.mkdir(parents=True, exist_ok=False)
    begin_all = time.monotonic()
    records = {}
    try:
        source_contract = search_spec["inputs"]["source_vector_store_manifest"]
        expected_source_identity = {
            "vector_manifest_path": str(Path(source_contract["vector_manifest_path"]).resolve()),
            "vector_manifest_sha256": source_contract["vector_manifest_sha256"],
            "vector_receipt_path": str(Path(source_contract["vector_receipt_path"]).resolve()),
            "vector_receipt_sha256": source_contract["vector_receipt_sha256"],
        }
        if source.identity != expected_source_identity:
            raise ValueError("opened verified source identity differs from frozen search source")
        train = search_spec["roles"]["train"]
        train_vectors, train_selectors = projection_search._role_matrix(search_spec, train, source)
        if train_selectors is not None:
            raise ValueError("qualification train role must use the already accepted gathered vectors")
        train_rows = int(train["rows"])
        dim = int(train_vectors.shape[1])
        data = cp.empty((train_rows, dim), dtype=cp.float32)
        upload_start = time.monotonic()
        load_batch = int(search_spec["load_batch_rows"])
        for begin in range(0, train_rows, load_batch):
            end = min(begin + load_batch, train_rows)
            data[begin:end] = cp.asarray(projection_search._read_block(train_vectors, None, begin, end))
            require_active_lease()
        cp.cuda.Stream.null.synchronize()
        upload_seconds = time.monotonic() - upload_start
        build_start = time.monotonic()
        index_params = cagra.IndexParams(
            metric="sqeuclidean", graph_degree=int(search_spec["graph_degree"]),
            intermediate_graph_degree=int(search_spec["intermediate_graph_degree"]),
            build_algo=str(search_spec["build_algo"]),
            nn_descent_niter=int(search_spec["nn_descent_niter"]))
        index = cagra.build(index_params, data)
        cp.cuda.Stream.null.synchronize()
        build_seconds = time.monotonic() - build_start
        params = cagra.SearchParams(itopk_size=int(search_spec["itopk_size"]),
                                    search_width=int(search_spec["search_width"]), max_queries=128)
        n_candidates = int(search_spec["candidate_count"])
        role_name = "dev_queries"
        role = search_spec["roles"][role_name]
        n_role = int(role["rows"])
        source_matrix, source_rows = projection_search._role_matrix(search_spec, role, source)
        cache_matrix = np.load(role_bindings[role_name]["vectors_path"], mmap_mode="r", allow_pickle=False)
        selectors = np.load(role["store_rows"], mmap_mode="r", allow_pickle=False)
        selected_manifest_rows = np.arange(min(n_role, 128), dtype=np.int64)
        order = selected_manifest_rows[np.argsort(np.asarray(selectors)[selected_manifest_rows], kind="stable")]
        rows_count = len(order)
        if rows_count != 128:
            raise ValueError(f"expected at least 128 public dev queries, got {rows_count}")
        read_start = time.monotonic()
        q_source = projection_search._read_block(
            source_matrix, source_rows, 0, rows_count, order=order)
        source_read_seconds = time.monotonic() - read_start
        read_start = time.monotonic()
        q_stage = projection_search._read_block(
            cache_matrix, None, 0, rows_count, order=order)
        staged_read_seconds = time.monotonic() - read_start
        normalizer_equal = _bits(q_source) == _bits(q_stage)

        # ABBA order distinguishes repeat-call instability from source/cache call-order effects.
        raw_results = {}
        final_neighbors = {}
        final_scores = {}
        search_seconds = {}
        for label, q_host in (("source_a", q_source), ("staged_a", q_stage),
                              ("staged_b", q_stage), ("source_b", q_source)):
            search_start = time.monotonic()
            q = cp.asarray(np.array(q_host, copy=True))
            _, raw = cagra.search(params, index, q, n_candidates)
            raw_host = np.asarray(cp.asnumpy(raw))
            cand = cp.asarray(raw, dtype=cp.int64).copy()
            if cand.shape != (rows_count, n_candidates):
                raise RuntimeError(f"unexpected {label} candidate shape for {role_name}")
            if bool(cp.any((cand < 0) | (cand >= train_rows))):
                raise RuntimeError("CAGRA returned an invalid reference index")
            raw_results[label] = raw_host.copy()
            cand.sort(axis=1)
            scores = cp.einsum("qkd,qd->qk", data[cand], q)
            duplicate = cp.zeros(cand.shape, dtype=cp.bool_)
            duplicate[:, 1:] = cand[:, 1:] == cand[:, :-1]
            scores[duplicate] = -cp.inf
            rank = cp.argsort(-scores, axis=1, kind="stable")[:, :15]
            final_neighbors[label] = cp.asnumpy(cp.take_along_axis(cand, rank, axis=1)).astype(np.int32)
            final_scores[label] = cp.asnumpy(cp.take_along_axis(scores, rank, axis=1)).astype(np.float32)
            cp.cuda.Stream.null.synchronize()
            search_seconds[label] = time.monotonic() - search_start
            require_active_lease()

        def diff(left, right):
            a, b = left, right
            row_equal = np.all(a == b, axis=1)
            return {"equal": bool(_bits(a) == _bits(b)),
                    "mismatched_rows": int((~row_equal).sum()),
                    "first_mismatch_rows": np.flatnonzero(~row_equal)[:16].astype(int).tolist()}

        comparisons = {}
        for left, right in (("source_a", "source_b"), ("staged_a", "staged_b"),
                            ("source_a", "staged_a"), ("source_b", "staged_b")):
            pair = f"{left}_vs_{right}"
            comparisons[pair] = {
                "raw_candidate_order": diff(raw_results[left], raw_results[right]),
                "candidate_set": diff(np.sort(raw_results[left], axis=1), np.sort(raw_results[right], axis=1)),
                "final_neighbors": diff(final_neighbors[left], final_neighbors[right]),
                "final_similarities": diff(final_scores[left], final_scores[right]),
            }
        np.save(out / "dev_query_manifest_rows.i64.npy", order.astype(np.int64), allow_pickle=False)
        artifact_paths = {}
        for label in raw_results:
            for kind, array in (("raw_candidates.i64", raw_results[label]),
                                ("neighbors.i32", final_neighbors[label]),
                                ("similarities.f32", final_scores[label])):
                path = out / f"dev_{label}.{kind}.npy"
                np.save(path, array, allow_pickle=False)
                artifact_paths[path.name] = {"path": str(path), "sha256": _sha(path)}
        records[role_name] = {
            "queries_compared": rows_count, "scope": "first 128 dev queries in physical-source-row order",
            "normalizer_byte_exact_source_vs_stage": normalizer_equal,
            "normalizer_mismatch_bytes": int(np.count_nonzero(np.frombuffer(_bits(q_source),dtype=np.uint8) != np.frombuffer(_bits(q_stage),dtype=np.uint8))) if q_source.shape == q_stage.shape else -1,
            "source_read_seconds": source_read_seconds, "staged_read_seconds": staged_read_seconds,
            "search_seconds": search_seconds, "comparisons": comparisons,
            "artifacts": artifact_paths,
        }
        del source_matrix, source_rows, cache_matrix, selectors
        result = {
            "schema": "benchmark-dino-staged-source-search-repeat-diagnostic-v1",
            "status": "diagnostic_complete", "dataset": "monet-dino-full", "training_size": 524288,
            "role_manifest_id": search_spec["role_manifest_id"],
            "role_manifest_sha256": search_spec["role_manifest_sha256"],
            "role_audit_path": spec["role_audit_path"], "role_audit_sha256": spec["role_audit_sha256"],
            "base_search_spec_path": str(search_path), "base_search_spec_sha256": spec["search_spec_sha256"],
            "stage_receipt_path": str(stage_path), "stage_receipt_sha256": spec["stage_receipt_sha256"],
            "cache_manager_review_path": str(Path(spec["cache_manager_review_path"]).resolve()),
            "cache_manager_review_sha256": spec["cache_manager_review_sha256"],
            "stage_cache_roles": role_bindings,
            "frozen_search": {k: search_spec[k] for k in (
                "graph_degree", "intermediate_graph_degree", "build_algo", "nn_descent_niter",
                "itopk_size", "search_width", "candidate_count", "query_batch_rows", "audit_queries",
                "gate_mean_recall", "gate_p10_recall")},
            "training_reference": {"vectors_path": train["vectors"], "rows": train_rows,
                                   "dtype": train_vectors.dtype.str, "dimensions": dim},
            "same_index": True, "role_results": records,
            "interpretation": "This diagnostic records exact differences; it makes no production qualification claim.",
            "normalization": "projection_search._read_block FP32 conversion then FP32 L2 normalization",
            "projection_search_path": str(Path(projection_search.__file__).resolve()),
            "projection_search_sha256": _sha(Path(projection_search.__file__).resolve()),
            "stage_adapter_path": str(Path(__import__(
                "experiments.benchmark_20261019.staged_projection_search", fromlist=["__file__"]
            ).__file__).resolve()),
            "stage_adapter_sha256": _sha(Path(__import__(
                "experiments.benchmark_20261019.staged_projection_search", fromlist=["__file__"]
            ).__file__).resolve()),
            "qualifier_path": str(Path(__file__).resolve()), "qualifier_sha256": _sha(Path(__file__).resolve()),
            "qualifier_spec_path": str(spec_path), "qualifier_spec_sha256": _sha(spec_path),
            "lease_controller_id": lease.get("controller_id"),
            "cuVS_version": __import__("importlib.metadata", fromlist=["version"]).version("cuvs-cu12"),
            "index_build_seconds": build_seconds,
            "reference_upload_seconds": upload_seconds,
            "elapsed_seconds": time.monotonic() - begin_all,
            "wall_audit_seconds": time.monotonic() - begin_all,
            "test_role_values_read": False,
        }
        (out / "qualification.json").write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
        result["qualification_path"] = str(out / "qualification.json")
        result["qualification_sha256"] = _sha(out / "qualification.json")
        return result
    finally:
        source.close()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("spec")
    parser.add_argument("--preflight-only", action="store_true")
    args = parser.parse_args()
    result = preflight(args.spec) if args.preflight_only else qualify(args.spec)
    print(json.dumps({k: result.get(k) for k in
                      ("status", "dataset", "training_size", "same_index", "role_results", "elapsed_seconds")},
                     sort_keys=True), flush=True)
    return 0 if result.get("status") in {"passed", "diagnostic_complete"} else 1


if __name__ == "__main__":
    raise SystemExit(main())
