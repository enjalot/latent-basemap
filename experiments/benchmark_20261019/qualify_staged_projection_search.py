"""Same-index source-vs-staged equivalence probe for public DINO search roles."""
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
        for role_name in ("dev_queries", "ref_heldout", "projection"):
            role = search_spec["roles"][role_name]
            n_role = int(role["rows"])
            source_matrix, source_rows = projection_search._role_matrix(search_spec, role, source)
            cache_name = "proj_1m" if role_name == "projection" else role_name
            cache_matrix = np.load(role_bindings[cache_name]["vectors_path"], mmap_mode="r", allow_pickle=False)
            selectors = np.load(role["store_rows"], mmap_mode="r", allow_pickle=False)
            if role_name == "dev_queries":
                selected_manifest_rows = np.arange(n_role, dtype=np.int64)
            else:
                rng = np.random.default_rng(int(search_spec["audit_seed"]) + (1 if role_name == "ref_heldout" else 2))
                selected_manifest_rows = np.sort(rng.choice(n_role, size=128, replace=False)).astype(np.int64)
            order = selected_manifest_rows[np.argsort(np.asarray(selectors)[selected_manifest_rows], kind="stable")]
            source_store_order = np.argsort(np.asarray(source_rows), kind="stable") if source_rows is not None else None
            del source_store_order
            rows_count = len(order)
            src_neighbors = np.empty((rows_count, 15), dtype=np.int32)
            staged_neighbors = np.empty_like(src_neighbors)
            src_scores = np.empty((rows_count, 15), dtype=np.float32)
            staged_scores = np.empty_like(src_scores)
            src_candidate_chunks = []
            staged_candidate_chunks = []
            source_read_seconds = 0.0
            staged_read_seconds = 0.0
            source_search_seconds = 0.0
            staged_search_seconds = 0.0
            for begin in range(0, rows_count, 128):
                end = min(begin + 128, rows_count)
                manifest_rows = order[begin:end]
                read_start = time.monotonic()
                q_source = projection_search._read_block(
                    source_matrix, source_rows, 0, len(manifest_rows), order=manifest_rows)
                source_read_seconds += time.monotonic() - read_start
                read_start = time.monotonic()
                q_stage = projection_search._read_block(
                    cache_matrix, None, 0, len(manifest_rows), order=manifest_rows)
                staged_read_seconds += time.monotonic() - read_start
                if _bits(q_source) != _bits(q_stage):
                    raise AssertionError(f"normalized source/cache query bytes differ for {role_name}")
                for label, q_host, neighbors_out, scores_out in (
                        ("source", q_source, src_neighbors, src_scores),
                        ("staged", q_stage, staged_neighbors, staged_scores)):
                    search_start = time.monotonic()
                    q = cp.asarray(q_host)
                    _, raw = cagra.search(params, index, q, n_candidates)
                    raw_host = np.asarray(cp.asnumpy(raw))
                    cand = cp.asarray(raw, dtype=cp.int64)
                    if cand.shape != (end - begin, n_candidates):
                        raise RuntimeError(f"unexpected {label} candidate shape for {role_name}")
                    if bool(cp.any((cand < 0) | (cand >= train_rows))):
                        raise RuntimeError("CAGRA returned an invalid reference index")
                    if label == "source":
                        src_candidate_chunks.append(raw_host.copy())
                    else:
                        staged_candidate_chunks.append(raw_host.copy())
                    cand.sort(axis=1)
                    scores = cp.einsum("qkd,qd->qk", data[cand], q)
                    duplicate = cp.zeros(cand.shape, dtype=cp.bool_)
                    duplicate[:, 1:] = cand[:, 1:] == cand[:, :-1]
                    scores[duplicate] = -cp.inf
                    rank = cp.argsort(-scores, axis=1, kind="stable")[:, :15]
                    got = cp.take_along_axis(cand, rank, axis=1)
                    got_scores = cp.take_along_axis(scores, rank, axis=1)
                    neighbors_out[begin:end] = cp.asnumpy(got).astype(np.int32)
                    scores_out[begin:end] = cp.asnumpy(got_scores).astype(np.float32)
                    cp.cuda.Stream.null.synchronize()
                    if label == "source":
                        source_search_seconds += time.monotonic() - search_start
                    else:
                        staged_search_seconds += time.monotonic() - search_start
                require_active_lease()
            cp.cuda.Stream.null.synchronize()
            src_candidates = np.concatenate(src_candidate_chunks, axis=0)
            staged_candidates = np.concatenate(staged_candidate_chunks, axis=0)
            candidate_equal = (src_candidates.dtype == staged_candidates.dtype
                               and src_candidates.shape == staged_candidates.shape
                               and _bits(src_candidates) == _bits(staged_candidates))
            neighbor_equal = _bits(src_neighbors) == _bits(staged_neighbors)
            score_equal = _bits(src_scores) == _bits(staged_scores)
            if not (candidate_equal and neighbor_equal and score_equal):
                raise AssertionError(f"same-index candidate or final results differ for {role_name}")
            np.save(out / f"{role_name}.sample_query_rows.npy", order.astype(np.int64), allow_pickle=False)
            np.save(out / f"{role_name}.neighbors.i32.npy", src_neighbors, allow_pickle=False)
            np.save(out / f"{role_name}.similarities.f32.npy", src_scores, allow_pickle=False)
            records[role_name] = {
                "queries_compared": rows_count,
                "scope": "all dev rows" if role_name == "dev_queries" else "128 deterministic source-row-ordered witnesses",
                "normalizer_byte_exact": True,
                "same_index_candidate_bytes": candidate_equal,
                "same_index_neighbors_bytes": neighbor_equal,
                "same_index_similarity_bytes": score_equal,
                "same_index_final_neighbors_bytes": neighbor_equal and score_equal,
                "timing_seconds": {"source_read_and_normalize": source_read_seconds,
                                   "staged_read_and_normalize": staged_read_seconds,
                                   "source_search_and_rerank": source_search_seconds,
                                   "staged_search_and_rerank": staged_search_seconds},
                "sample_query_rows": {"path": str(out / f"{role_name}.sample_query_rows.npy"),
                                      "sha256": _sha(out / f"{role_name}.sample_query_rows.npy")},
                "neighbors": {"path": str(out / f"{role_name}.neighbors.i32.npy"),
                              "sha256": _sha(out / f"{role_name}.neighbors.i32.npy")},
                "similarities": {"path": str(out / f"{role_name}.similarities.f32.npy"),
                                 "sha256": _sha(out / f"{role_name}.similarities.f32.npy")},
            }
            del source_matrix, source_rows, cache_matrix, selectors
        result = {
            "schema": "benchmark-dino-staged-source-search-same-index-qualification-v1",
            "status": "passed", "dataset": "monet-dino-full", "training_size": 524288,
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
    return 0 if result.get("status") == "passed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
