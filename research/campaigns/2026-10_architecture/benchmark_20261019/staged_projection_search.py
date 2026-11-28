"""Run the frozen public CAGRA search using a verified DINO source-role cache.

This adapter leaves projection_search.py unchanged. It accepts only public
roles, verifies the byte-preserving stage receipt, and feeds cached vectors
through the same FP32 normalization, CAGRA settings, FP32 rerank, and 128-row
query batches as the source-backed search.
"""
from __future__ import annotations

import argparse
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
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _array_sha(array: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(array).view(np.uint8)).hexdigest()


def _load_json(path: Path) -> dict:
    return json.loads(path.read_text())


def _verify_cache_manager_review(spec: dict, stage_path: Path) -> tuple[Path, dict]:
    """Return the root review only when it binds the exact staged receipt."""
    review_path = Path(spec["cache_manager_review_path"]).resolve()
    if _sha(review_path) != spec["cache_manager_review_sha256"]:
        raise ValueError("root source-cache review SHA mismatch")
    review = _load_json(review_path)
    if (review.get("schema") != "benchmark-manager-public-source-cache-review-v1"
            or review.get("status") != "passed"
            or review.get("test_role_values_read") is not False
            or review.get("stage_receipt", {}).get("path") != str(stage_path.resolve())
            or review.get("stage_receipt", {}).get("sha256") != spec["stage_receipt_sha256"]):
        raise ValueError("root review does not approve this exact public source cache")
    return review_path, review


def _verify_stage(spec: dict, search_spec: dict, stage_path: Path,
                  *, require_production_qualification: bool = False) -> tuple[dict, dict]:
    """Check every staged byte artifact against the exact public role manifest."""
    from experiments.benchmark_20261019 import projection_search

    if _sha(Path(spec["search_spec_path"])) != spec["search_spec_sha256"]:
        raise ValueError("frozen source-search specification SHA mismatch")
    projection_search_path = Path(spec["projection_search_path"]).resolve()
    if (_sha(projection_search_path) != spec["projection_search_sha256"]
            or projection_search_path != Path(projection_search.__file__).resolve()):
        raise ValueError("frozen projection_search.py SHA mismatch")
    if _sha(Path(spec["stage_implementation_path"])) != spec["stage_implementation_sha256"]:
        raise ValueError("public source-stage implementation SHA mismatch")
    if not stage_path.is_file() or _sha(stage_path) != spec["stage_receipt_sha256"]:
        raise ValueError("public source-stage receipt SHA mismatch")

    stage = _load_json(stage_path)
    if (stage.get("schema") != "benchmark-public-source-role-stage-v1"
            or stage.get("status") != "complete" or stage.get("test_role_values_read") is not False):
        raise ValueError("source-role cache is incomplete or contains test-role reads")

    # The root review binds the cache payload to the original source digests.
    # Recheck its own file hash, reviewed status, and the exact stage receipt
    # binding; this deliberately does not rehash the 1.6 GB full-source digest
    # sidecar or claim that source_store performed a full payload verification.
    cache_review_path, cache_review = _verify_cache_manager_review(spec, stage_path)
    implementation = stage.get("implementation", {})
    if (Path(implementation.get("path", "")).resolve()
            != Path(spec["stage_implementation_path"]).resolve()
            or implementation.get("sha256") != spec["stage_implementation_sha256"]):
        raise ValueError("stage receipt was not produced by the bound source-stage implementation")
    manifest_path = Path(search_spec["role_manifest_path"]).resolve()
    if (_sha(manifest_path) != search_spec["role_manifest_sha256"]
            or stage.get("role_manifest", {}).get("path") != str(manifest_path)
            or stage.get("role_manifest", {}).get("sha256") != search_spec["role_manifest_sha256"]
            or stage.get("role_manifest", {}).get("manifest_id") != search_spec["role_manifest_id"]):
        raise ValueError("stage receipt is not bound to the search role manifest")
    audit = stage.get("role_audit", {})
    audit_path = Path(spec["role_audit_path"]).resolve()
    if (_sha(audit_path) != spec["role_audit_sha256"]
            or audit.get("path") != str(audit_path)
            or audit.get("sha256") != spec["role_audit_sha256"]):
        raise ValueError("stage receipt and independent role audit differ")
    if audit.get("schema") != "benchmark-manager-independent-role-audit-v1":
        raise ValueError("role audit schema is not the independently reviewed form")

    source = stage.get("source", {})
    source_spec = search_spec["inputs"]["source_vector_store_manifest"]
    source_manifest_path = Path(source_spec["vector_manifest_path"]).resolve()
    source_receipt_path = Path(source_spec["vector_receipt_path"]).resolve()
    if (_sha(source_manifest_path) != source_spec["vector_manifest_sha256"]
            or _sha(source_receipt_path) != source_spec["vector_receipt_sha256"]):
        raise ValueError("frozen original source manifest or verification receipt changed")
    source_identity = {
        "vector_manifest_path": str(Path(source_spec["vector_manifest_path"]).resolve()),
        "vector_manifest_sha256": source_spec["vector_manifest_sha256"],
        "vector_receipt_path": str(Path(source_spec["vector_receipt_path"]).resolve()),
        "vector_receipt_sha256": source_spec["vector_receipt_sha256"],
    }
    if (source.get("shape") != source_spec["shape"]
            or np.dtype(source.get("dtype")) != np.dtype(source_spec["dtype"])
            or {k: source.get(k) for k in source_identity} != source_identity):
        raise ValueError("staged cache source identity differs from the frozen search source")
    digest_identity = stage.get("source_row_digest_identity", {})
    digest_receipt = _load_json(source_receipt_path)
    expected_digest_path = Path(digest_receipt["digests"]["path"]).resolve()
    expected_digest_sha = digest_receipt["digests"]["sha256"]
    if (Path(digest_identity.get("path", "")).resolve() != expected_digest_path
            or digest_identity.get("sha256") != expected_digest_sha
            or Path(digest_identity.get("receipt_path", "")).resolve() != source_receipt_path
            or digest_identity.get("receipt_sha256") != source_spec["vector_receipt_sha256"]):
        raise ValueError("staged cache is not bound to the frozen full-source digest identity")
    qualification = stage.get("normalization_qualification", {})
    if (qualification.get("status") != "passed"
            or qualification.get("all_gathered_rows", {}).get("passed") is not True
            or qualification.get("public_dev_queries", {}).get("passed") is not True
            or qualification.get("arithmetic") != "projection_search._read_block; FP32 conversion then FP32 L2 normalization"
            or qualification.get("source_code_path") != str(Path(projection_search.__file__).resolve())
            or qualification.get("source_code_sha256") != spec["projection_search_sha256"]):
        raise ValueError("source cache lacks the exact frozen normalization qualification")

    manifest = _load_json(manifest_path)
    if manifest.get("dataset_id") != "monet-dino-full":
        raise ValueError("staged search is restricted to the registered full-DINO dataset")
    expected_roles = {"dev_queries", "ref_heldout", "proj_1m"}
    if set(spec["stage_roles"]) != expected_roles:
        raise ValueError("512K source cache must contain exactly dev, heldout, and proj_1m roles")
    role_bindings = {}
    for role in sorted(expected_roles):
        record = stage.get("roles", {}).get(role)
        if not isinstance(record, dict):
            raise ValueError(f"staged cache omitted public role {role}")
        manifest_selector = Path(manifest_path.parent / manifest["role_arrays"][role]).resolve()
        manifest_ids = Path(manifest_path.parent / manifest["role_id_arrays"][role]).resolve()
        vector_path = Path(record.get("vectors_path", "")).resolve()
        digest_path = Path(record.get("row_digests_path", "")).resolve()
        selector_path = Path(record.get("role_selector_path", "")).resolve()
        ids_path = Path(record.get("stable_ids_path", "")).resolve()
        count = int(manifest["role_sizes"][role])
        if (selector_path != manifest_selector or ids_path != manifest_ids
                or _sha(selector_path) != manifest["role_array_sha256"][role]
                or _sha(ids_path) != manifest["role_id_sha256"][role]
                or record.get("role_selector_sha256") != manifest["role_array_sha256"][role]
                or record.get("stable_ids_sha256") != manifest["role_id_sha256"][role]
                or not vector_path.is_file() or not digest_path.is_file()
                or _sha(vector_path) != record.get("vectors_sha256")
                or _sha(digest_path) != record.get("row_digests_sha256")):
            raise ValueError(f"staged {role} artifact or role identity binding changed")
        vectors = np.load(vector_path, mmap_mode="r", allow_pickle=False)
        digests = np.load(digest_path, mmap_mode="r", allow_pickle=False)
        expected_dim = int(source_spec["shape"][1])
        if (vectors.shape != (count, expected_dim) or vectors.dtype != np.dtype("<f2")
                or digests.shape != (count,) or digests.dtype != np.dtype("V16")):
            raise ValueError(f"staged {role} shape or dtype changed")
        if record.get("source_row_digest_content_sha256") != _array_sha(digests):
            raise ValueError(f"staged {role} row-digest content SHA mismatch")
        role_bindings[role] = {
            "vectors_path": str(vector_path), "vectors_sha256": record["vectors_sha256"],
            "row_digests_path": str(digest_path), "row_digests_sha256": record["row_digests_sha256"],
            "selector_path": str(selector_path), "selector_sha256": record["role_selector_sha256"],
            "stable_ids_path": str(ids_path), "stable_ids_sha256": record["stable_ids_sha256"],
            "rows": count, "shape": list(vectors.shape), "dtype": vectors.dtype.str,
        }
        del vectors, digests
    if set(stage.get("roles", {})) != expected_roles:
        raise ValueError("staged cache contains undeclared roles")
    if require_production_qualification:
        qualification_path = Path(spec["same_index_qualification_path"]).resolve()
        if _sha(qualification_path) != spec["same_index_qualification_sha256"]:
            raise ValueError("same-index qualification receipt SHA mismatch")
        q = _load_json(qualification_path)
        from experiments.benchmark_20261019 import qualify_staged_projection_search
        current_qualifier_path = Path(qualify_staged_projection_search.__file__).resolve()
        current_adapter_path = Path(__file__).resolve()
        if (q.get("schema") != "benchmark-dino-staged-source-search-same-index-qualification-v1"
                or q.get("status") != "passed" or q.get("same_index") is not True
                or q.get("stage_receipt_path") != str(stage_path.resolve())
                or q.get("stage_receipt_sha256") != spec["stage_receipt_sha256"]
                or q.get("cache_manager_review_path") != str(cache_review_path)
                or q.get("cache_manager_review_sha256") != spec["cache_manager_review_sha256"]
                or q.get("projection_search_path") != str(projection_search_path)
                or q.get("projection_search_sha256") != spec["projection_search_sha256"]
                or q.get("base_search_spec_path") != str(Path(spec["search_spec_path"]).resolve())
                or q.get("base_search_spec_sha256") != spec["search_spec_sha256"]
                or q.get("stage_adapter_path") != str(current_adapter_path)
                or q.get("stage_adapter_sha256") != _sha(current_adapter_path)
                or q.get("qualifier_path") != str(current_qualifier_path)
                or q.get("qualifier_sha256") != _sha(current_qualifier_path)):
            raise ValueError("same-index qualification does not bind the reviewed cache and frozen search")
        expected_roles = {"dev_queries": 4096, "ref_heldout": 128, "projection": 128}
        if set(q.get("role_results", {})) != set(expected_roles):
            raise ValueError("same-index qualification omitted or added public query roles")
        for name, row in q.get("role_results", {}).items():
            if (int(row.get("queries_compared", -1)) != expected_roles[name]
                    or row.get("normalizer_byte_exact") is not True
                    or row.get("same_index_candidate_bytes") is not True
                    or row.get("same_index_neighbors_bytes") is not True
                    or row.get("same_index_similarity_bytes") is not True
                    or row.get("same_index_final_neighbors_bytes") is not True):
                raise ValueError(f"same-index qualification lacks byte comparison for {name}")
    return stage, role_bindings


def run(spec_path: str | Path) -> dict:
    sys.path.insert(0, str(REPO))
    from basemap.run_controller import require_active_lease
    from experiments.benchmark_20261019 import projection_search
    from experiments.benchmark_20261019.source_store import open_verified_store

    spec_path = Path(spec_path).resolve()
    spec = _load_json(spec_path)
    if (_sha(Path(spec["stage_adapter_path"])) != spec["stage_adapter_sha256"]
            or Path(spec["stage_adapter_path"]).resolve() != Path(__file__).resolve()):
        raise ValueError("staged-search consumer path/SHA is not the bound current implementation")
    if (_sha(Path(spec["qualifier_path"])) != spec["qualifier_sha256"]
            or Path(spec["qualifier_path"]).resolve()
            != Path(__import__("experiments.benchmark_20261019.qualify_staged_projection_search",
                               fromlist=["__file__"]).__file__).resolve()):
        raise ValueError("staged-search qualifier path/SHA is not the bound current implementation")
    search_spec_path = Path(spec["search_spec_path"]).resolve()
    search_spec = _load_json(search_spec_path)
    stage_path = Path(spec["stage_receipt_path"]).resolve()
    stage, role_bindings = _verify_stage(
        spec, search_spec, stage_path, require_production_qualification=True)
    if (search_spec.get("query_roles") != ["dev_queries", "ref_heldout", "projection"]
            or int(search_spec.get("query_batch_rows", -1)) != 128
            or int(search_spec.get("audit_queries", -1)) != 128):
        raise ValueError("only the registered public 512K DINO search roles and batch-128 recipe are allowed")
    if any(role not in search_spec["roles"] for role in ("dev_queries", "ref_heldout", "projection")):
        raise ValueError("base search spec is missing one of the frozen public query roles")
    if Path(spec["output_dir"]).exists():
        raise FileExistsError(f"staged search output directory must be fresh: {spec['output_dir']}")

    # Confirm the original source, graph, gather, and role contract before
    # changing only query-vector read paths to the hash-bound byte cache.
    contract_spec = dict(search_spec)
    contract_spec["output_dir"] = spec["output_dir"]
    binding = projection_search.audit_manifest(contract_spec)
    lease = require_active_lease()
    started_utc = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    started = time.monotonic()
    out = Path(spec["output_dir"]).resolve()
    out.mkdir(parents=True, exist_ok=False)
    receipt_path = out / "search_receipt.json"
    verified_source = None
    try:
        import cupy as cp
        from cuvs.neighbors import cagra

        cp.get_default_memory_pool().set_limit(size=int(search_spec.get("gpu_memory_cap_bytes", 28 * 1024 ** 3)))
        verified_source = open_verified_store(search_spec["inputs"]["source_vector_store_manifest"])
        source_spec = search_spec["inputs"]["source_vector_store_manifest"]
        expected_source_identity = {
            "vector_manifest_path": str(Path(source_spec["vector_manifest_path"]).resolve()),
            "vector_manifest_sha256": source_spec["vector_manifest_sha256"],
            "vector_receipt_path": str(Path(source_spec["vector_receipt_path"]).resolve()),
            "vector_receipt_sha256": source_spec["vector_receipt_sha256"],
        }
        if verified_source.identity != expected_source_identity:
            raise ValueError("opened verified source identity differs from the frozen search source")
        roles = search_spec["roles"]
        train_spec = roles["train"]
        train_vectors = np.load(train_spec["vectors"], mmap_mode="r", allow_pickle=False)
        train_rows = None
        n_ref, dim = (int(train_spec["rows"]), int(train_vectors.shape[1]))
        if train_vectors.shape != (n_ref, dim) or dim != 1536 or train_vectors.dtype != np.dtype("<f2"):
            raise ValueError("frozen gathered DINO training vectors changed shape or dtype")
        train_ids_path = Path(train_spec["ids"]).resolve()
        train_ids = np.load(train_ids_path, mmap_mode="r", allow_pickle=False)
        ref_identity = projection_search._array_role_identity(train_spec)
        ref_order = (np.argsort(np.asarray(train_rows), kind="stable").astype(np.int64)
                     if train_rows is not None else np.arange(n_ref, dtype=np.int64))
        ref_inverse = np.empty(n_ref, dtype=np.int64)
        ref_inverse[ref_order] = np.arange(n_ref, dtype=np.int64)

        data = cp.empty((n_ref, dim), dtype=cp.float32)
        batch = int(search_spec["load_batch_rows"])
        upload_started = time.monotonic()
        for begin in range(0, n_ref, batch):
            end = min(begin + batch, n_ref)
            x = projection_search._read_block(train_vectors, None, begin, end)
            data[begin:end] = cp.asarray(x)
            require_active_lease()
        cp.cuda.Stream.null.synchronize()
        upload_seconds = time.monotonic() - upload_started
        build_started = time.monotonic()
        index_params = cagra.IndexParams(
            metric="sqeuclidean", graph_degree=int(search_spec["graph_degree"]),
            intermediate_graph_degree=int(search_spec["intermediate_graph_degree"]),
            build_algo=str(search_spec["build_algo"]),
            nn_descent_niter=int(search_spec["nn_descent_niter"]))
        index = cagra.build(index_params, data)
        cp.cuda.Stream.null.synchronize()
        index_build_seconds = time.monotonic() - build_started

        topk = int(search_spec["itopk_size"])
        width = int(search_spec["search_width"])
        candidates = int(search_spec["candidate_count"])
        query_batch = 128
        params = cagra.SearchParams(itopk_size=topk, search_width=width, max_queries=query_batch)
        query_results = {}
        search_started = time.monotonic()
        for query_name in search_spec["query_roles"]:
            role = roles[query_name]
            cache_name = "proj_1m" if query_name == "projection" else query_name
            staged_vectors_path = Path(role_bindings[cache_name]["vectors_path"])
            staged_vectors = np.load(staged_vectors_path, mmap_mode="r", allow_pickle=False)
            selectors = np.load(role["store_rows"], mmap_mode="r", allow_pickle=False)
            query_ids_path = Path(role["ids"]).resolve()
            query_ids = np.load(query_ids_path, mmap_mode="r", allow_pickle=False)
            n_query = int(role["rows"])
            if staged_vectors.shape != (n_query, dim) or len(selectors) != n_query or len(query_ids) != n_query:
                raise ValueError(f"staged query role {query_name} row count changed")
            query_identity = projection_search._array_role_identity(role)
            if np.intersect1d(train_ids, query_ids, assume_unique=True).size:
                raise ValueError(f"query role {query_name} overlaps frozen training IDs")
            query_order = np.argsort(np.asarray(selectors), kind="stable").astype(np.int64)
            nearest = np.empty((n_query, 15), dtype=np.int32)
            cosine = np.empty((n_query, 15), dtype=np.float32)
            for begin in range(0, n_query, query_batch):
                end = min(begin + query_batch, n_query)
                q_host = projection_search._read_block(
                    staged_vectors, None, begin, end, order=query_order)
                q = cp.asarray(q_host)
                _, raw = cagra.search(params, index, q, candidates)
                cand = cp.asarray(raw, dtype=cp.int64)
                if cand.shape != (end - begin, candidates):
                    raise RuntimeError(f"unexpected candidate shape {cand.shape} for {query_name}")
                if bool(cp.any((cand < 0) | (cand >= n_ref))):
                    raise RuntimeError("CAGRA returned invalid local reference IDs")
                cand.sort(axis=1)
                candidate_vectors = data[cand]
                sims = cp.einsum("qkd,qd->qk", candidate_vectors, q)
                duplicate = cp.zeros(cand.shape, dtype=cp.bool_)
                duplicate[:, 1:] = cand[:, 1:] == cand[:, :-1]
                sims[duplicate] = -cp.inf
                order = cp.argsort(-sims, axis=1, kind="stable")[:, :15]
                got = cp.take_along_axis(cand, order, axis=1)
                got_sims = cp.take_along_axis(sims, order, axis=1)
                if not bool(cp.isfinite(got_sims).all()):
                    raise RuntimeError("fewer than 15 unique CAGRA candidates")
                original_rows = query_order[begin:end]
                nearest[original_rows] = ref_order[cp.asnumpy(got)].astype(np.int32)
                cosine[original_rows] = cp.asnumpy(got_sims).astype(np.float32)
                require_active_lease()
            cp.cuda.Stream.null.synchronize()
            if np.any(np.diff(cosine, axis=1) > 2e-6):
                raise AssertionError("similarities are not descending")
            if np.any(np.diff(np.sort(nearest, axis=1), axis=1) == 0):
                raise AssertionError("duplicate reference IDs in CAGRA result")
            audit_n = min(int(search_spec["audit_queries"]), n_query)
            audit_rows = np.sort(np.random.default_rng(
                int(search_spec["audit_seed"])).choice(n_query, audit_n, replace=False)).astype(np.int32)
            q_audit = cp.empty((audit_n, dim), dtype=cp.float32)
            audit_sort_order = np.argsort(np.asarray(selectors)[audit_rows], kind="stable")
            audit_rows_physical = audit_rows[audit_sort_order]
            # Match the frozen exact-audit loader: normalize each selected row
            # independently, then stack in the audit's manifest order.
            audit_query_rows = []
            for physical_row in audit_rows_physical:
                q_row = projection_search._read_block(
                    staged_vectors, None, int(physical_row), int(physical_row) + 1)
                audit_query_rows.append(q_row[0])
            q_audit = cp.asarray(np.stack(audit_query_rows, axis=0)[np.argsort(audit_sort_order)])
            audit_started = time.monotonic()
            local_neighbors = ref_inverse[nearest[audit_rows]]
            audit = projection_search._audit_exact(
                cp, data, q_audit, local_neighbors,
                np.arange(audit_n, dtype=np.int32), 15)
            audit["seconds"] = time.monotonic() - audit_started
            mean_gate = float(search_spec["gate_mean_recall"])
            p10_gate = float(search_spec["gate_p10_recall"])
            audit["gate"] = {"mean_minimum": mean_gate, "p10_minimum": p10_gate,
                             "passed": audit["mean_recall_at_15"] >= mean_gate
                             and audit["p10_recall_at_15"] >= p10_gate}
            paths = {"nearest_indices": out / f"{query_name}.nearest_indices.npy",
                     "cosine_similarities": out / f"{query_name}.cosine_similarities.npy",
                     "audit_query_rows": out / f"{query_name}.audit_query_rows.npy",
                     "read_order": out / f"{query_name}.read_order.npy"}
            for key, value in (("nearest_indices", nearest), ("cosine_similarities", cosine),
                               ("audit_query_rows", audit_rows), ("read_order", query_order)):
                np.save(paths[key], value, allow_pickle=False)
            query_results[query_name] = {
                "query_identity": query_identity, "query_rows": n_query,
                "exact_sample_audit": audit,
                "staged_cache_role": cache_name,
                "artifacts": {key: {"path": str(path), "sha256": _sha(path),
                                    "bytes": path.stat().st_size}
                              for key, path in paths.items()},
            }
            del staged_vectors, selectors, query_ids, q_audit
        cp.cuda.Stream.null.synchronize()
        search_seconds = time.monotonic() - search_started
        np.save(out / "reference_read_order.npy", ref_order, allow_pickle=False)
        overall_gate = all(item["exact_sample_audit"]["gate"]["passed"]
                           for item in query_results.values())
        result = {
            "status": "complete" if overall_gate else "quality_gate_failed",
            "started_utc": started_utc, "elapsed_seconds": time.monotonic() - started,
            "dataset": search_spec["dataset"], "role_names": list(query_results),
            "reference_identity": ref_identity, "query_results": query_results,
            "role_manifest_id": search_spec["role_manifest_id"],
            "role_manifest_sha256": search_spec["role_manifest_sha256"],
            "role_manifest": binding,
            "reference_rows": n_ref,
            "query_rows": {name: item["query_rows"] for name, item in query_results.items()},
            "dimensions": dim,
            "search_config": {"metric": "sqeuclidean on FP32 unit vectors",
                              "index_params": {"graph_degree": index_params.graph_degree,
                                               "intermediate_graph_degree": index_params.intermediate_graph_degree,
                                               "build_algo": index_params.build_algo,
                                               "nn_descent_niter": index_params.nn_descent_niter},
                              "itopk_size": topk, "search_width": width,
                              "candidate_count": candidates, "query_batch_rows": query_batch,
                              "rerank": "FP32 cosine; candidate local-row stable tie-break"},
            "source_ordering": {"method": "stable argsort by original global source row, scatter to manifest order",
                                "reference_role_row_permutation": {"path": str(out / "reference_read_order.npy"),
                                                                   "sha256": _sha(out / "reference_read_order.npy")}},
            "source_stage": {"receipt_path": str(stage_path),
                             "receipt_sha256": spec["stage_receipt_sha256"],
                             "implementation": stage.get("implementation"),
                             "cache_manager_review_path": spec["cache_manager_review_path"],
                             "cache_manager_review_sha256": spec["cache_manager_review_sha256"],
                             "same_index_qualification_path": spec["same_index_qualification_path"],
                             "same_index_qualification_sha256": spec["same_index_qualification_sha256"],
                             "normalization_qualification": stage.get("normalization_qualification"),
                             "roles": role_bindings},
            "reference_vector_source": {"path": str(train_spec["vectors"]),
                                         "store_rows_sha256": _sha(Path(train_spec["store_rows"]))},
            "timing_seconds": {"reference_upload": upload_seconds,
                               "index_build": index_build_seconds,
                               "query_search_and_rerank": search_seconds,
                               "exact_recall_audit": {name: item["exact_sample_audit"]["seconds"]
                                                      for name, item in query_results.items()}},
            "exact_sample_audit": {name: item["exact_sample_audit"] for name, item in query_results.items()},
            "stage_adapter": {"path": str(Path(__file__).resolve()), "sha256": _sha(Path(__file__).resolve()),
                              "spec_path": str(spec_path), "spec_sha256": _sha(spec_path),
                              "base_search_spec_path": str(search_spec_path),
                              "base_search_spec_sha256": spec["search_spec_sha256"]},
            "code_sha256": _sha(Path(projection_search.__file__).resolve()),
            "gpu_lease_controller_id": lease.get("controller_id"),
        }
        from experiments.benchmark_20261019.projection_search import write
        write(receipt_path, result)
        return result
    except BaseException as exc:
        result = {"status": "failed", "error": repr(exc),
                  "traceback": traceback.format_exc(), "elapsed_seconds": time.monotonic() - started,
                  "stage_receipt_path": str(stage_path),
                  "stage_receipt_sha256": spec.get("stage_receipt_sha256"),
                  "adapter_path": str(Path(__file__).resolve()),
                  "adapter_sha256": _sha(Path(__file__).resolve())}
        from experiments.benchmark_20261019.projection_search import write
        write(receipt_path, result)
        return result
    finally:
        if verified_source is not None:
            verified_source.close()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("spec")
    args = parser.parse_args()
    result = run(args.spec)
    print(json.dumps({k: result.get(k) for k in
                      ("status", "dataset", "role_names", "reference_rows", "query_rows", "elapsed_seconds", "error")},
                     sort_keys=True), flush=True)
    return 0 if result.get("status") == "complete" else 1


if __name__ == "__main__":
    raise SystemExit(main())
