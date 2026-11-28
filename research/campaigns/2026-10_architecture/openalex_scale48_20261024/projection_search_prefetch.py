"""CAGRA source-neighbor search for batched frozen UMAP insertion roles."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import resource
import sys
import time
import traceback

import numpy as np

os.environ.setdefault("NVIDIA_TF32_OVERRIDE", "0")
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def array_sha(value: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(value).view(np.uint8)).hexdigest()


def derive_source_search_gate_artifacts(spec: dict) -> dict[str, str]:
    """Derive the gate inputs from the exact graph, gather and source audit.

    A test-search spec may carry a human-reviewed ``test_gate_artifacts``
    declaration for readability, but that declaration is never trusted as the
    consumed-artifact set. It must exactly match paths consumed by this spec.
    """
    def bound_file(path_value, sha_value, label):
        if not path_value or not sha_value:
            raise ValueError(f"sealed source search requires bound {label} path and SHA256")
        path = Path(path_value).resolve()
        if not path.is_file() or sha(path) != sha_value:
            raise ValueError(f"sealed source search {label} binding changed: {path}")
        return str(path)

    artifacts = {
        "graph_receipt": bound_file(spec.get("graph_receipt_path"),
                                    spec.get("graph_receipt_sha256"), "graph receipt"),
        "gather_receipt": bound_file(spec.get("gather_receipt_path"),
                                     spec.get("gather_receipt_sha256"), "gather receipt"),
    }
    inputs = spec.get("inputs", {})
    sharded = inputs.get("source_vector_store_manifest")
    if sharded is not None:
        source_identity = spec.get("source_vector_store_identity")
        source_keys = {"vector_manifest_path", "vector_manifest_sha256",
                       "vector_receipt_path", "vector_receipt_sha256"}
        if (not isinstance(source_identity, dict) or not source_keys.issubset(sharded)
                or {key: source_identity.get(key) for key in source_keys}
                   != {key: sharded.get(key) for key in source_keys}):
            raise ValueError("sealed source-search source identity differs from verified source spec")
        source_receipt_path = sharded.get("vector_receipt_path")
        source_receipt_sha = sharded.get("vector_receipt_sha256")
    else:
        source_identity = spec.get("source_vector_store_identity")
        if not isinstance(source_identity, dict):
            raise ValueError("sealed source search lacks verified source-store identity")
        source_receipt_path = source_identity.get("verification_receipt_path")
        source_receipt_sha = source_identity.get("verification_receipt_sha256")
    artifacts["source_store_verification_receipt"] = bound_file(
        source_receipt_path, source_receipt_sha, "source verification receipt")

    declared = spec.get("test_gate_artifacts")
    if declared is not None:
        normalized = {}
        if not isinstance(declared, dict):
            raise ValueError("test_gate_artifacts must be an artifact-name/path mapping")
        for name, value in declared.items():
            if isinstance(value, dict):
                value = value.get("path")
            normalized[name] = str(Path(value).resolve()) if value else value
        if normalized != artifacts:
            raise ValueError("declared test_gate_artifacts substitute files not consumed by this spec")
    return artifacts


def audit_smoke_manifest(spec: dict) -> dict:
    path = Path(spec["role_manifest_path"]).resolve()
    if sha(path) != spec["role_manifest_sha256"]:
        raise ValueError("role manifest SHA256 mismatch")
    manifest = json.loads(path.read_text())
    if manifest.get("manifest_id") != spec.get("role_manifest_id"):
        raise ValueError("role manifest ID mismatch")
    identity = spec.get("source_identity")
    if not isinstance(identity, dict) or not identity:
        raise ValueError("source store identity binding is required")
    store = Path(identity["path"]).resolve()
    st = store.stat()
    if st.st_size != int(identity["bytes"]) or st.st_mtime_ns != int(identity["mtime_ns"]):
        raise ValueError("source store stat changed after role manifest verification")
    receipt = Path(identity["verification_receipt_path"]).resolve()
    if sha(receipt) != identity["verification_receipt_sha256"]:
        raise ValueError("source store verification receipt SHA mismatch")
    source_receipt = json.loads(receipt.read_text())
    file_info = source_receipt.get("files", {}).get(store.name, {})
    if file_info.get("sha256") != identity["sha256"] or int(file_info.get("bytes", -1)) != st.st_size:
        raise ValueError("source store identity is not bound by the upstream receipt")
    for role in spec["roles"].values():
        manifest_role = manifest["roles"][role["manifest_role"]]
        for key, expected_key in (("ids", "ordered_ids_sha256"),
                                  ("store_rows", "store_rows_sha256"),
                                  ("vectors", "vectors_sha256")):
            array = np.load(role[key], mmap_mode="r", allow_pickle=False)
            if array_sha(array) != manifest_role[expected_key]:
                raise ValueError(f"{role['manifest_role']} {key} array differs from role manifest")
    return {"path": str(path), "sha256": spec["role_manifest_sha256"],
            "manifest_id": spec["role_manifest_id"],
            "source_store_identity": identity}


def audit_manifest(spec: dict) -> dict:
    """Validate either the explicit smoke fixture or production role contract."""
    path = Path(spec["role_manifest_path"]).resolve()
    manifest = json.loads(path.read_text())
    if manifest.get("schema") in {
            "latent-basemap-benchmark-roles-v1",
            "latent-basemap-benchmark-partial-roles-v1"}:
        from experiments.benchmark_20261019.native_fit import audit_spec_contract
        # The production search spec includes the complete disjoint roles
        # required by the shared contract auditor. A sealed query is audited by
        # its separate source_search gate before it is added to this copy.
        contract_spec = spec
        if "test_queries" in spec.get("query_roles", []):
            contract_spec = {**spec,
                             "roles": {name: role for name, role in spec["roles"].items()
                                       if name != "test_queries"},
                             "query_roles": [name for name in spec["query_roles"]
                                             if name != "test_queries"]}
        contract = audit_spec_contract(contract_spec)
        graph_path = Path(spec["graph_receipt_path"]).resolve()
        if sha(graph_path) != spec["graph_receipt_sha256"]:
            raise ValueError("qualified train graph receipt SHA mismatch")
        graph = json.loads(graph_path.read_text())
        from experiments.benchmark_20261019.native_fit import validate_graph_role_binding
        validate_graph_role_binding(
            graph, role_manifest_id=spec["role_manifest_id"],
            train_ids_manifest_sha256=contract["role_id_manifest_sha256"]["train"],
            train_store_rows_manifest_sha256=contract["role_store_rows_manifest_sha256"]["train"])
        vectors_path = Path(spec["roles"]["train"]["vectors"]).resolve()
        source_info = graph.get("source_vectors", {})
        if (Path(source_info.get("path", "")).resolve() != vectors_path
                or sha(vectors_path) != source_info.get("sha256")):
            raise ValueError("source search training vectors differ from qualified graph vectors")
        gather_path = Path(spec["gather_receipt_path"]).resolve()
        graph_gather = graph.get("gather_receipt", {})
        if (sha(gather_path) != spec["gather_receipt_sha256"]
                or graph_gather.get("sha256") != spec["gather_receipt_sha256"]
                or graph_gather.get("path") != str(gather_path)):
            raise ValueError("source search gather receipt is unbound to qualified graph")
        return {**contract, "graph_receipt_path": str(graph_path),
                "graph_receipt_sha256": spec["graph_receipt_sha256"],
                "gather_receipt_path": str(gather_path),
                "gather_receipt_sha256": spec["gather_receipt_sha256"]}
    return audit_smoke_manifest(spec)


def write(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")
    os.replace(tmp, path)


def rerank_candidates_numpy(reference: np.ndarray, query: np.ndarray,
                           candidates: np.ndarray, k: int = 15):
    """FP32 cosine rerank with unique IDs and stable ID tie-breaks (fixture helper)."""
    ref = np.asarray(reference, dtype=np.float32)
    q = np.asarray(query, dtype=np.float32)
    ids = np.asarray(candidates)
    if ref.ndim != 2 or q.ndim != 2 or ref.shape[1] != q.shape[1]:
        raise ValueError("reference/query dimensions differ")
    if ids.ndim != 2 or ids.shape[0] != len(q) or ids.shape[1] < k:
        raise ValueError("candidate shape must be (n_query, at least k)")
    if ids.dtype.kind not in "iu" or np.any(ids < 0) or np.any(ids >= len(ref)):
        raise ValueError("candidate IDs are invalid")
    ref = ref / np.linalg.norm(ref, axis=1, keepdims=True)
    q = q / np.linalg.norm(q, axis=1, keepdims=True)
    out_ids = np.empty((len(q), k), dtype=np.int32)
    out_sims = np.empty((len(q), k), dtype=np.float32)
    for row in range(len(q)):
        unique = np.unique(ids[row].astype(np.int64))
        if len(unique) < k:
            raise ValueError("too few unique candidates")
        sims = ref[unique] @ q[row]
        order = np.lexsort((unique, -sims))[:k]
        out_ids[row] = unique[order].astype(np.int32)
        out_sims[row] = sims[order]
    return out_ids, out_sims


def _role_matrix(spec: dict, role: dict, verified_source=None) -> tuple[np.ndarray, np.ndarray | None]:
    if "vectors" in role:
        matrix = np.load(role["vectors"], mmap_mode="r", allow_pickle=False)
        if matrix.ndim != 2 or len(matrix) != int(role["rows"]):
            raise ValueError(f"invalid direct vector matrix for role {role['name']}")
        return matrix, None
    if verified_source is not None:
        store = verified_source
    else:
        store = np.load(spec["inputs"]["source_vector_store"], mmap_mode="r", allow_pickle=False)
    rows = np.load(role["store_rows"], mmap_mode="r", allow_pickle=False)
    if rows.ndim != 1 or len(rows) != int(role["rows"]) or rows.dtype.kind not in "iu":
        raise ValueError(f"invalid store row selector for {role['name']}")
    if rows.dtype.kind == "i" and np.any(rows < 0) or np.any(rows >= len(store)):
        raise ValueError(f"out of bounds store selector for {role['name']}")
    return store, rows


def _read_block(store: np.ndarray, rows: np.ndarray | None, start: int, end: int,
                order: np.ndarray | None = None) -> np.ndarray:
    role_rows = order[start:end] if order is not None else np.arange(start, end)
    idx = rows[role_rows] if rows is not None else role_rows
    if hasattr(store, "read_rows"):
        x = np.asarray(store.read_rows(idx, dtype=np.float32), dtype=np.float32)
        store.release()
    else:
        x = np.asarray(store[idx], dtype=np.float32)
    mmap_obj = getattr(store, "_mmap", None)
    if mmap_obj is not None:
        try:
            import mmap
            mmap_obj.madvise(mmap.MADV_DONTNEED)
        except (AttributeError, OSError):
            pass
    norm = np.linalg.norm(x, axis=1, keepdims=True)
    if np.any(norm == 0) or not np.isfinite(norm).all():
        raise ValueError("projection source rows must have finite nonzero norm")
    return x / norm


def _array_role_identity(role: dict) -> dict:
    ids_path = Path(role["ids"]).resolve()
    ids = np.load(ids_path, mmap_mode="r", allow_pickle=False)
    if (ids.dtype.kind not in "iu" or ids.shape != (int(role["rows"]),)
            or (ids.dtype.kind == "u" and ids.size and int(ids.max()) > np.iinfo(np.int64).max)):
        raise ValueError(f"{role['name']} IDs must be aligned integers representable as int64")
    if len(np.unique(ids)) != len(ids):
        raise ValueError(f"duplicate stable IDs in role {role['name']}")
    return {"name": role["name"], "ids_path": str(ids_path), "ids_sha256": sha(ids_path),
            "rows": len(ids), "store_rows_sha256": sha(Path(role["store_rows"])) if role.get("store_rows") else None}


def _audit_exact(cp, data, queries, neighbors, sample_rows, k: int) -> dict:
    values = []
    for row in sample_rows:
        q = queries[int(row)]
        scores = data @ q
        threshold = cp.partition(scores, len(data) - k)[len(data) - k]
        strict = int(cp.count_nonzero(scores > threshold).get())
        ties = int(cp.count_nonzero(scores == threshold).get())
        candidates = cp.asarray(neighbors[int(row)], dtype=cp.int64)
        candidate_scores = scores[candidates]
        above = int(cp.count_nonzero(candidate_scores > threshold).get())
        tied = int(cp.count_nonzero(candidate_scores == threshold).get())
        slots = max(0, k - strict)
        values.append((above + tied * slots / max(ties, 1)) / k)
    arr = np.asarray(values, dtype=np.float64)
    return {"queries": int(len(arr)), "mean_recall_at_15": float(arr.mean()),
            "p10_recall_at_15": float(np.quantile(arr, .10)),
            "minimum_recall_at_15": float(arr.min()),
            "fractional_boundary_ties": True,
            "method": "exhaustive FP32 cosine against complete frozen reference support"}


def build(spec_path: str) -> dict:
    sys.path.insert(0, str(REPO))
    from basemap.run_controller import require_active_lease
    lease = require_active_lease()
    started_utc = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    spec_file = Path(spec_path).resolve()
    spec = json.loads(spec_file.read_text())
    test_gate = None
    if "test_queries" in spec.get("query_roles", []):
        if "test_queries" in spec.get("roles", {}):
            raise ValueError("sealed query role paths are sourced from the gated role manifest")
        from experiments.benchmark_20261019.gated_test_inference import authorize_and_load_test_role
        consumed_artifacts = derive_source_search_gate_artifacts(spec)
        authorized = authorize_and_load_test_role(
            spec, purpose="source_search", artifacts=consumed_artifacts)
        test_gate = authorized["gate"]
        spec["roles"] = dict(spec["roles"])
        spec["roles"]["test_queries"] = {
            "name": "test_queries", "manifest_role": "test_queries",
            "rows": len(authorized["ids"]), "ids": str(authorized["ids_path"]),
            "store_rows": str(authorized["selector_path"]),
        }
    manifest_binding = audit_manifest(spec)
    out = Path(spec["output_dir"]).resolve()
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"output directory must be empty: {out}")
    out.mkdir(parents=True, exist_ok=True)
    receipt_path = out / "search_receipt.json"
    started = time.monotonic()
    verified_source = None
    try:
        import cupy as cp
        from cuvs.neighbors import cagra
        memory_cap = int(spec.get("gpu_memory_cap_bytes", 28 * 1024 ** 3))
        cp.get_default_memory_pool().set_limit(size=memory_cap)
        production = json.loads(Path(spec["role_manifest_path"]).read_text()).get(
            "schema") in {"latent-basemap-benchmark-roles-v1",
                           "latent-basemap-benchmark-partial-roles-v1"}
        if production and spec["inputs"].get("source_vector_store_manifest") is not None:
            from experiments.benchmark_20261019.source_store import open_verified_store
            verified_source = open_verified_store(spec["inputs"]["source_vector_store_manifest"])
        if production:
            refs_spec = {"name": "train", **spec["roles"]["train"]}
            query_specs = [{"name": name, **spec["roles"][name]}
                           for name in spec["query_roles"]]
        else:
            refs_spec = {"name": "ref", **spec["roles"]["reference"]}
            query_specs = [{"name": spec.get("role_name", "dev_queries"),
                            **spec["roles"]["queries"]}]
        ref_identity = _array_role_identity(refs_spec)
        ref_store, ref_rows = _role_matrix(spec, refs_spec, verified_source)
        n_ref, dim = int(refs_spec["rows"]), int(ref_store.shape[1])
        query_inputs = []
        reference_ids = np.load(refs_spec["ids"], mmap_mode="r", allow_pickle=False)
        for queries_spec in query_specs:
            query_identity = _array_role_identity(queries_spec)
            query_store, query_rows = _role_matrix(spec, queries_spec, verified_source)
            n_query = int(queries_spec["rows"])
            if int(ref_store.shape[1]) != int(query_store.shape[1]):
                raise ValueError("reference and query source dimensions differ")
            if np.intersect1d(reference_ids,
                              np.load(queries_spec["ids"], mmap_mode="r", allow_pickle=False),
                              assume_unique=True).size:
                raise ValueError("query IDs overlap frozen reference IDs")
            if n_query == 0:
                raise ValueError("query role must be nonempty")
            query_order = (np.argsort(np.asarray(query_rows), kind="stable").astype(np.int64)
                           if query_rows is not None else np.arange(n_query, dtype=np.int64))
            query_inputs.append((queries_spec, query_identity, query_store, query_rows,
                                 n_query, query_order))
        if n_ref < 32 or not query_inputs:
            raise ValueError("reference support must have >=32 rows and query roles must be nonempty")

        # Read selectors in physical source order to avoid random 8192-row
        # gathers from a very large mmap. Permutations are retained and hashed;
        # final neighbor and query IDs are scattered back to manifest order.
        ref_order = (np.argsort(np.asarray(ref_rows), kind="stable").astype(np.int64)
                     if ref_rows is not None else np.arange(n_ref, dtype=np.int64))
        ref_inverse = np.empty(n_ref, dtype=np.int64)
        ref_inverse[ref_order] = np.arange(n_ref, dtype=np.int64)

        data = cp.empty((n_ref, dim), dtype=cp.float32)
        load_rows = int(spec.get("load_batch_rows", 16384))
        upload_started = time.monotonic()
        for begin in range(0, n_ref, load_rows):
            end = min(begin + load_rows, n_ref)
            data[begin:end] = cp.asarray(_read_block(ref_store, ref_rows, begin, end,
                                                       order=ref_order))
            require_active_lease()
        cp.cuda.Stream.null.synchronize()
        upload_seconds = time.monotonic() - upload_started
        build_started = time.monotonic()
        index_params = cagra.IndexParams(
            metric="sqeuclidean", graph_degree=int(spec.get("graph_degree", 64)),
            intermediate_graph_degree=int(spec.get("intermediate_graph_degree", 128)),
            build_algo=str(spec.get("build_algo", "nn_descent")),
            nn_descent_niter=int(spec.get("nn_descent_niter", 20)))
        index = cagra.build(index_params, data)
        cp.cuda.Stream.null.synchronize()
        index_build_seconds = time.monotonic() - build_started

        topk = int(spec.get("itopk_size", 256))
        width = int(spec.get("search_width", 8))
        candidates = int(spec.get("candidate_count", 128))
        batch = int(spec.get("query_batch_rows", 128))
        params = cagra.SearchParams(itopk_size=topk, search_width=width, max_queries=batch)
        query_results = {}
        search_started = time.monotonic()
        from experiments.openalex_scale48_20261024.source_read_cache import SourceReadCache
        qualification_path = Path(spec['source_read_cache_qualification'])
        qualified = json.loads(qualification_path.read_text())
        cache_path = HERE/'source_read_cache.py'
        assert qualified['status'] == 'passed'
        assert qualified['core'] == {'path': str(cache_path), 'sha256': sha(cache_path)}
        assert qualified['original_runner']['sha256'] == sha(REPO/'experiments/benchmark_20261019/projection_search.py')
        assert qualified['source_store']['sha256'] == sha(REPO/'experiments/benchmark_20261019/source_store.py')
        for (queries_spec, query_identity, query_store, query_rows,
             n_query, query_order) in query_inputs:
            reader = SourceReadCache(query_store, query_rows, query_order, prefetch_rows=8192)
            nearest = np.empty((n_query, 15), dtype=np.int32)
            cosine = np.empty((n_query, 15), dtype=np.float32)
            for begin in range(0, n_query, batch):
                end = min(begin + batch, n_query)
                q_host = reader.read(begin, end)
                q = cp.asarray(q_host)
                _, raw = cagra.search(params, index, q, candidates)
                cand = cp.asarray(raw, dtype=cp.int64)
                if cand.shape != (end - begin, candidates):
                    raise RuntimeError(f"unexpected CAGRA candidate shape {cand.shape}")
                if bool(cp.any((cand < 0) | (cand >= n_ref))):
                    raise RuntimeError("CAGRA returned an invalid local reference ID")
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
                    raise RuntimeError("fewer than 15 unique CAGRA candidates for a query")
                original_query_rows = query_order[begin:end]
                nearest[original_query_rows] = ref_order[cp.asnumpy(got)].astype(np.int32)
                cosine[original_query_rows] = cp.asnumpy(got_sims).astype(np.float32)
                require_active_lease()
            cp.cuda.Stream.null.synchronize()
            if np.any(np.diff(cosine, axis=1) > 2e-6):
                raise AssertionError("cosine similarities must be sorted descending")
            if np.any(np.diff(np.sort(nearest, axis=1), axis=1) == 0):
                raise AssertionError("duplicate local reference IDs in query graph")
            audit_n = min(int(spec.get("audit_queries", 128)), n_query)
            audit_rows = np.sort(np.random.default_rng(
                int(spec.get("audit_seed", 20261019))).choice(
                    n_query, audit_n, replace=False)).astype(np.int32)
            q_audit = cp.empty((audit_n, dim), dtype=cp.float32)
            for begin in range(0, audit_n, batch):
                end = min(begin + batch, audit_n)
                rows_audit = audit_rows[begin:end]
                q_audit[begin:end] = cp.asarray(np.stack([
                    _read_block(query_store, query_rows, int(row), int(row) + 1)[0]
                    for row in rows_audit]))
            audit_started = time.monotonic()
            audit_neighbors_sorted = ref_inverse[nearest[audit_rows]]
            audit = _audit_exact(cp, data, q_audit, audit_neighbors_sorted,
                                 np.arange(audit_n, dtype=np.int32), 15)
            audit["seconds"] = time.monotonic() - audit_started
            mean_gate = float(spec.get("gate_mean_recall", .95))
            p10_gate = float(spec.get("gate_p10_recall", .90))
            audit["gate"] = {"mean_minimum": mean_gate, "p10_minimum": p10_gate,
                             "passed": audit["mean_recall_at_15"] >= mean_gate
                             and audit["p10_recall_at_15"] >= p10_gate}
            role_name = queries_spec["name"]
            paths = {
                "nearest_indices": out / f"{role_name}.nearest_indices.npy",
                "cosine_similarities": out / f"{role_name}.cosine_similarities.npy",
                "audit_query_rows": out / f"{role_name}.audit_query_rows.npy",
                "read_order": out / f"{role_name}.read_order.npy",
            }
            for key, value in (("nearest_indices", nearest), ("cosine_similarities", cosine),
                               ("audit_query_rows", audit_rows), ("read_order", query_order)):
                np.save(paths[key], value, allow_pickle=False)
            query_results[role_name] = {
                "query_identity": query_identity, "query_rows": n_query,
                "exact_sample_audit": audit, "source_read_cache": reader.receipt(),
                "artifacts": {key: {"path": str(path), "sha256": sha(path),
                                    "bytes": path.stat().st_size}
                              for key, path in paths.items()},
            }
        cp.cuda.Stream.null.synchronize()
        search_seconds = time.monotonic() - search_started
        np.save(out / "reference_read_order.npy", ref_order, allow_pickle=False)
        overall_gate = all(item["exact_sample_audit"]["gate"]["passed"]
                           for item in query_results.values())
        results = {
            "status": "complete" if overall_gate else "quality_gate_failed",
            "started_utc": started_utc, "elapsed_seconds": time.monotonic() - started,
            "dataset": spec["dataset"], "role_names": list(query_results),
            "reference_identity": ref_identity, "query_results": query_results,
            "source_ordering": {
                "method": "stable argsort by global source-store row, then scatter to manifest order",
                "reference_role_row_permutation": {"path": str(out / "reference_read_order.npy"),
                                                    "sha256": sha(out / "reference_read_order.npy")},
            },
            "role_manifest_id": spec.get("role_manifest_id"),
            "role_manifest_sha256": spec.get("role_manifest_sha256"),
            "role_manifest": manifest_binding,
            "test_gate": test_gate,
            "reference_vector_source": {"path": str(ref_store.filename) if isinstance(ref_store, np.memmap) else
                                         (str(spec["inputs"]["source_vector_store_manifest"]["vector_manifest_path"])
                                          if verified_source is not None else None),
                                         "store_rows_sha256": sha(Path(refs_spec["store_rows"])) if refs_spec.get("store_rows") else None},
            "reference_rows": n_ref,
            "query_rows": {name: item["query_rows"] for name, item in query_results.items()},
            "dimensions": dim,
            "search_config": {"metric": "sqeuclidean on FP32 unit vectors",
                              "index_params": {"graph_degree": index_params.graph_degree,
                                               "intermediate_graph_degree": index_params.intermediate_graph_degree,
                                               "build_algo": index_params.build_algo,
                                               "nn_descent_niter": index_params.nn_descent_niter},
                              "itopk_size": topk, "search_width": width,
                              "candidate_count": candidates, "query_batch_rows": batch,
                              "rerank": "FP32 cosine; candidate local-row stable tie-break"},
            "cuVS_version": __import__("importlib.metadata", fromlist=["version"]).version("cuvs-cu12"),
            "timing_seconds": {"reference_upload": upload_seconds,
                               "index_build": index_build_seconds,
                               "query_search_and_rerank": search_seconds,
                               "exact_recall_audit": {name: item["exact_sample_audit"]["seconds"]
                                                      for name, item in query_results.items()}},
            "exact_sample_audit": {name: item["exact_sample_audit"]
                                   for name, item in query_results.items()},
            "artifacts": {"reference_read_order": {
                "path": str(out / "reference_read_order.npy"),
                "sha256": sha(out / "reference_read_order.npy"),
                "bytes": (out / "reference_read_order.npy").stat().st_size}},
            "code_sha256": sha(Path(__file__)),
            "source_read_cache_qualification": {"path": str(qualification_path), "sha256": sha(qualification_path)},
            "source_read_cache_core": {"path": str(cache_path), "sha256": sha(cache_path)},
            "torch_free_max_rss_bytes": int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024),
            "gpu_lease_controller_id": lease.get("controller_id"),
        }
        write(receipt_path, results)
        return results
    except BaseException as exc:
        result = {"status": "failed", "error": repr(exc),
                  "traceback": traceback.format_exc(), "elapsed_seconds": time.monotonic() - started}
        write(receipt_path, result)
        return result
    finally:
        if verified_source is not None:
            verified_source.close()


def main() -> int:
    if len(sys.argv) != 2:
        print(f"usage: {sys.executable} {Path(__file__).name} SPEC.json", file=sys.stderr)
        return 2
    result = build(sys.argv[1])
    print(json.dumps({k: result.get(k) for k in
                      ("status", "dataset", "role_name", "reference_rows", "query_rows", "elapsed_seconds", "error")},
                     sort_keys=True), flush=True)
    return 0 if result.get("status") == "complete" else 1


if __name__ == "__main__":
    raise SystemExit(main())
