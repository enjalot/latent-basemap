"""Fit one CPU UMAP baseline from a benchmark k=15 graph and save artifacts.

Run with `/data/latent-basemap/umap06dev-env/bin/python run.py SPEC.json`.
The outer scheduler owns deadline, CPU, memory, disk and lease enforcement.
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

import numpy as np
from scipy import sparse

HERE = Path('/home/enjalot/code/latent-basemap/experiments/benchmark_20261019')
sys.path.insert(0, str(HERE))
from methods import adapt_graph, recipe, umap_source_identity


def _sha_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _sha_json(value: object) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def _write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")
    temp.replace(path)


def _load(path: str | None, *, mmap: bool = True) -> np.ndarray | None:
    if path is None:
        return None
    return np.load(path, mmap_mode="r" if mmap else None, allow_pickle=False)


def _save_coordinate(output: Path, role: str, coords: np.ndarray) -> dict[str, object]:
    path = output / "coords" / f"{role}.npy"
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".tmp")
    with temp.open("wb") as handle:
        np.save(handle, np.asarray(coords, dtype=np.float32), allow_pickle=False)
    temp.replace(path)
    return {"path": str(path), "sha256": _sha_file(path), "shape": list(coords.shape),
            "dtype": "float32", "bytes": path.stat().st_size}


def _save_layout_state(output: Path, graph: sparse.csr_matrix) -> dict[str, object]:
    path = output / "model" / "layout_graph.npz"
    path.parent.mkdir(parents=True, exist_ok=True)
    sparse.save_npz(path, graph, compressed=False)
    return {"path": str(path), "sha256": _sha_file(path), "shape": list(graph.shape),
            "nnz": int(graph.nnz), "bytes": path.stat().st_size,
            "purpose": "UMAP fuzzy layout graph used by the fitted baseline"}


def _project_roles(output: Path, train_coords: np.ndarray,
                   projections: dict[str, object], *,
                   fit_negative_sample_rate: int,
                   default_seed: int, batch_size: int,
                   query_threads: int, roles: dict,
                   role_manifest_id: str,
                   train_identity: dict) -> dict[str, object]:
    if not projections:
        return {"roles": {}, "batch_permutation_qualification": None}
    # The frozen insertion implementation was previously qualified in the
    # hierarchy campaign. Its inputs are source-space exact neighbors and
    # cosine similarities against the frozen training rows.
    sys.path.insert(0, str(HERE.parent / "hierarchy"))
    from umap_frozen_transform import insert
    import numba

    vendor_root = Path("/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017/window-umap-source-v1")
    vendor_manifest = vendor_root / "manifest.json"
    insertion_code = Path(__file__).resolve().parents[1] / "hierarchy" / "umap_frozen_transform.py"
    query_code = insertion_code.with_name("umap_query_parallel.py")
    old_threads = numba.get_num_threads()
    numba.set_num_threads(query_threads)

    results: dict[str, object] = {}
    qualification = None
    try:
        for role, spec_any in projections.items():
            spec = dict(spec_any)
            nearest = _load(str(spec["nearest_indices"]), mmap=True)
            cosine = _load(str(spec["cosine_similarities"]), mmap=True)
            if nearest.ndim != 2 or nearest.shape != cosine.shape:
                raise ValueError(f"projection role {role} has malformed neighbor arrays")
            if nearest.shape[1] != 15:
                raise ValueError(f"projection role {role} must supply exactly 15 source neighbors")
            query_role = roles.get(role)
            if query_role is None:
                raise ValueError(f"projection role {role} has no audited role identity")
            search_receipt_path = Path(spec["search_receipt_path"]).resolve()
            search_receipt = json.loads(search_receipt_path.read_text())
            if search_receipt.get("status") != "complete":
                raise ValueError(f"projection search for {role} is not complete")
            if search_receipt.get("role_manifest_id") != role_manifest_id:
                raise ValueError(f"projection search for {role} uses a different role manifest")
            grouped = search_receipt.get("query_results", {}).get(role)
            role_audit = (grouped or {}).get("exact_sample_audit")
            if role_audit is None:
                role_audit = search_receipt.get("exact_sample_audit", {})
            if not role_audit.get("gate", {}).get("passed"):
                raise ValueError(f"projection search for {role} did not pass exact recall qualification")
            if _sha_file(search_receipt_path) != spec.get("search_receipt_sha256"):
                raise ValueError(f"projection search receipt changed for {role}")
            query_ids_path = Path(query_role["ids"]).resolve()
            search_query = ((grouped or {}).get("query_identity")
                            or search_receipt.get("query_identity", {}))
            search_ref = search_receipt.get("reference_identity", {})
            if (search_query.get("ids_path") != str(query_ids_path)
                    or search_query.get("ids_sha256") != _sha_file(query_ids_path)):
                raise ValueError(f"projection search does not bind exact ordered query IDs for {role}")
            if (search_ref.get("ids_path") != train_identity["ids_path"]
                    or search_ref.get("ids_sha256") != train_identity["ids_sha256"]):
                raise ValueError(f"projection search does not bind exact frozen train IDs for {role}")
            if grouped is not None:
                search_artifacts = grouped["artifacts"]
                nearest_meta = search_artifacts["nearest_indices"]
                cosine_meta = search_artifacts["cosine_similarities"]
            else:
                search_artifacts = search_receipt["artifacts"]
                nearest_meta = search_artifacts["nearest_indices.npy"]
                cosine_meta = search_artifacts["cosine_similarities.npy"]
            for path_value, meta in ((spec["nearest_indices"], nearest_meta),
                                     (spec["cosine_similarities"], cosine_meta)):
                if str(Path(path_value).resolve()) != meta["path"]:
                    raise ValueError(f"projection artifact path differs from search receipt: {meta['path']}")
                if _sha_file(Path(path_value)) != meta["sha256"]:
                    raise ValueError("projection artifact changed after search qualification")
            epochs = int(spec.get("epochs", 100))
            negative_sample_rate = int(spec.get("negative_sample_rate", fit_negative_sample_rate))
            seed = int(spec.get("seed", default_seed))
            if qualification is None:
                witness_n = min(8, len(nearest))
                witness_ids, witness_cos = nearest[:witness_n], cosine[:witness_n]
                whole, _ = insert(np.ascontiguousarray(train_coords),
                                  np.ascontiguousarray(witness_ids),
                                  np.ascontiguousarray(witness_cos), epochs=epochs,
                                  negative_sample_rate=negative_sample_rate, seed=seed,
                                  check=lambda: None, query_parallel=True)
                chunks = []
                for lo in range(0, witness_n, max(1, witness_n // 2)):
                    hi = min(lo + max(1, witness_n // 2), witness_n)
                    chunk, _ = insert(np.ascontiguousarray(train_coords),
                                      np.ascontiguousarray(witness_ids[lo:hi]),
                                      np.ascontiguousarray(witness_cos[lo:hi]), epochs=epochs,
                                      negative_sample_rate=negative_sample_rate, seed=seed,
                                      check=lambda: None, query_parallel=True)
                    chunks.append(chunk)
                chunked = np.concatenate(chunks)
                permutation = np.arange(witness_n, dtype=np.int64)[::-1]
                permuted, _ = insert(np.ascontiguousarray(train_coords),
                                     np.ascontiguousarray(witness_ids[permutation]),
                                     np.ascontiguousarray(witness_cos[permutation]), epochs=epochs,
                                     negative_sample_rate=negative_sample_rate, seed=seed,
                                     check=lambda: None, query_parallel=True)
                permutation_invariant = np.array_equal(whole, permuted[np.argsort(permutation)])
                batch_invariant = np.array_equal(whole, chunked)
                if not (batch_invariant and permutation_invariant):
                    raise AssertionError("frozen insertion failed batch/permutation bit-exact qualification")
                qualification = {"passed": True, "witness_queries": witness_n,
                                 "whole_vs_chunked_bit_exact": batch_invariant,
                                 "whole_vs_reversed_order_bit_exact": permutation_invariant,
                                 "epochs": epochs, "negative_sample_rate": negative_sample_rate,
                                 "seed": seed}
            coords = np.empty((len(nearest), train_coords.shape[1]), dtype=np.float32)
            started = time.monotonic()
            reference_digest = _array_digest(train_coords)
            for begin in range(0, len(nearest), batch_size):
                end = min(begin + batch_size, len(nearest))
                placed, meta = insert(np.ascontiguousarray(train_coords),
                                      np.ascontiguousarray(nearest[begin:end]),
                                      np.ascontiguousarray(cosine[begin:end]),
                                      epochs=epochs,
                                      negative_sample_rate=negative_sample_rate,
                                      seed=seed, check=lambda: None,
                                      query_parallel=True)
                if not meta["fixed_reference_unchanged"]:
                    raise AssertionError("frozen insertion changed the reference coordinates")
                coords[begin:end] = placed
            if _array_digest(train_coords) != reference_digest:
                raise AssertionError("frozen insertion changed the reference coordinates")
            artifact = _save_coordinate(output, role, coords)
            index_meta = dict(spec.get("search_index", {}))
            results[role] = {**artifact, "projection_seconds": time.monotonic() - started,
                             "projection_queries_per_second": len(nearest) / max(time.monotonic() - started, 1e-12),
                             "projection": {"pipeline": "hierarchy.umap_frozen_transform.insert",
                                            "epochs": epochs,
                                            "negative_sample_rate": negative_sample_rate,
                                            "seed": seed,
                                            "query_batch_size": batch_size,
                                            "query_parallel": True,
                                            "query_threads": query_threads,
                                            "neighbor_ids_sha256": _array_digest(nearest),
                                            "cosine_similarities_sha256": _array_digest(cosine),
                                            "source_search_index": index_meta or {"status": "not_bound_by_spec"},
                                            "fixed_reference_unchanged": True,
                                            "search_receipt_path": str(search_receipt_path),
                                            "search_receipt_sha256": spec["search_receipt_sha256"],
                                            "frozen_insert_source_sha256": _sha_file(insertion_code),
                                            "parallel_query_source_sha256": _sha_file(query_code),
                                            "vendor_source_manifest_path": str(vendor_manifest),
                                            "vendor_source_manifest_sha256": _sha_file(vendor_manifest)}}
    finally:
        numba.set_num_threads(old_threads)
    return {"roles": results, "batch_permutation_qualification": qualification}


def _array_digest(array: np.ndarray) -> str:
    return hashlib.sha256(memoryview(np.ascontiguousarray(array)).cast("B")).hexdigest()


def run(spec_path: str) -> dict[str, object]:
    started_utc = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    spec_file = Path(spec_path).resolve()
    spec = json.loads(spec_file.read_text())
    output = Path(spec["output_dir"]).resolve()
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"output directory must be empty: {output}")
    output.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    status = "running"
    receipt_path = output / "receipt.json"
    try:
        identity = umap_source_identity()
        if identity["version"] != "0.6.0":
            raise RuntimeError(f"expected umap-learn 0.6.0; got {identity['version']}")
        vector_path = Path(spec["inputs"]["train_vectors"]).resolve()
        index_path = Path(spec["inputs"]["knn_indices"]).resolve()
        distance_path = spec["inputs"].get("knn_distances")
        distance_path = Path(distance_path).resolve() if distance_path else None
        vectors = _load(str(vector_path), mmap=True)
        indices = _load(str(index_path), mmap=True)
        distances = _load(str(distance_path), mmap=True) if distance_path else None
        if vectors is None or indices is None:
            raise ValueError("train_vectors and knn_indices are required")
        requested_method = str(spec["method"])
        parameters = recipe(requested_method,
                            dimension=(int(spec["dimension"]) if "dimension" in spec else None),
                            seed=int(spec.get("seed", 42)),
                            n_epochs=spec.get("n_epochs"))
        parameters["negative_selection_range"] = int(spec["negative_selection_range"])
        if parameters["negative_selection_range"] <= 0:
            raise ValueError("positive registered negative window required")
        if "distance_kind" not in spec["inputs"]:
            raise ValueError("inputs.distance_kind must declare the source graph distance")
        from native_fit import audit_spec_contract, validate_graph_role_binding
        role_contract = audit_spec_contract(spec)
        graph_receipt_path = Path(spec["graph_receipt_path"]).resolve()
        graph_receipt = json.loads(graph_receipt_path.read_text())
        if graph_receipt.get("status") != "complete" or not graph_receipt.get("exact_sample_audit", {}).get("gate", {}).get("passed"):
            raise ValueError("passing, exactly qualified source graph receipt is required")
        if graph_receipt.get("source_manifest_id") != spec["role_manifest_id"]:
            raise ValueError("source graph belongs to a different role manifest")
        validate_graph_role_binding(
            graph_receipt, role_manifest_id=spec["role_manifest_id"],
            train_ids_manifest_sha256=role_contract["role_id_manifest_sha256"]["train"],
            train_store_rows_manifest_sha256=role_contract["role_store_rows_manifest_sha256"]["train"])
        expected_graph_input = graph_receipt.get("source_vectors", {})
        if expected_graph_input.get("path") != str(vector_path) or expected_graph_input.get("sha256") != _sha_file(vector_path):
            gather_path_value = spec.get("gather_receipt_path")
            if not gather_path_value:
                raise ValueError("training vectors do not match graph source; a bound gather receipt is required")
            gather_path = Path(gather_path_value).resolve()
            gather = json.loads(gather_path.read_text())
            if (gather.get("status") != "complete"
                    or gather.get("output", {}).get("path") != str(vector_path)
                    or gather.get("output", {}).get("sha256") != expected_graph_input.get("sha256")
                    or gather.get("role_manifest_id") != spec["role_manifest_id"]
                    or gather.get("role_identity") != graph_receipt.get("role_identity")):
                raise ValueError("gather receipt does not bind graph input vectors and exact train role")
        for filename, path_value in (("knn_indices.npy", index_path),
                                     ("knn_cosine_distances.npy", distance_path)):
            if path_value is None:
                raise ValueError("qualified graph cosine distances are required")
            recorded = graph_receipt.get("artifacts", {}).get(filename, {})
            if recorded.get("path") != str(path_value) or recorded.get("sha256") != _sha_file(path_value):
                raise ValueError(f"source graph artifact changed or mismatches: {filename}")
        knn_indices, knn_distances, graph_adapter = adapt_graph(
            vectors, indices, distances,
            distance_kind=str(spec["inputs"]["distance_kind"]),
            batch_rows=int(spec.get("distance_batch_rows", 8192)),
            unit_norm_verified=bool(spec["inputs"].get("unit_norm_verified", False)))
        from umap import UMAP

        fit_started = time.monotonic()
        reducer = UMAP(
            n_components=parameters["dimension"],
            n_neighbors=parameters["n_neighbors"],
            metric=parameters["metric"],
            min_dist=parameters["min_dist"],
            spread=parameters["spread"],
            negative_sample_rate=parameters["negative_sample_rate"],
            negative_selection_range=parameters["negative_selection_range"],
            random_state=parameters["random_state"],
            transform_seed=parameters["transform_seed"],
            n_epochs=parameters["n_epochs"],
            init=parameters["init"],
            n_jobs=int(spec.get("n_jobs", 4)),
            low_memory=True,
            precomputed_knn=(knn_indices, knn_distances, None),
            verbose=bool(spec.get("verbose", False)),
        )
        # Retain the actual post-initialization optimizer input without changing
        # any numerical argument or array. This witnesses common initial states.
        import umap.umap_ as umap_module
        original_optimizer = umap_module.optimize_layout_euclidean
        initialization_witnesses = []
        def capture_initialization(*args, **kwargs):
            initial = args[0] if args else kwargs["head_embedding"]
            path = output / ("optimizer-initial-%d.npy" % len(initialization_witnesses))
            np.save(path, np.asarray(initial))
            initialization_witnesses.append(dict(path=str(path), sha256=_sha_file(path),
                                                  shape=list(initial.shape), dtype=str(initial.dtype)))
            return original_optimizer(*args, **kwargs)
        umap_module.optimize_layout_euclidean = capture_initialization
        try:
            train_coords = np.asarray(reducer.fit_transform(vectors), dtype=np.float32)
        finally:
            umap_module.optimize_layout_euclidean = original_optimizer
        if len(initialization_witnesses) != 1:
            raise RuntimeError("expected exactly one fitted-layout initialization witness")
        fit_seconds = time.monotonic() - fit_started
        if train_coords.shape != (len(vectors), parameters["dimension"]):
            raise AssertionError(f"unexpected embedding shape {train_coords.shape}")
        if not np.isfinite(train_coords).all():
            raise AssertionError("UMAP fit produced non-finite coordinates")
        coordinates = {"train": _save_coordinate(output, "train", train_coords)}
        state = _save_layout_state(output, reducer.graph_.tocsr())
        projection_results = _project_roles(
            output, train_coords, spec.get("projections", {}),
            fit_negative_sample_rate=parameters["negative_sample_rate"],
            default_seed=parameters["transform_seed"],
            batch_size=int(spec.get("projection_batch_size", 128)),
            query_threads=int(spec.get("projection_threads", 4)),
            roles=spec["roles"], role_manifest_id=spec["role_manifest_id"],
            train_identity={"ids_path": str(Path(spec["roles"]["train"]["ids"]).resolve()),
                            "ids_sha256": _sha_file(Path(spec["roles"]["train"]["ids"]))})
        projection_roles = projection_results["roles"]
        coordinates.update({name: {k: v for k, v in value.items() if k != "projection"}
                            for name, value in projection_roles.items()})
        input_artifacts = {}
        for name, path in (("train_vectors", vector_path), ("knn_indices", index_path),
                           ("knn_distances", distance_path)):
            if path is not None:
                input_artifacts[name] = {"path": str(path), "sha256": _sha_file(path),
                                         "bytes": path.stat().st_size}
        role_ids = spec.get("role_ids", {})
        receipt = {
            "status": "complete",
            "initialization_witnesses": initialization_witnesses,
            "controlled_negative_selection_range": parameters["negative_selection_range"],
            "runner_source_sha256": _sha_file(Path(__file__)),
            "started_utc": started_utc,
            "completed_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "elapsed_seconds": time.monotonic() - started,
            "dataset": spec["dataset"],
            "training_size": len(vectors),
            "method": requested_method,
            "parameters": parameters,
            "config_sha256": _sha_json(spec),
            "config_path": str(spec_file),
            "source_manifest_id": spec.get("source_manifest_id"),
            "role_manifest_id": spec.get("role_manifest_id"),
            "role_manifest_sha256": spec.get("role_manifest_sha256"),
            "role_contract": role_contract,
            "graph_receipt_path": str(graph_receipt_path),
            "graph_receipt_sha256": _sha_file(graph_receipt_path),
            "graph_identity": spec.get("graph_identity"),
            "role_identity": role_ids,
            "input_artifacts": input_artifacts,
            "graph_adapter": graph_adapter,
            "graph_adapter_code_sha256": _sha_file(HERE / "methods.py"),
            "umap_source_identity": identity,
            "fit_seconds": fit_seconds,
            "fit_state": state,
            "projection_roles": projection_roles,
            "insertion_batch_permutation_qualification": projection_results["batch_permutation_qualification"],
            "coordinates": coordinates,
            "resource": {
                "max_rss_bytes": int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024),
                "cpu_seconds_user": resource.getrusage(resource.RUSAGE_SELF).ru_utime,
                "cpu_seconds_system": resource.getrusage(resource.RUSAGE_SELF).ru_stime,
                "cpu_threads_requested": int(spec.get("n_jobs", 4)),
            },
            "notes": "UMAP reducer fit on the declared precomputed graph; saved coordinates and fitted fuzzy graph are the reusable model state.",
        }
        status = "complete"
        return receipt
    except BaseException as exc:
        status = "failed"
        return {"status": status, "started_utc": started_utc,
                "elapsed_seconds": time.monotonic() - started,
                "config_path": str(spec_file), "output_dir": str(output),
                "error": repr(exc), "traceback": traceback.format_exc()}
    finally:
        if not receipt_path.exists():
            _write_json(receipt_path, {"status": status,
                                       "started_utc": started_utc,
                                       "elapsed_seconds": time.monotonic() - started})


def main() -> int:
    if len(sys.argv) != 2:
        print(f"usage: {sys.executable} {Path(__file__).name} SPEC.json", file=sys.stderr)
        return 2
    result = run(sys.argv[1])
    out = Path(result.get("output_dir") or json.loads(Path(sys.argv[1]).read_text())["output_dir"])
    _write_json(out / "receipt.json", result)
    print(json.dumps({k: result.get(k) for k in
                      ("status", "dataset", "training_size", "method", "fit_seconds", "elapsed_seconds", "error")},
                     sort_keys=True), flush=True)
    return 0 if result.get("status") == "complete" else 1


if __name__ == "__main__":
    raise SystemExit(main())
