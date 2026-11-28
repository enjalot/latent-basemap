"""Run frozen, model-bound geometry and exact-coordinate collapse diagnostics.

The runner consumes only the registered development role and reference roles.
It verifies the role audit and saved fit receipts before reading source vectors,
and writes a write-once bundle with explicit artifact bindings.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

try:
    from .report import (bind_registered_diagnostics,
                         coordinate_collapse_diagnostics,
                         exact_geometry_diagnostics)
    from .source_store import open_verified_store
except ImportError:  # pragma: no cover
    from report import (bind_registered_diagnostics,
                        coordinate_collapse_diagnostics,
                        exact_geometry_diagnostics)
    from source_store import open_verified_store


def sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def binding(path: str | Path) -> dict:
    p = Path(path).resolve()
    return {"path": str(p), "sha256": sha256(p)}


def _path(value, manifest_path):
    p = Path(value)
    return (p if p.is_absolute() else manifest_path.parent / p).resolve()


def _load_manifest_array(manifest, section, role, manifest_path):
    path = _path(manifest[section][role], manifest_path)
    key = "role_array_sha256" if section == "role_arrays" else "role_id_sha256"
    declared = manifest.get(key, {}).get(role)
    if declared and sha256(path) != declared:
        raise ValueError(f"{section}[{role}] SHA does not match manifest")
    return path, np.load(path, mmap_mode="r", allow_pickle=False)


def run(spec_path: str | Path) -> dict:
    spec_path = Path(spec_path).resolve()
    spec = json.loads(spec_path.read_text())
    output = Path(spec["output"]).resolve()
    if output.exists():
        raise FileExistsError(output)

    required_files = {
        "role_manifest_path": "role_manifest_sha256",
        "role_audit_path": "role_audit_sha256",
        "diagnostics_registration_path": "diagnostics_registration_sha256",
        "fit_receipt_path": "fit_receipt_sha256",
        "fit_review_path": "fit_review_sha256",
    }
    inputs = {}
    for path_key, sha_key in required_files.items():
        path = Path(spec[path_key]).resolve()
        if sha256(path) != spec.get(sha_key):
            raise ValueError(f"{path_key} expected SHA mismatch")
        inputs[path_key] = binding(path)

    manifest_path = Path(spec["role_manifest_path"]).resolve()
    manifest = json.loads(manifest_path.read_text())
    if (manifest.get("manifest_id") != spec["role_manifest_id"]
            or manifest.get("dataset_id") != spec["dataset_id"]):
        raise ValueError("role manifest identity mismatch")
    role_audit = json.loads(Path(spec["role_audit_path"]).read_text())
    if (role_audit.get("status") != "passed" or role_audit.get("failures")
            or role_audit.get("manifest_id") != manifest["manifest_id"]
            or role_audit.get("manifest_sha256") != sha256(manifest_path)):
        raise ValueError("role audit is not passed for this exact manifest")
    fit = json.loads(Path(spec["fit_receipt_path"]).read_text())
    review = json.loads(Path(spec["fit_review_path"]).read_text())
    manifest_sha = sha256(manifest_path)
    reviewed_manifest = any(
        item.get("path") == str(manifest_path) and item.get("sha256") == manifest_sha
        for item in review.get("checked_files", []))
    reviewed_role_audit = review.get("role_audit", {})
    fit_review_ref = review.get("fit_receipt", {})
    if (fit.get("status") != "complete" or review.get("status") != "passed"
            or review.get("failures") or review.get("test_queries_opened") is not False
            or int(fit.get("rows", fit.get("training_size", -1))) != int(spec["training_rows"])
            or int(fit.get("dimension", -1)) != int(spec["map_dimensions"])
            or fit.get("role_manifest_id") != manifest["manifest_id"]
            or fit_review_ref.get("path") != str(Path(spec["fit_receipt_path"]).resolve())
            or fit_review_ref.get("sha256") != sha256(spec["fit_receipt_path"])
            or reviewed_role_audit.get("path") != str(Path(spec["role_audit_path"]).resolve())
            or reviewed_role_audit.get("sha256") != sha256(spec["role_audit_path"])
            or not reviewed_manifest):
        raise ValueError("fit receipt is not covered by the exact passing fit review")
    registration_path = Path(spec["diagnostics_registration_path"]).resolve()
    registration = json.loads(registration_path.read_text())
    if registration.get("schema") != "benchmark-diagnostics-registration-v1":
        raise ValueError("unexpected diagnostics registration")
    method = spec["method"]
    if (method != "N2" or int(spec["training_rows"]) != 524288
            or int(spec["map_dimensions"]) != 2):
        raise ValueError("initial diagnostics runner is admitted only for 512K N2 2D")
    if int(fit.get("rows", fit.get("training_size", fit.get("training_rows", -1)))) != 524288:
        raise ValueError("fit receipt training size mismatch")
    declared_metric = str(manifest["source"].get("metric", "")).lower()
    canonical_metric = "cosine" if declared_metric.startswith("cosine") else declared_metric
    if spec["source_metric"] != canonical_metric:
        raise ValueError("diagnostic source metric differs from the manifest declaration")

    query_selector_path, query_rows = _load_manifest_array(
        manifest, "role_arrays", "dev_queries", manifest_path)
    query_ids_path, query_ids = _load_manifest_array(
        manifest, "role_id_arrays", "dev_queries", manifest_path)
    if len(query_rows) != 4096 or len(query_ids) != 4096 or len(np.unique(query_ids)) != 4096:
        raise ValueError("dev query selector/IDs violate the registered 4096-row contract")

    dev_record = fit["inference_roles"]["dev_queries"]["coordinates"]
    reviewed_dev = review.get("coordinates", {}).get("dev_queries", {})
    dev_map_path = Path(dev_record["path"]).resolve()
    if sha256(dev_map_path) != dev_record["sha256"] or reviewed_dev.get("sha256") != dev_record["sha256"]:
        raise ValueError("fit receipt dev coordinates changed")
    dev_role_record = fit["inference_roles"]["dev_queries"]
    if (dev_role_record.get("role_manifest_id") != manifest["manifest_id"]
            or Path(dev_role_record.get("ids_path", "")).resolve() != query_ids_path
            or sha256(dev_role_record["ids_path"]) != dev_role_record.get("ids_sha256")):
        raise ValueError("fit receipt dev IDs are not bound to the audited manifest role")
    if not np.array_equal(np.load(dev_role_record["ids_path"], mmap_mode="r", allow_pickle=False), query_ids):
        raise ValueError("fit receipt dev IDs do not match the manifest's ordered IDs")
    dev_map = np.load(dev_map_path, mmap_mode="r", allow_pickle=False)
    if dev_map.shape != (4096, int(spec["map_dimensions"])) or dev_map.dtype != np.float32:
        raise ValueError("saved dev coordinates differ from registered shape/dtype")
    if not np.isfinite(dev_map).all():
        raise ValueError("non-finite dev coordinates")

    panels = {
        "ref-train-512k": ["train_512k"],
        "ref_heldout_1000000": ["ref_heldout"],
        "train_union_proj_3x": ["train_512k", "proj_1m"],
    }
    fit_role_for = {"train_512k": "train", "proj_1m": "projection",
                    "ref_heldout": "ref_heldout"}
    role_preflight = {}
    for role in sorted({r for roles in panels.values() for r in roles}):
        fit_role = fit_role_for[role]
        inference_role = fit["inference_roles"][fit_role]
        role_record = inference_role["coordinates"]
        coord_path = Path(role_record["path"]).resolve()
        reviewed_coordinate = review.get("coordinates", {}).get(fit_role, {})
        if (sha256(coord_path) != role_record["sha256"]
                or reviewed_coordinate.get("sha256") != role_record["sha256"]):
            raise ValueError(f"fit receipt coordinate SHA mismatch for {role}")
        selector_path, selectors = _load_manifest_array(
            manifest, "role_arrays", role, manifest_path)
        ids_path, ids = _load_manifest_array(manifest, "role_id_arrays", role, manifest_path)
        if (inference_role.get("role_manifest_id") != manifest["manifest_id"]
                or Path(inference_role.get("ids_path", "")).resolve() != ids_path
                or sha256(inference_role["ids_path"]) != inference_role.get("ids_sha256")):
            raise ValueError(f"fit receipt IDs are not bound to the audited manifest role: {role}")
        if not np.array_equal(np.load(inference_role["ids_path"], mmap_mode="r", allow_pickle=False), ids):
            raise ValueError(f"fit receipt IDs do not match the manifest's ordered IDs: {role}")
        coords = np.load(coord_path, mmap_mode="r", allow_pickle=False)
        expected_count = int(manifest["role_sizes"][role])
        if (coords.shape != (expected_count, 2) or coords.dtype != np.float32
                or len(selectors) != expected_count or len(ids) != expected_count
                or not np.isfinite(coords).all()):
            raise ValueError(f"coordinates, selector, and IDs do not align as finite FP32 2D rows for {role}")
        role_preflight[role] = {
            "fit_role": fit_role, "inference_role": inference_role,
            "coord_path": coord_path, "coords": coords,
            "selector_path": selector_path, "selectors": selectors,
            "ids_path": ids_path, "ids": ids,
        }

    digest_record = manifest["identity_audit"]["exact_vector_digests"]
    digest_path = Path(digest_record["path"]).resolve()
    digest_bindings = [item for item in role_audit.get("checked_sidecars", [])
                       if Path(item.get("path", "")).resolve() == digest_path]
    if (len(digest_bindings) != 1 or not digest_bindings[0].get("sha256")
            or sha256(digest_path) != digest_bindings[0]["sha256"]):
        raise ValueError("exact-vector digest artifact SHA mismatch")
    all_digests = np.load(digest_path, mmap_mode="r", allow_pickle=False)
    if all_digests.dtype.kind != "V" or all_digests.dtype.itemsize != 16:
        raise ValueError("registered exact-vector digests must be 16-byte values")
    max_selector = max(int(np.max(row["selectors"])) for row in role_preflight.values())
    if max_selector >= len(all_digests):
        raise ValueError("role source selector exceeds exact-vector digest artifact")

    source_artifact_path = Path(spec["source_artifact_path"]).resolve()
    if source_artifact_path.exists():
        raise FileExistsError(source_artifact_path)
    store = open_verified_store(manifest["source"])
    try:
        source_store_identity = store.identity
        expected_store_identity = manifest.get("source_store_identity") or manifest["source"].get("source_store_identity")
        if expected_store_identity is not None and source_store_identity != expected_store_identity:
            raise ValueError("verified source-store identity differs from the audited manifest")
        source_queries = store.read_rows(np.asarray(query_rows, dtype=np.int64), dtype=store.dtype)
        source_dtype = store.dtype
    finally:
        store.release()
    if source_queries.shape[0] != 4096 or source_queries.dtype != source_dtype:
        raise ValueError("verified source query gather changed row count or stored dtype")
    source_artifact_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(source_artifact_path, source_queries, allow_pickle=False)
    geometry = exact_geometry_diagnostics(
        source_queries, source_queries, dev_map, dev_map, query_ids, query_ids,
        spec["source_metric"],
        k_values=tuple(registration["bounded_geometry"]["k_values"]))
    geometry = bind_registered_diagnostics(
        geometry, registration_path, diagnostic="bounded_geometry",
        panel=registration["bounded_geometry"]["panel"], artifact_sha256={
            "query_source": sha256(spec["source_artifact_path"]),
            "reference_source": sha256(spec["source_artifact_path"]),
            "query_map": sha256(dev_map_path), "reference_map": sha256(dev_map_path),
            "query_ids": sha256(query_ids_path), "reference_ids": sha256(query_ids_path),
        })

    collapse_results = []
    for panel, roles in panels.items():
        coord_chunks, id_chunks, digest_chunks, role_bindings = [], [], [], []
        for role in roles:
            role_input = role_preflight[role]
            coord_path = role_input["coord_path"]
            coords = role_input["coords"]
            selector_path, selectors = role_input["selector_path"], role_input["selectors"]
            ids_path, ids = role_input["ids_path"], role_input["ids"]
            # Candidate-pool selectors are exact row positions in the registered
            # digest array; only the declared role slice is materialized.
            selected_digests = np.asarray(all_digests[np.asarray(selectors, dtype=np.int64)])
            coord_chunks.append(np.asarray(coords))
            id_chunks.append(np.asarray(ids))
            digest_chunks.append(selected_digests)
            role_bindings.append({"role": role, "coordinates": binding(coord_path),
                                  "selector": binding(selector_path), "ids": binding(ids_path)})
        coordinates = np.concatenate(coord_chunks, axis=0)
        ids = np.concatenate(id_chunks, axis=0)
        digests = np.concatenate(digest_chunks, axis=0)
        value = coordinate_collapse_diagnostics(coordinates, digests, ids)
        value = bind_registered_diagnostics(
            value, registration_path, diagnostic="collapse", panel=panel,
            artifact_sha256={
                **{f"coordinates_{i}": sha256(item["coordinates"]["path"])
                   for i, item in enumerate(role_bindings)},
                "vector_digests": sha256(digest_path),
                **{f"stable_ids_{i}": item["ids"]["sha256"]
                   for i, item in enumerate(role_bindings)},
            })
        value["registration_binding"]["role_inputs"] = role_bindings
        collapse_results.append({"panel": panel, "roles": roles, "result": value})

    result = {
        "schema": "benchmark-registered-geometry-collapse-v1", "status": "complete",
        "dataset_id": spec["dataset_id"], "method": method,
        "training_rows": int(spec["training_rows"]), "claim_scope": spec["claim_scope"],
        "query_role": "dev_queries", "query_count": 4096,
        "source_metric": spec["source_metric"],
        "geometry": geometry, "collapse": collapse_results,
        "inputs": inputs,
        "role_bindings": {"manifest_id": manifest["manifest_id"],
                           "role_audit": binding(spec["role_audit_path"]),
                           "query_selector": binding(query_selector_path),
                           "query_ids": binding(query_ids_path),
                           "dev_coordinates": binding(dev_map_path),
                           "source_vectors": binding(spec["source_artifact_path"]),
                           "vector_digests": binding(digest_path)},
        "source_dtype": str(source_dtype),
        "source_store_identity": source_store_identity,
        "source_vectors_read": True, "test_role_accessed": False,
        "spec": binding(spec_path),
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x") as stream:
        json.dump(result, stream, indent=2, sort_keys=True)
        stream.write("\n")
    result["output_sha256"] = sha256(output)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spec", required=True)
    args = parser.parse_args()
    print(json.dumps(run(args.spec), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
