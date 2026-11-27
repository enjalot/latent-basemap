"""Verify byte-preserving public source-role caches against any role manifest.

The verifier is dataset-neutral: role names, row counts, dimensions, and source
dtype come from the audited manifest. Cached selectors remain original global
source-row IDs, so one nested projection cache may serve a smaller registered
prefix without relabeling its rows.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np


def _sha(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _bound_json(path: Path, expected_sha: str) -> dict:
    if not path.is_file() or _sha(path) != expected_sha:
        raise ValueError(f"bound JSON SHA mismatch: {path}")
    return json.loads(path.read_text())


def verify_public_role_cache(*, stage_receipt_path: str | Path,
                             stage_receipt_sha256: str,
                             manifest_path: str | Path,
                             manifest_sha256: str,
                             role_audit_path: str | Path,
                             role_audit_sha256: str,
                             cache_review_path: str | Path,
                             cache_review_sha256: str,
                             stage_implementation_path: str | Path,
                             stage_implementation_sha256: str,
                             projection_search_path: str | Path,
                             projection_search_sha256: str,
                             source_store_path: str | Path,
                             source_store_sha256: str,
                             required_roles: tuple[str, ...],
                             role_aliases: dict[str, str] | None = None) -> dict:
    """Verify staged raw payloads and return source-row-indexed role bindings.

    ``role_aliases`` maps an expected manifest role to a staged role. The only
    supported alias is an exact prefix relationship, proven here from both
    selectors and stable IDs. It is useful when a 2M cache stores proj_4m and
    the same cache serves a 512K search requesting proj_1m.
    """
    stage_path = Path(stage_receipt_path).resolve()
    manifest_path = Path(manifest_path).resolve()
    audit_path = Path(role_audit_path).resolve()
    review_path = Path(cache_review_path).resolve()
    stage = _bound_json(stage_path, stage_receipt_sha256)
    manifest = _bound_json(manifest_path, manifest_sha256)
    audit = _bound_json(audit_path, role_audit_sha256)
    review = _bound_json(review_path, cache_review_sha256)
    implementation_path = Path(stage_implementation_path).resolve()
    if (_sha(implementation_path) != stage_implementation_sha256
            or Path(stage.get("implementation", {}).get("path", "")).resolve() != implementation_path
            or stage.get("implementation", {}).get("sha256") != stage_implementation_sha256):
        raise ValueError("stage receipt does not bind the current staging implementation")
    if (stage.get("schema") not in {"benchmark-public-source-role-stage-v1",
                                     "benchmark-minilm-public-source-role-stage-v1"}
            or stage.get("status") != "complete"
            or stage.get("test_role_values_read") is not False):
        raise ValueError("stage is incomplete or does not explicitly exclude test values")
    stage_roles = stage.get("roles", {})
    if (not stage_roles or "test_queries" in stage_roles
            or "test_queries" in stage.get("selection", {}).get("role_order", [])):
        raise ValueError("test_queries must not be present in a public cache")
    normalization = stage.get("normalization_qualification") or stage.get("normalization", {})
    all_norm = normalization.get("all_gathered_rows")
    dev_norm = normalization.get("public_dev_queries")
    if not all_norm:
        all_norm = {"passed": normalization.get("status") == "passed",
                    "rows": stage.get("selection", {}).get("selected_rows"),
                    "source_normalized_sha256": normalization.get("all_staged_source_sha256"),
                    "staged_normalized_sha256": normalization.get("all_staged_cache_sha256")}
    if not dev_norm:
        dev_norm = {"passed": normalization.get("status") == "passed",
                    "rows": stage_roles.get("dev_queries", {}).get("rows"),
                    "source_normalized_sha256": normalization.get("independent_dev_source_sha256"),
                    "staged_normalized_sha256": normalization.get("independent_dev_cache_sha256")}
    expected_stage_rows = sum(int(record["rows"]) for record in stage_roles.values())
    expected_dev_rows = int(stage_roles.get("dev_queries", {}).get("rows", -1))
    if (normalization.get("status") != "passed"
            or all_norm.get("passed") is not True or int(all_norm.get("rows", -1)) != expected_stage_rows
            or not all_norm.get("source_normalized_sha256")
            or all_norm.get("source_normalized_sha256") != all_norm.get("staged_normalized_sha256")
            or dev_norm.get("passed") is not True or int(dev_norm.get("rows", -1)) != expected_dev_rows
            or not dev_norm.get("source_normalized_sha256")
            or dev_norm.get("source_normalized_sha256") != dev_norm.get("staged_normalized_sha256")
            or int(normalization.get("batch_rows", -1)) != 128):
        raise ValueError("stage normalization witness has missing rows or unequal source/cache hashes")
    if (review.get("schema") != "benchmark-manager-public-source-cache-review-v1"
            or review.get("status") != "passed" or review.get("failures")
            or review.get("test_role_values_read") is not False
            or Path(review.get("stage_receipt", {}).get("path", "")).resolve() != stage_path
            or review.get("stage_receipt", {}).get("sha256") != stage_receipt_sha256):
        raise ValueError("manager cache review does not pass for this exact stage receipt")
    review_roles = {item.get("role"): item for item in review.get("roles", [])}
    if set(review_roles) != set(stage_roles):
        raise ValueError("manager cache review role coverage differs from staged roles")
    if (manifest.get("schema") not in {"latent-basemap-benchmark-roles-v1",
                                       "latent-basemap-benchmark-partial-roles-v1"}
            or stage.get("role_manifest", {}).get("path") != str(manifest_path)
            or stage.get("role_manifest", {}).get("sha256") != manifest_sha256
            or stage.get("role_manifest", {}).get("manifest_id") != manifest.get("manifest_id")):
        raise ValueError("cache stage does not bind this exact role manifest")
    if (audit.get("schema") != "benchmark-manager-independent-role-audit-v1"
            or audit.get("status") != "passed" or audit.get("failures")
            or audit.get("manifest_id") != manifest.get("manifest_id")
            or Path(audit.get("manifest_path", "")).resolve() != manifest_path
            or audit.get("manifest_sha256") != manifest_sha256
            or stage.get("role_audit", {}).get("path") != str(audit_path)
            or stage.get("role_audit", {}).get("sha256") != role_audit_sha256):
        raise ValueError("cache stage lacks the passing audit for this exact manifest")
    source = manifest["source"]
    staged_source = stage.get("source", {})
    for key in ("shape", "dtype", "vector_manifest_path", "vector_manifest_sha256",
                "vector_receipt_path", "vector_receipt_sha256"):
        left, right = source.get(key), staged_source.get(key)
        if key.endswith("_path"):
            if Path(str(left)).resolve() != Path(str(right)).resolve():
                raise ValueError(f"cache source differs from manifest for {key}")
        elif left != right:
            raise ValueError(f"cache source differs from manifest for {key}")
    dimension, dtype = int(source["shape"][1]), np.dtype(source["dtype"])
    source_manifest_path = Path(source["vector_manifest_path"]).resolve()
    source_receipt_path = Path(source["vector_receipt_path"]).resolve()
    if (_sha(source_manifest_path) != source["vector_manifest_sha256"]
            or _sha(source_receipt_path) != source["vector_receipt_sha256"]):
        raise ValueError("original source manifest or verification receipt changed")
    source_identity = stage.get("source_row_digest_identity", {})
    digest_path = Path(source_identity.get("path", "")).resolve()
    digest_receipt_path = Path(source_identity.get("receipt_path", "")).resolve()
    if (not digest_path.is_file() or not digest_receipt_path.is_file()
            or _sha(digest_receipt_path) != source_identity.get("receipt_sha256")
            or digest_receipt_path != source_receipt_path
            or Path(source_identity.get("identity_audit_receipt_path", "")).is_file() is False
            or _sha(Path(source_identity["identity_audit_receipt_path"]))
                != source_identity.get("identity_audit_receipt_sha256")):
        raise ValueError("original digest sidecar/source receipt identity is not bound")
    digest_receipt = _bound_json(digest_receipt_path, source_identity["receipt_sha256"])
    full_digests = np.load(digest_path, mmap_mode="r", allow_pickle=False)
    if (full_digests.dtype != np.dtype("V16") or full_digests.shape != (int(source["shape"][0]),)
            or digest_receipt.get("status") != "complete"
            or Path(digest_receipt.get("digests", {}).get("path", "")).resolve() != digest_path
            or digest_receipt.get("digests", {}).get("path") != str(digest_path)
            or digest_receipt.get("digests", {}).get("sha256") != source_identity.get("sha256")
            or digest_receipt.get("rows") != int(source["shape"][0])
            or digest_receipt.get("dimension") != dimension
            or np.dtype(digest_receipt.get("source_dtype")) != dtype
            or digest_receipt.get("source_manifest", {}).get("path") != str(source_manifest_path)
            or digest_receipt.get("source_manifest", {}).get("sha256") != source["vector_manifest_sha256"]):
        raise ValueError("full-source digest receipt does not bind the original role source")
    projection_path = Path(projection_search_path).resolve()
    store_path = Path(source_store_path).resolve()
    numerical_deps = stage.get("numerical_dependencies", {})
    if (not projection_path.is_file() or _sha(projection_path) != projection_search_sha256
            or not store_path.is_file() or _sha(store_path) != source_store_sha256
            or numerical_deps.get("projection_search", {}).get("path") not in (None, str(projection_path))
            or numerical_deps.get("projection_search", {}).get("sha256") not in (None, projection_search_sha256)
            or numerical_deps.get("source_store", {}).get("path") not in (None, str(store_path))
            or numerical_deps.get("source_store", {}).get("sha256") not in (None, source_store_sha256)
            or normalization.get("source_code_path") != str(projection_path)
            or normalization.get("source_code_sha256") != projection_search_sha256):
        raise ValueError("stage numerical dependency bindings differ from reviewed implementations")
    if not numerical_deps and review.get("unchanged_execution_code", {}).get(str(store_path)) != source_store_sha256:
        raise ValueError("manager review does not bind the original source-store implementation")
    aliases = role_aliases or {}
    if len(set(required_roles)) != len(required_roles):
        raise ValueError("required role list contains duplicates")
    bindings = {}
    role_rows_rehashed = 0
    review_rows = 0
    for staged_role, record in stage_roles.items():
        reviewer_record = review_roles[staged_role]
        vectors_path = Path(record["vectors_path"]).resolve()
        if (reviewer_record.get("role") != staged_role
                or reviewer_record.get("all_raw_row_blake2b_digests_equal_original_source") is not True
                or reviewer_record.get("stored_role_digests_equal_original_selected_rows") is not True
                or int(reviewer_record.get("rows", -1)) != int(record["rows"])
                or Path(reviewer_record.get("cached_vectors", {}).get("path", "")).resolve() != vectors_path
                or reviewer_record.get("cached_vectors", {}).get("sha256") != record.get("vectors_sha256")):
            raise ValueError(f"manager review lacks original-source digest proof for {staged_role}")
        role_rows_rehashed += int(reviewer_record["rows"])
        review_rows += int(reviewer_record["rows"])
    if (review.get("rows_independently_rehashed") != role_rows_rehashed
            or review_rows != expected_stage_rows):
        raise ValueError("manager review did not independently rehash every staged row")
    for requested_role in required_roles:
        staged_role = aliases.get(requested_role, requested_role)
        if requested_role == "test_queries" or staged_role == "test_queries":
            raise ValueError("test_queries is forbidden in public cache consumers")
        if requested_role not in manifest["role_sizes"] or staged_role not in stage_roles:
            raise ValueError(f"missing manifest or cache role: {requested_role} -> {staged_role}")
        expected_rows = int(manifest["role_sizes"][requested_role])
        record = stage_roles[staged_role]
        selector_path = (manifest_path.parent / manifest["role_arrays"][requested_role]).resolve()
        ids_path = (manifest_path.parent / manifest["role_id_arrays"][requested_role]).resolve()
        if (_sha(selector_path) != manifest["role_array_sha256"][requested_role]
                or _sha(ids_path) != manifest["role_id_sha256"][requested_role]):
            raise ValueError(f"manifest selector/ID bytes changed: {requested_role}")
        cached_selector_path = Path(record["role_selector_path"]).resolve()
        cached_ids_path = Path(record["stable_ids_path"]).resolve()
        expected_cached_selector_path = (manifest_path.parent / manifest["role_arrays"][staged_role]).resolve()
        expected_cached_ids_path = (manifest_path.parent / manifest["role_id_arrays"][staged_role]).resolve()
        if (cached_selector_path != expected_cached_selector_path
                or cached_ids_path != expected_cached_ids_path
                or _sha(cached_selector_path) != manifest["role_array_sha256"][staged_role]
                or _sha(cached_ids_path) != manifest["role_id_sha256"][staged_role]
                or record.get("role_selector_sha256") != manifest["role_array_sha256"][staged_role]
                or record.get("stable_ids_sha256") != manifest["role_id_sha256"][staged_role]):
            raise ValueError(f"cache selector/ID identity is not the audited role: {staged_role}")
        requested_rows = np.load(selector_path, mmap_mode="r", allow_pickle=False)
        requested_ids = np.load(ids_path, mmap_mode="r", allow_pickle=False)
        cached_rows = np.load(cached_selector_path, mmap_mode="r", allow_pickle=False)
        cached_ids = np.load(cached_ids_path, mmap_mode="r", allow_pickle=False)
        if aliases.get(requested_role):
            if (expected_rows > len(cached_rows)
                    or not np.array_equal(requested_rows, cached_rows[:expected_rows])
                    or not np.array_equal(requested_ids, cached_ids[:expected_rows])):
                raise ValueError(f"role alias is not an exact selector/ID prefix: {requested_role}")
        elif (not np.array_equal(requested_rows, cached_rows)
              or not np.array_equal(requested_ids, cached_ids)):
            raise ValueError(f"cached role selector/IDs differ from manifest: {requested_role}")
        vectors_path = Path(record["vectors_path"]).resolve()
        row_digest_path = Path(record["row_digests_path"]).resolve()
        if (_sha(vectors_path) != record.get("vectors_sha256")
                or _sha(row_digest_path) != record.get("row_digests_sha256")):
            raise ValueError(f"cached role payload SHA changed: {staged_role}")
        vectors = np.load(vectors_path, mmap_mode="r", allow_pickle=False)
        digests = np.load(row_digest_path, mmap_mode="r", allow_pickle=False)
        if (vectors.shape != (len(cached_rows), dimension) or vectors.dtype != dtype
                or digests.shape != (len(cached_rows),) or digests.dtype != np.dtype("V16")
                or record.get("source_row_digest_content_sha256") != hashlib.sha256(
                    np.ascontiguousarray(digests).view(np.uint8)).hexdigest()):
            raise ValueError(f"cached role shape, dtype, or digest content differs: {staged_role}")
        if (int(record.get("rows", -1)) != len(cached_rows)
                or not np.array_equal(digests, full_digests[cached_rows])):
            raise ValueError(f"cached row digests differ from original full-source identity: {staged_role}")
        if expected_rows != len(requested_rows) or len(requested_ids) != expected_rows:
            raise ValueError(f"requested role count differs from the manifest: {requested_role}")
        bindings[requested_role] = {
            "vectors_path": str(vectors_path), "selector_path": str(cached_selector_path),
            "row_digests_path": str(row_digest_path), "rows": len(cached_rows),
            "shape": list(vectors.shape), "dtype": vectors.dtype.str,
            "requested_rows": expected_rows, "cache_role": staged_role,
        }
        for array in (requested_rows, requested_ids, cached_rows, cached_ids, vectors, digests):
            mapped = getattr(array, "_mmap", None)
            if mapped is not None:
                mapped.close()
    full_digests._mmap.close()
    return {"stage": stage, "manifest": manifest, "role_bindings": bindings,
            "cache_review": review, "cache_review_path": str(review_path),
            "cache_review_sha256": cache_review_sha256}
