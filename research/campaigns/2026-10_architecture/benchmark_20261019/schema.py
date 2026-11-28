"""Role manifest contract for the 2026-10-19 basemap benchmark.

This module deliberately contains no dataset reads.  In particular, validating a
manifest never opens test embeddings or scorer output.
"""
from __future__ import annotations

from typing import Any

SCHEMA = "latent-basemap-benchmark-roles-v1"
PARTIAL_SCHEMA = "latent-basemap-benchmark-partial-roles-v1"
ROLE_COUNTS = {
    "train_512k": 524_288,
    "train_2m": 2_000_000,
    "train_4m": 4_000_000,
    "dev_queries": 4_096,
    "test_queries": 4_096,
    "ref_heldout": 1_000_000,
    "proj_1m": 1_048_576,
    "proj_4m": 4_000_000,
    "proj_8m": 8_000_000,
}
DISJOINT_ROLE_NAMES = (
    "train_4m", "dev_queries", "test_queries", "ref_heldout",
    "proj_8m",
)


def validate_manifest(manifest: dict[str, Any], *, require_verified: bool = False) -> None:
    """Validate structure and exact counts, without opening role arrays.

    ``require_verified`` is for production consumers.  It cannot turn an
    unverified manifest into a verified one; the status and receipts must have
    been supplied by the identity audit that produced the arrays.
    """
    schema = manifest.get("schema")
    partial = schema == PARTIAL_SCHEMA
    if schema not in (SCHEMA, PARTIAL_SCHEMA):
        raise ValueError(f"unsupported role manifest schema: {manifest.get('schema')!r}")
    if not manifest.get("dataset_id"):
        raise ValueError("dataset_id is required")
    if not isinstance(manifest.get("manifest_id"), str) or len(manifest["manifest_id"]) != 64:
        raise ValueError("manifest_id must be a SHA256 identifier")
    source = manifest.get("source")
    if not isinstance(source, dict):
        raise ValueError("source metadata is required")
    for key in ("shape", "dtype", "metric", "preprocessing",
                "row_id_path", "row_id_dtype"):
        if source.get(key) in (None, ""):
            raise ValueError(f"source.{key} is required")
    sharded = all(source.get(k) not in (None, "") for k in (
        "vector_manifest_path", "vector_manifest_sha256",
        "vector_receipt_path", "vector_receipt_sha256"))
    if not sharded and source.get("embedding_path") in (None, ""):
        raise ValueError("source.embedding_path is required for a single-NPY store")
    status = manifest.get("identity_status")
    if partial:
        # The only registered partial role set is the audited Wiki allocation:
        # all exact role populations except proj_8m, which makes the 4M fit
        # cell unavailable. No role may be shortened or substituted.
        missing = manifest.get("missing_roles")
        expected_roles = set(ROLE_COUNTS) - {"proj_8m"}
        if (manifest.get("dataset_id") != "minilm-wikipedia-en"
                or manifest.get("partial_status") != "verified_partial_exact_roles"
                or missing != ["proj_8m"]
                or manifest.get("available_benchmark_training_sizes") != [524_288, 2_000_000]
                or manifest.get("unavailable_training_sizes") != [4_000_000]
                or manifest.get("available_training_role_sizes") != [524_288, 2_000_000, 4_000_000]):
            raise ValueError("partial role manifest does not match the registered exact Wiki partial contract")
        if set(manifest.get("role_sizes", {})) != expected_roles:
            raise ValueError("partial role_sizes must contain every present registered role exactly once")
        if any(manifest["role_sizes"][role] != ROLE_COUNTS[role] for role in expected_roles):
            raise ValueError("partial role sizes must retain exact registered counts")
    elif status == "verified_smoke":
        sizes = manifest.get("role_sizes", {})
        if set(sizes) != set(ROLE_COUNTS) or any(not isinstance(v, int) or v < 1 for v in sizes.values()):
            raise ValueError("smoke role_sizes must contain positive integer counts for every role")
    elif manifest.get("role_sizes") != ROLE_COUNTS:
        raise ValueError("production role_sizes must match the registered integer counts")
    roles = manifest.get("role_arrays")
    expected_roles = set(ROLE_COUNTS) - ({"proj_8m"} if partial else set())
    if not isinstance(roles, dict) or set(roles) != expected_roles:
        raise ValueError("role_arrays must name every present registered role exactly once")
    if any(not isinstance(path, str) or not path for path in roles.values()):
        raise ValueError("every role array needs a nonempty path")
    role_ids = manifest.get("role_id_arrays")
    if not isinstance(role_ids, dict) or set(role_ids) != expected_roles:
        raise ValueError("role_id_arrays must bind stable identities for every present role")
    if any(not isinstance(path, str) or not path for path in role_ids.values()):
        raise ValueError("every role needs a stable-ID array path")
    identity = manifest.get("identity_audit", {})
    if require_verified and identity.get("status") != "verified" and identity.get("status") != "verified_smoke":
        raise ValueError("production use requires a verified identity/exclusion audit")
    if require_verified:
        for key in ("family_ids", "exact_vector_digests", "protected_exclusions", "receipt_sha256"):
            if not identity.get(key):
                raise ValueError(f"verified identity audit requires {key}")
        if identity.get("status") == "verified":
            if sharded:
                store = manifest.get("source_vector_identity")
                for key in ("vector_manifest_path", "vector_manifest_sha256",
                            "vector_receipt_path", "vector_receipt_sha256"):
                    if not isinstance(store, dict) or store.get(key) in (None, ""):
                        raise ValueError(f"verified sharded source identity requires {key}")
                for key in ("vector_manifest_path", "vector_manifest_sha256",
                            "vector_receipt_path", "vector_receipt_sha256"):
                    if store[key] != source[key]:
                        raise ValueError(f"source/source_vector_identity mismatch: {key}")
            else:
                store = manifest.get("source_store_identity")
                for key in ("path", "bytes", "mtime_ns", "sha256",
                            "verification_receipt_path", "verification_receipt_sha256"):
                    if not isinstance(store, dict) or store.get(key) in (None, ""):
                        raise ValueError(f"verified source store identity requires {key}")

