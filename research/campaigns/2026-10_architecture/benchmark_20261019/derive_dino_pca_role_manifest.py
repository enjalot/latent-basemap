"""Create a metadata-only PCA role manifest from the audited paired assignment.

The role selectors remain original MONET full-position IDs.  The indexed PCA
cache is addressed by those global IDs and holds vectors only for selected
roles; this script never opens vector payloads or digest arrays.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

from .schema import validate_manifest


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(8 << 20), b""):
            h.update(block)
    return h.hexdigest()


def binding(path: str | Path) -> dict:
    path = Path(path).resolve()
    return {"path": str(path), "sha256": sha256_file(path)}


def derive(parent_manifest_path: Path, parent_audit_path: Path,
           cache_manifest_path: Path, cache_receipt_path: Path,
           output_dir: Path, request_path: Path) -> dict:
    if output_dir.exists() or request_path.exists():
        raise FileExistsError("PCA role derivative outputs must be fresh")
    parent_manifest_path = parent_manifest_path.resolve()
    parent_audit_path = parent_audit_path.resolve()
    cache_manifest_path = cache_manifest_path.resolve()
    cache_receipt_path = cache_receipt_path.resolve()
    parent = json.loads(parent_manifest_path.read_text())
    audit = json.loads(parent_audit_path.read_text())
    cache_manifest = json.loads(cache_manifest_path.read_text())
    cache_receipt = json.loads(cache_receipt_path.read_text())

    if parent["dataset_id"] != "monet-dino-full" or audit.get("status") != "passed":
        raise ValueError("requires the independently passing paired-DINO assignment audit")
    if audit.get("manifest_sha256") != sha256_file(parent_manifest_path):
        raise ValueError("paired audit does not bind the supplied parent manifest")
    if cache_receipt.get("status") != "complete":
        raise ValueError("PCA selected-source cache is not complete")
    if cache_receipt.get("source_manifest") != binding(cache_manifest_path):
        raise ValueError("cache receipt does not bind the supplied cache manifest")
    if cache_manifest.get("schema") != "monet-dino-pca768-selected-source-cache-v1":
        raise ValueError("unexpected indexed-cache schema")
    if (cache_manifest.get("assignment", {}).get("manifest_id") != parent["manifest_id"] or
            cache_manifest["assignment"].get("sha256") != sha256_file(parent_manifest_path)):
        raise ValueError("cache is not bound to this exact paired role assignment")
    if (cache_receipt.get("match_count") != 13_008_192 or
            cache_receipt.get("mismatch_count") != 0 or
            cache_receipt.get("cached_rows") != 13_008_192):
        raise ValueError("cache selected-row digest verification is incomplete")
    if cache_receipt.get("test_gate_receipt", {}).get("stage") != "blind_fixed_preprocessing":
        raise ValueError("cache lacks the registered blind fixed-preprocessing gate")
    if cache_receipt.get("checks", {}).get("inference_or_scoring_performed") is not False:
        raise ValueError("cache receipt does not assert inference/scoring were absent")

    out = output_dir.resolve()
    out.mkdir(parents=True)
    role_arrays, role_ids, components = {}, {}, {}
    role_array_hashes, role_id_hashes, component_hashes = {}, {}, {}
    checked_roles = []
    for section, file_hashes, destination, destination_hashes in (
        ("role_arrays", "role_array_sha256", role_arrays, role_array_hashes),
        ("role_id_arrays", "role_id_sha256", role_ids, role_id_hashes),
        ("role_identity_component_arrays", "role_identity_component_sha256", components, component_hashes),
    ):
        for role, filename in parent[section].items():
            source_path = (parent_manifest_path.parent / filename).resolve()
            actual = sha256_file(source_path)
            if actual != parent[file_hashes][role]:
                raise ValueError(f"parent role artifact hash mismatch: {role} {section}")
            destination[role] = str(source_path)
            destination_hashes[role] = actual
            checked_roles.append({"role": role, "section": section,
                                  "path": str(source_path), "sha256": actual,
                                  "bytes": source_path.stat().st_size})

    parent_source = parent["source"]
    source = deepcopy(parent_source)
    source.update({
        "shape": [103_816_750, 768],
        "dtype": "<f2",
        "metric": "cosine over the frozen unit-normalized FP16 PCA768 representation; indexed cache reads preserve the stored source dtype",
        "preprocessing": "Frozen DINOv2 ViT-g/14 PCA768 transform: float32 x; y=(x-mean) @ components; y/=norm(y)+1e-12; cast to little-endian FP16. Role vectors are cached only for selected original full-position IDs and verified against the complete PCA digest sidecar; no full transformed matrix is persisted.",
        "vector_manifest_path": str(cache_manifest_path),
        "vector_manifest_sha256": sha256_file(cache_manifest_path),
        "vector_receipt_path": str(cache_receipt_path),
        "vector_receipt_sha256": sha256_file(cache_receipt_path),
    })
    vector_identity = {key: source[key] for key in (
        "vector_manifest_path", "vector_manifest_sha256",
        "vector_receipt_path", "vector_receipt_sha256")}

    identity = deepcopy(parent["identity_audit"])
    identity["exact_vector_digests"] = {
        "algorithm": "BLAKE2b-128 over exact stored FP16 PCA768 row bytes",
        "path": "/data2/latent-basemap-research/benchmark-20261019/datasets/monet-dino-pca768/identity/pca-vector-digests.v16.npy",
        "sha256": "2ec5495c0b875727dd02ad214e3b1a075b7be9a674b8ef6da47f0ce954b70860",
    }
    identity["family_ids"].pop("paired_pca_exact_vector", None)
    identity["family_ids"]["paired_full_exact_vector"] = {
        "path": parent["identity_audit"]["exact_vector_digests"]["path"],
        "semantic": "exact stored FP16 full-DINO digest; paired source identity edge, not the PCA dataset's vector metric",
        "sha256": parent["identity_audit"]["exact_vector_digests"]["sha256"],
    }
    identity["sidecars"] = list(identity.get("sidecars", [])) + [
        {"name": "pca-selected-cache-manifest.json", **binding(cache_manifest_path)},
        {"name": "pca-selected-cache-receipt.json", **binding(cache_receipt_path)},
    ]
    identity["source_identity_receipts"] = list(identity.get("source_identity_receipts", [])) + [
        {"name": "pca-selected-cache-manifest.json", **binding(cache_manifest_path)},
        {"name": "pca-selected-cache-receipt.json", **binding(cache_receipt_path)},
    ]
    identity["limitations"] = list(identity.get("limitations", [])) + [
        "The indexed vector cache contains only selected role rows; all role arrays and stable IDs remain original global full-position IDs, resolved through ordered_source_rows.u64.npy. No role selectors or identities were redrawn.",
        "The frozen PCA model was fit on its registered 6M draw; all fit and prior validation/test source IDs were excluded from both paired representations. The cache includes gated test-role vectors only for fixed preprocessing/digest verification; no inference, scoring, or outcomes were performed.",
    ]

    # New derivation identity: role bytes and policy are inherited from the
    # passing parent audit, while source representation and indexed cache are
    # explicitly bound. This keeps the original assignment ID immutable.
    payload = {
        "schema": "monet-dino-pca768-paired-role-derivative-v1",
        "dataset_id": "monet-dino-pca768",
        "parent_manifest_id": parent["manifest_id"],
        "parent_manifest_sha256": sha256_file(parent_manifest_path),
        "source_vector_identity": vector_identity,
        "role_array_sha256": role_array_hashes,
        "role_id_sha256": role_id_hashes,
        "role_identity_component_sha256": component_hashes,
        "role_sizes": parent["role_sizes"],
        "role_policy": parent["role_policy"],
        "source_row_identity": {
            "path": source["row_id_path"],
            "sha256": next(x["sha256"] for x in parent["identity_audit"]["sidecars"]
                            if x["name"] == "source-row-ids.u32.npy"),
        },
    }
    manifest_id = hashlib.sha256(json.dumps(payload, sort_keys=True,
                                            separators=(",", ":")).encode()).hexdigest()
    manifest = {
        "schema": parent["schema"],
        "dataset_id": "monet-dino-pca768",
        "manifest_id": manifest_id,
        "identity_status": "verified",
        "source": source,
        "role_sizes": parent["role_sizes"],
        "role_arrays": role_arrays,
        "role_array_sha256": role_array_hashes,
        "role_id_arrays": role_ids,
        "role_id_sha256": role_id_hashes,
        "role_identity_component_arrays": components,
        "role_identity_component_sha256": component_hashes,
        "role_array_dtype": parent["role_array_dtype"],
        "role_id_array_dtype": parent["role_id_array_dtype"],
        "source_store_identity": None,
        "source_vector_identity": vector_identity,
        "role_policy": deepcopy(parent["role_policy"]),
        "identity_audit": identity,
        "selection_receipt": deepcopy(parent["selection_receipt"]),
        "derivation": {
            "schema": "monet-dino-pca768-paired-role-derivative-v1",
            "parent_manifest": binding(parent_manifest_path),
            "parent_full_source_audit": binding(parent_audit_path),
            "cache_manifest": binding(cache_manifest_path),
            "cache_receipt": binding(cache_receipt_path),
            "selectors_redrawn": False,
            "role_files_copied": False,
            "vector_payload_opened_by_deriver": False,
            "test_vectors_in_cache": True,
            "test_use": "fixed preprocessing and exact digest match only under the bound blind gate; no model inference/scoring/outcomes",
        },
    }
    validate_manifest(manifest, require_verified=True)
    manifest_path = out / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")

    request = {
        "schema": "monet-dino-pca768-role-derivative-review-request-v1",
        "status": "awaiting_independent_review",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "manifest": binding(manifest_path),
        "manifest_id": manifest_id,
        "parent_manifest": binding(parent_manifest_path),
        "parent_full_source_audit": binding(parent_audit_path),
        "cache_manifest": binding(cache_manifest_path),
        "cache_receipt": binding(cache_receipt_path),
        "pca_identity_receipt": binding(identity["paired_identity_policy"]["pca_digest_receipt_path"]),
        "pca_digest_sidecar": {
            "path": identity["exact_vector_digests"]["path"],
            "sha256": identity["exact_vector_digests"]["sha256"],
        },
        "pca_fit_identity_audit": binding(identity["paired_identity_policy"]["pca_fit_audit_path"]),
        "pca_transform": {
            "model_path": "/data2/monet/random-dino-6m/pca768-model.npz",
            "model_sha256": "35b08ea002a5937408e488237d351bad0c54d88ca65b49ae81d3205c83ef51a1",
            "manifest_path": "/data2/monet/random-dino-6m/pca768-manifest.json",
            "manifest_sha256": "bd62811caa1828caf7ff02e3e2c95c11093537fae89af33246197e823cb6dab4",
            "mean_sha256": "a376867e832582287c724c5b419f81d3b556221b9406b6f4635a88927ea3c8db",
            "components_sha256": "7028bf377d2b124a961e3547fe7a6e1da80141e1805d6d7a589e66a61b93ed57",
            "fit_identity_audit_sha256": "5596abb93eba148ad568f3bd5da662e0b4530c5b7c49918622872173695b3840",
        },
        "role_files": checked_roles,
        "role_files_unchanged_from_parent": True,
        "all_role_ids_are_original_global_full_positions": True,
        "all_role_sizes_exact": True,
        "parent_independent_replay_reused": True,
        "cache_digest_match_count": cache_receipt["match_count"],
        "cache_digest_mismatch_count": cache_receipt["mismatch_count"],
        "vector_payload_opened_by_deriver": False,
        "test_vectors_included_only_under_blind_fixed_preprocessing_grant": True,
        "inference_scoring_outcomes_read": False,
        "deriver_code": binding(__file__),
    }
    request_path = request_path.resolve()
    request_path.parent.mkdir(parents=True, exist_ok=True)
    request_path.write_text(json.dumps(request, indent=2, sort_keys=True) + "\n")
    return {"manifest": binding(manifest_path), "manifest_id": manifest_id,
            "request": binding(request_path), "role_files": len(checked_roles)}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--parent-manifest", type=Path, required=True)
    p.add_argument("--parent-audit", type=Path, required=True)
    p.add_argument("--cache-manifest", type=Path, required=True)
    p.add_argument("--cache-receipt", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--request", type=Path, required=True)
    a = p.parse_args()
    print(json.dumps(derive(a.parent_manifest, a.parent_audit, a.cache_manifest,
                            a.cache_receipt, a.output_dir, a.request), sort_keys=True))


if __name__ == "__main__":
    main()
