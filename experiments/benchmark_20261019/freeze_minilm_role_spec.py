"""Freeze MiniLM identity evidence and the role-builder spec from receipts."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path


ROOT = Path("/data2/latent-basemap-research/benchmark-20261019/datasets/minilm-mix/identity")
JOBS = Path("/data2/latent-basemap-research/benchmark-20261019/jobs/specs")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            h.update(block)
    return h.hexdigest()


def load(name: str) -> dict:
    return json.loads((ROOT / name).read_text())


def entry(name: str, path: Path, digest: str | None = None) -> dict[str, str]:
    return {"name": name, "path": str(path), "sha256": digest or sha256(path)}


def main() -> None:
    family = load("family-identity-receipt.json")
    vectors = load("vector-digest-receipt.json")
    validity = load("value-validity-receipt.json")
    labels = load("source-labels-receipt.json")
    prior = load("prior-protected-rows-receipt.json")
    quarantine = load("shard37-quarantine-identity-receipt.json")
    shared_families = json.loads((ROOT / "shared-text-protection-union-v2-receipt.json").read_text())
    shared_correction_path = ROOT / "shared-text-protection-union-v2-correction-v2.json"
    protected = load("protected-source-rows-receipt.json")
    row_ids = load("source-row-ids-receipt.json")
    source_manifest = Path(vectors["source_manifest"]["path"])
    vector_receipt = ROOT / "vector-digest-receipt.json"
    source_receipt_sha = sha256(vector_receipt)
    family_path = Path(family["family_sidecar"]["path"])
    vector_path = Path(vectors["digests"]["path"])
    label_path = Path(labels["labels"]["path"])
    row_id_path = Path(row_ids["path"])
    protected_path = Path(protected["protected_rows"]["path"])
    external_family = Path(shared_families["output"]["path"])
    external_vectors = Path(quarantine["protected_external_vector_digests"]["path"])
    invalid_path = Path(validity["invalid_global_source_row_ids"]["path"])
    prior_path = ROOT / "prior-protected-rows.i64.npy"

    sidecars = [
        entry("ordered stable source row IDs", row_id_path, row_ids["sha256"]),
        entry("FineWeb/RPJ/Pile family keys", family_path, family["family_sidecar"]["sha256"]),
        entry("exact stored-vector digests", vector_path, vectors["digests"]["sha256"]),
        entry("frozen source strata labels", label_path, labels["labels"]["sha256"]),
        entry("registered protected union", protected_path, protected["protected_rows"]["sha256"]),
        entry("prior heldout source rows", prior_path, prior["unique_current_source_rows"] and sha256(prior_path)),
        entry("invalid source row IDs", invalid_path, validity["invalid_global_source_row_ids"]["sha256"]),
        entry("shared text protected family union", external_family,
              shared_families["output"]["sha256"]),
        entry("shared text-corpus protected family union receipt", ROOT / "shared-text-protection-union-v2-receipt.json"),
        entry("shared text-corpus coverage correction", shared_correction_path),
        entry("shard-37 external vector digests", external_vectors,
              quarantine["protected_external_vector_digests"]["sha256"]),
        entry("ordered source vector manifest", source_manifest, vectors["source_manifest"]["sha256"]),
        entry("source vector digest receipt", vector_receipt, source_receipt_sha),
        entry("family extraction receipt", ROOT / "family-identity-receipt.json"),
        entry("source value validity receipt", ROOT / "value-validity-receipt.json"),
        entry("source label receipt", ROOT / "source-labels-receipt.json"),
        entry("prior protection mapping receipt", ROOT / "prior-protected-rows-receipt.json"),
        entry("shard 37 quarantine receipt", ROOT / "shard37-quarantine-identity-receipt.json"),
        entry("protected row registration receipt", ROOT / "protected-source-rows-receipt.json"),
        entry("source row ID receipt", ROOT / "source-row-ids-receipt.json"),
    ]
    evidence = {
        "schema": "benchmark-minilm-mix-identity-evidence-v1",
        "dataset_id": "minilm-mix",
        "source_order": "FineWeb then RedPajama then Pile, exact ordered vector-sources manifest",
        "family_identity": family["family_key_encoding"],
        "prior_heldout_protection": prior["prior_heldout_registries"],
        "invalid_value_exclusion": {
            "invalid_rows": validity["invalid_rows"],
            "invalid_row_ids_path": str(invalid_path),
            "invalid_row_ids_sha256": validity["invalid_global_source_row_ids"]["sha256"],
            "exclusion_kind": "separate data-integrity quarantine, then family/vector closure",
        },
        "fineweb_shard37_quarantine": {
            "vector_rows": quarantine["source_vector_digest_sidecar"],
            "metadata_family_keys": quarantine["protected_external_family_keys"],
            "row_alignment_asserted": False,
            "external_keys_closed_across_full_current_source": True,
        },
        "shared_text_family_union": {
            "receipt_path": str(ROOT / "shared-text-protection-union-v2-receipt.json"),
            "receipt_sha256": sha256(ROOT / "shared-text-protection-union-v2-receipt.json"),
            "coverage_correction_path": str(shared_correction_path),
            "coverage_correction_sha256": sha256(shared_correction_path),
            "family_keys_path": str(external_family),
            "family_keys_sha256": shared_families["output"]["sha256"],
            "coverage": "Jina-FineWeb registered selectors; Jina multilingual registered English/RPJ/Pile selectors re-encoded from source metadata; MiniLM heldout selectors; shard37 quarantine; R0037 same-source families.",
            "limitations": shared_families["limitations"],
        },
        "stratified_selection": {
            "labels": labels["label_values"],
            "sidecar_path": str(label_path),
            "sidecar_sha256": labels["labels"]["sha256"],
            "quota_policy": "equal thirds per role boundary conditional on protected/cross-role component ownership",
        },
        "checks": {
            "social_registers_included": False,
            "source_vector_values_read_for_identity": True,
            "inference_or_scoring_performed": False,
            "sealed_role_vectors_extracted_for_evaluation": False,
            "test_outcomes_read": False,
        },
        "sidecars": [{"path": x["path"], "sha256": x["sha256"]} for x in sidecars],
    }
    evidence_path = ROOT / "identity-evidence.json"
    evidence_path.write_text(json.dumps(evidence, indent=2, sort_keys=True) + "\n")
    evidence_sha = sha256(evidence_path)
    identity_audit = {
        "status": "verified",
        "family_ids": {"family": str(family_path)},
        "exact_vector_digests": str(vector_path),
        "protected_exclusions": str(protected_path),
        "receipt_sha256": evidence_sha,
        "evidence_path": str(evidence_path),
        "evidence_sha256": evidence_sha,
        "sidecars": sidecars,
        "external_protected_keys": {
            "families": {"family": {"path": str(external_family),
                                      "sha256": quarantine["protected_external_family_keys"]["sha256"]}},
            "vectors": [{"path": str(external_vectors),
                         "sha256": quarantine["protected_external_vector_digests"]["sha256"]}],
        },
        "prior_protected_rows": {"path": str(prior_path), "sha256": sha256(prior_path)},
        "invalid_row_quarantine": {"path": str(invalid_path),
                                   "sha256": validity["invalid_global_source_row_ids"]["sha256"],
                                   "rows": validity["invalid_rows"]},
        "quarantine_registration": {"path": str(protected_path),
                                    "sha256": protected["protected_rows"]["sha256"]},
    }
    source_identity = {
        "vector_manifest_path": str(source_manifest),
        "vector_manifest_sha256": vectors["source_manifest"]["sha256"],
        "vector_receipt_path": str(vector_receipt),
        "vector_receipt_sha256": source_receipt_sha,
    }
    spec = {
        "dataset_id": "minilm-mix",
        "global_source_rows": True,
        "identity_array_paths": {"family": str(family_path), "vector_digests": str(vector_path)},
        "family_key_arrays": {"family": "family"},
        "candidate_rows_path": None,
        "protected_rows_path": str(protected_path),
        "source_labels_path": str(label_path),
        "source_label_identity": {"path": str(label_path), "sha256": labels["labels"]["sha256"]},
        "source_label_names": labels["label_values"],
        "protected_family_key_arrays": {"family": str(external_family)},
        "protected_vector_digests_path": str(external_vectors),
        "identity_audit": identity_audit,
        "seed": 20261019,
        "source": {
            "shape": [family["family_rows"], vectors["dimension"]],
            "dtype": vectors["source_dtype"],
            "metric": "cosine; normalize source vectors to fp32 for metric computation",
            "preprocessing": "all-MiniLM-L6-v2 pooled embeddings from FineWeb, RedPajama, and Pile 120-token chunks; raw fp32 vectors; no social registers; original ordered source manifest preserved",
            "row_id_path": str(row_id_path),
            "row_id_dtype": "uint64 global source row index in ordered vector manifest",
            **source_identity,
        },
    }
    spec_path = JOBS / "minilm-mix-roles-v3.json"
    spec_path.write_text(json.dumps(spec, indent=2, sort_keys=True) + "\n")
    job = {
        "id": "minilm-mix-roles-v3",
        "argv": ["/home/enjalot/code/latent-basemap/.venv/bin/python", "-m",
                 "experiments.benchmark_20261019.data", "--spec", str(spec_path),
                 "--output", "/data2/latent-basemap-research/benchmark-20261019/datasets/minilm-mix/roles-v3"],
        "threads": 4, "memory_gib": 64, "disk_gib": 12, "seconds": 5400,
        "gpu": False, "is_fit": False,
        "expected_outputs": ["/data2/latent-basemap-research/benchmark-20261019/datasets/minilm-mix/roles-v3/manifest.json"],
    }
    job_path = JOBS / "minilm-mix-roles-v3.job.json"
    job_path.write_text(json.dumps(job, indent=2) + "\n")
    print(json.dumps({"role_spec": str(spec_path), "job_spec": str(job_path),
                      "identity_evidence": str(evidence_path), "identity_evidence_sha256": evidence_sha}, indent=2))


if __name__ == "__main__":
    main()
