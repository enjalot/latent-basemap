"""Bind frozen source-metadata cohort labels to a specific audited role.

The extractor receipts are dataset-oriented and can contain both dev/test
roles.  This small adapter emits a role- and-axis-specific receipt in the
shape consumed by ``batch_report`` while retaining the complete upstream
receipt, role IDs/selectors, labels, audit, and source-verification bindings.
It never reads embeddings, model coordinates, or scores.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np


def sha(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _role_path(value: str, manifest_path: Path) -> Path:
    path = Path(value)
    return (path if path.is_absolute() else manifest_path.parent / path).resolve()


def bind_labels(*, cohort_receipt_path: str | Path,
                role_manifest_path: str | Path,
                role_audit_path: str | Path,
                role: str, dimension: str,
                output_path: str | Path) -> dict:
    receipt_path = Path(cohort_receipt_path).resolve()
    manifest_path = Path(role_manifest_path).resolve()
    audit_path = Path(role_audit_path).resolve()
    output_path = Path(output_path).resolve()
    if output_path.exists():
        raise FileExistsError(output_path)
    cohort = json.loads(receipt_path.read_text())
    manifest = json.loads(manifest_path.read_text())
    audit = json.loads(audit_path.read_text())
    manifest_sha = sha(manifest_path)
    if cohort.get("status") != "complete" or cohort.get("schema") != "benchmark-source-reporting-cohorts-v1":
        raise ValueError("source cohort extraction receipt is incomplete or unsupported")
    checks = cohort.get("checks", {})
    if (checks.get("embedding_values_opened") is not False
            or checks.get("model_outputs_opened") is not False
            or checks.get("scores_or_outcomes_opened") is not False):
        raise ValueError("cohort receipt must prove metadata-only extraction")
    source_manifest = cohort.get("role_manifest", {})
    if (Path(source_manifest.get("path", "")).resolve() != manifest_path
            or source_manifest.get("sha256") != manifest_sha
            or source_manifest.get("manifest_id") != manifest.get("manifest_id")):
        raise ValueError("cohort receipt is not bound to the supplied role manifest")
    if (audit.get("status") != "passed" or audit.get("failures")
            or audit.get("manifest_id") != manifest.get("manifest_id")
            or audit.get("manifest_sha256") != manifest_sha
            or Path(audit.get("manifest_path", "")).resolve() != manifest_path):
        raise ValueError("role audit does not pass for this exact manifest")
    role_record = cohort.get("roles", {}).get(role)
    if not isinstance(role_record, dict):
        raise ValueError(f"cohort receipt has no role {role!r}")
    dimension_record = role_record.get("dimensions", {}).get(dimension)
    if not isinstance(dimension_record, dict):
        raise ValueError(f"cohort receipt has no dimension {dimension!r} for {role!r}")
    labels_binding = dimension_record.get("labels", {})
    labels_path = Path(labels_binding.get("path", "")).resolve()
    labels_sha = sha(labels_path)
    if labels_sha != labels_binding.get("sha256"):
        raise ValueError("cohort label bytes differ from the extraction receipt")

    row_path = _role_path(manifest["role_arrays"][role], manifest_path)
    id_path = _role_path(manifest["role_id_arrays"][role], manifest_path)
    row_sha = sha(row_path)
    id_sha = sha(id_path)
    if (row_sha != manifest.get("role_array_sha256", {}).get(role)
            or id_sha != manifest.get("role_id_sha256", {}).get(role)):
        raise ValueError("role selector or stable IDs differ from the audited manifest")
    if (Path(role_record["ordered_source_rows"]["path"]).resolve() != row_path
            or role_record["ordered_source_rows"]["sha256"] != row_sha
            or Path(role_record["ordered_stable_ids"]["path"]).resolve() != id_path
            or role_record["ordered_stable_ids"]["sha256"] != id_sha):
        raise ValueError("cohort labels were extracted for a different ordered role")
    labels = np.load(labels_path, mmap_mode="r", allow_pickle=False)
    rows = np.load(row_path, mmap_mode="r", allow_pickle=False)
    ids = np.load(id_path, mmap_mode="r", allow_pickle=False)
    if (labels.ndim != 1 or len(labels) != len(rows) or len(ids) != len(rows)
            or labels.dtype.kind not in "US"):
        raise ValueError("cohort labels must be one raw string per registered role row")
    source_identity = manifest.get("source_store_identity")
    if source_identity is None:
        source_identity = manifest.get("source", {}).get("source_store_identity", {})
    # The legacy batch reporter validates the verification receipt for a
    # single-store source when one exists.  Sharded vector stores instead bind
    # their source verification through the manifest's vector receipt fields.
    verification_sha = (source_identity.get("verification_receipt_sha256")
                        if isinstance(source_identity, dict) else None)
    source = manifest.get("source", {})
    vector_receipt_sha = source.get("vector_receipt_sha256")

    # These compatibility fields let the established development reporter
    # validate the exact same bindings without changing its score arithmetic.
    result = {
        "schema": "benchmark-report-cohort-label-binding-v1",
        "status": "complete",
        "dataset_id": manifest["dataset_id"],
        "role_manifest_id": manifest["manifest_id"],
        "role_manifest_sha256": manifest_sha,
        "role": role,
        "dimension": dimension,
        "source_cohort_receipt": {"path": str(receipt_path), "sha256": sha(receipt_path)},
        "role_audit": {"path": str(audit_path), "sha256": sha(audit_path)},
        "dev_role_path": str(row_path),
        "dev_role_sha256": row_sha,
        "ordered_ids_path": str(id_path),
        "ordered_ids_sha256": id_sha,
        "source_candidate_pool_complete_sha256": verification_sha,
        "source_vector_receipt_sha256": vector_receipt_sha,
        "outputs": {labels_path.name: {"sha256": labels_sha}},
        "labels": {"path": str(labels_path), "sha256": labels_sha,
                   "dtype": str(labels.dtype), "shape": list(labels.shape)},
        "raw_counts": dimension_record.get("raw_counts"),
        "minimum_queries": dimension_record.get("minimum_queries"),
        "missing_label": dimension_record.get("missing_label"),
        "unsupported_cohorts_are_missing": dimension_record.get("unsupported_cohorts_are_missing"),
        "checks": dict(checks),
        "test_metadata_labels_accessed": "test_queries" in cohort.get("roles", {}),
        "policy": {
            "field": cohort.get("field_policy"),
            "year": cohort.get("year_policy"),
            "work_type": cohort.get("work_type_policy"),
            "source_register": cohort.get("source_register_policy"),
            "membership": cohort.get("membership_policy"),
        },
        "outcomes_opened": False,
        "extractor_code_sha256": cohort.get("extractor_code_sha256"),
        "adapter_code_sha256": sha(__file__),
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = output_path.with_suffix(output_path.suffix + ".tmp")
    tmp.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    os.replace(tmp, output_path)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cohort-receipt", required=True)
    parser.add_argument("--role-manifest", required=True)
    parser.add_argument("--role-audit", required=True)
    parser.add_argument("--role", required=True)
    parser.add_argument("--dimension", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    result = bind_labels(cohort_receipt_path=args.cohort_receipt,
                         role_manifest_path=args.role_manifest,
                         role_audit_path=args.role_audit,
                         role=args.role, dimension=args.dimension,
                         output_path=args.output)
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
