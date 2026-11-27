"""Consolidate OA512 panels using fresh v2 witnesses and bound fit receipts.

The emitted panel bundle is deliberately marked pending manager review: it
adds a current, full file-hash binding for each score array to the already
accepted individual arithmetic receipts, but does not claim an accepted
six-panel bundle review.
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
from pathlib import Path

import numpy as np

try:
    from .truth import array_sha256
except ImportError:
    from truth import array_sha256

ROOT = Path("/data2/latent-basemap-research/benchmark-20261019")
DATASET = "openalex-denseon"
TRAINING_ROWS = 524288
METHODS = ("N2", "U2-d", "U2-n60")
QUERIES = ("dev_queries", "fitted_train_prefix4096")
SOURCE_ROLES = {"dev_queries": "dev_queries", "fitted_train_prefix4096": "train_512k"}
PANELS = {
    "ref-train-512k": "ref-train-512k",
    "ref-heldout": "ref_heldout_1000000",
    "3x-train-512k": "train_union_proj_3x",
}
PATHS = {
    ("N2", "dev_queries"): ROOT / "scores-rowwise-v1/512k/N2/dev",
    ("N2", "fitted_train_prefix4096"): ROOT / "scores-rowwise-v1/512k/N2/fitted",
    ("U2-d", "dev_queries"): ROOT / "scores-rowwise-v1/512k/U2-d/dev",
    ("U2-d", "fitted_train_prefix4096"): ROOT / "scores-rowwise-v1/512k/U2-d/fitted",
    ("U2-n60", "dev_queries"): ROOT / "scores-rowwise-v1/512k/U2-n60/dev",
    ("U2-n60", "fitted_train_prefix4096"): ROOT
    / "scores-rowwise-v1/512k/U2-n60/fitted",
}
REVIEW_NAMES = {
    (
        "N2",
        "dev_queries",
        "ref-train-512k",
    ): "openalex-rowwise512k-N2-dev-reftrain-manager-arithmetic-v1.json",
    (
        "N2",
        "dev_queries",
        "ref-heldout",
    ): "openalex-rowwise512k-N2-dev-heldout-manager-arithmetic-v1.json",
    (
        "N2",
        "dev_queries",
        "3x-train-512k",
    ): "openalex-rowwise512k-N2-dev-union-manager-arithmetic-v1.json",
    (
        "N2",
        "fitted_train_prefix4096",
        "ref-train-512k",
    ): "openalex-rowwise512k-N2-fitted-train-manager-arithmetic-v1.json",
    (
        "N2",
        "fitted_train_prefix4096",
        "ref-heldout",
    ): "openalex-rowwise512k-N2-fitted-heldout-manager-arithmetic-v1.json",
    (
        "N2",
        "fitted_train_prefix4096",
        "3x-train-512k",
    ): "openalex-rowwise512k-N2-fitted-union-manager-arithmetic-v1.json",
    (
        "U2-d",
        "dev_queries",
        "ref-train-512k",
    ): "openalex-rowwise512k-U2-d-dev-train-manager-arithmetic-v1.json",
    (
        "U2-d",
        "dev_queries",
        "ref-heldout",
    ): "openalex-rowwise512k-U2-d-dev-heldout-manager-arithmetic-v1.json",
    (
        "U2-d",
        "dev_queries",
        "3x-train-512k",
    ): "openalex-rowwise512k-U2-d-dev-union-manager-arithmetic-v1.json",
    (
        "U2-d",
        "fitted_train_prefix4096",
        "ref-train-512k",
    ): "openalex-rowwise512k-U2-d-fitted-train-manager-arithmetic-v1.json",
    (
        "U2-d",
        "fitted_train_prefix4096",
        "ref-heldout",
    ): "openalex-rowwise512k-U2-d-fitted-heldout-manager-arithmetic-v1.json",
    (
        "U2-d",
        "fitted_train_prefix4096",
        "3x-train-512k",
    ): "openalex-rowwise512k-U2-d-fitted-union-manager-arithmetic-v1.json",
    (
        "U2-n60",
        "dev_queries",
        "ref-train-512k",
    ): "openalex-rowwise512k-U2-n60-dev-ref-train-512k-manager-arithmetic-v2.json",
    (
        "U2-n60",
        "dev_queries",
        "ref-heldout",
    ): "openalex-rowwise512k-U2-n60-dev-ref-heldout-manager-arithmetic-v2.json",
    (
        "U2-n60",
        "dev_queries",
        "3x-train-512k",
    ): "openalex-rowwise512k-U2-n60-dev-3x-train-512k-manager-arithmetic-v2.json",
    (
        "U2-n60",
        "fitted_train_prefix4096",
        "ref-train-512k",
    ): "openalex-rowwise512k-U2-n60-fitted-ref-train-512k-manager-arithmetic-v2.json",
    (
        "U2-n60",
        "fitted_train_prefix4096",
        "ref-heldout",
    ): "openalex-rowwise512k-U2-n60-fitted-ref-heldout-manager-arithmetic-v2.json",
    (
        "U2-n60",
        "fitted_train_prefix4096",
        "3x-train-512k",
    ): "openalex-rowwise512k-U2-n60-fitted-3x-train-512k-manager-arithmetic-v2.json",
}
LEGACY_PANEL_INVENTORY = (
    ROOT / "reports/method-comparison/openalex512k-legacy-panel-consolidation-v1.json"
)
FRESH_WITNESS_DIR = ROOT / "reports/score-reviews/openalex512k-fresh-witness-v3"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def record(path: Path) -> dict:
    path = Path(path).resolve()
    if not path.is_file():
        raise FileNotFoundError(path)
    return {"path": str(path), "sha256": sha256(path)}


def manifest_role_path(
    manifest: dict, manifest_path: Path, section: str, role: str
) -> Path:
    raw = Path(manifest[section][role])
    return (raw if raw.is_absolute() else manifest_path.parent / raw).resolve()


def build(output_dir: Path) -> dict:
    output_dir = Path(output_dir)
    if output_dir.exists():
        raise FileExistsError(f"refusing to overwrite {output_dir}")
    manifest_path = ROOT / "datasets/openalex-denseon/roles-rowwise-v1/manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest_record = record(manifest_path)
    audit_path = ROOT / "reports/openalex-rowwise-role-independent-audit-v1.json"
    audit = json.loads(audit_path.read_text())
    if (
        manifest.get("identity_status") != "verified"
        or audit.get("status") != "passed"
        or audit.get("manifest_id") != manifest["manifest_id"]
        or audit.get("manifest_sha256") != manifest_record["sha256"]
    ):
        raise ValueError(
            "OpenAlex source role manifest and independent audit do not bind"
        )

    cohort_path = (
        ROOT / "datasets/openalex-denseon/cohorts-rowwise-v1/cohort-receipt.json"
    )
    cohort = json.loads(cohort_path.read_text())
    legacy_inventory = json.loads(LEGACY_PANEL_INVENTORY.read_text())
    legacy_panels = {
        (x["method"], x["query_role"], x["legacy_reference_panel"]): x
        for x in legacy_inventory["panels"]
    }
    cells, consolidated_panels = [], []
    bundle_review_panels, witness_implementations = [], set()
    reference_labels = set(PANELS.values())

    for method in METHODS:
        panel_records = []
        for query_role in QUERIES:
            manifest_role = SOURCE_ROLES[query_role]
            ids_path = manifest_role_path(
                manifest, manifest_path, "role_id_arrays", manifest_role
            )
            rows_path = manifest_role_path(
                manifest, manifest_path, "role_arrays", manifest_role
            )
            ids = np.load(ids_path, mmap_mode="r", allow_pickle=False)
            rows = np.load(rows_path, mmap_mode="r", allow_pickle=False)
            if ids.ndim != 1 or ids.shape != rows.shape:
                raise ValueError(f"malformed {manifest_role} IDs/selectors")
            prefix = 4096 if query_role == "fitted_train_prefix4096" else None
            selected_ids = ids[:prefix] if prefix else ids
            if len(selected_ids) != (4096 if prefix else 4096):
                raise ValueError(
                    "registered public query population must contain 4096 IDs"
                )

            if query_role == "dev_queries":
                group_path_raw = Path(
                    manifest["role_identity_component_arrays"]["dev_queries"]
                )
                group_path = (
                    group_path_raw
                    if group_path_raw.is_absolute()
                    else manifest_path.parent / group_path_raw
                ).resolve()
                audit_group_role = "dev_queries"
            else:
                group_path = (
                    ROOT
                    / "reports/openalex-rowwise-role-independent-audit-v1.fitted-query-components.u64.npy"
                )
                audit_group_role = "fitted_queries"
            audit_group = audit.get("query_identity_groups", {}).get(
                audit_group_role, {}
            )
            if Path(
                audit_group.get("path", "")
            ).resolve() != group_path.resolve() or audit_group.get("sha256") != sha256(
                group_path
            ):
                raise ValueError(
                    f"{query_role} family group sidecar is not bound by accepted audit"
                )
            group_values = np.load(group_path, mmap_mode="r", allow_pickle=False)
            expected_groups = ids if query_role == "dev_queries" else ids[:4096]
            if group_values.shape != expected_groups.shape:
                raise ValueError(f"{query_role} family group sidecar has wrong length")

            for source_panel, canonical_panel in PANELS.items():
                summary_path = (
                    PATHS[(method, query_role)] / source_panel / "summary.json"
                )
                summary = json.loads(summary_path.read_text())
                identity = summary.get("comparison_identity", {})
                user = summary.get("identity", {}).get("config", {}).get("user", {})
                if (
                    user.get("dataset_id") != DATASET
                    or identity.get("training_rows") != TRAINING_ROWS
                    or identity.get("map_dimensions") != 2
                    or identity.get("query_role") != query_role
                    or identity.get("reference_panel") != source_panel
                    or identity.get("method") != method
                    or user.get("role_manifest_id") != manifest["manifest_id"]
                ):
                    raise ValueError(
                        f"score identity is not the audited OA 512K role: {summary_path}"
                    )
                if identity.get("query_ids_sha256") != array_sha256(
                    np.asarray(selected_ids, dtype=np.int64)
                ):
                    raise ValueError(
                        f"query ID identity differs from the current role: {summary_path}"
                    )

                review_path = (
                    ROOT
                    / "reports/score-reviews"
                    / REVIEW_NAMES[(method, query_role, source_panel)]
                )
                review = json.loads(review_path.read_text())
                if (
                    review.get("status") != "passed"
                    or review.get("failures")
                    or Path(review.get("summary_path", "")).resolve()
                    != summary_path.resolve()
                    or review.get("summary_sha256") != sha256(summary_path)
                ):
                    raise ValueError(
                        f"individual arithmetic review does not bind summary: {review_path}"
                    )
                if method in {"N2", "U2-d"}:
                    witness_path = (
                        FRESH_WITNESS_DIR
                        / f"{method}-{query_role}-{source_panel}.json"
                    ).resolve()
                    witness_record = record(witness_path)
                else:
                    legacy = legacy_panels[(method, query_role, source_panel)]
                    witness_records = [
                        x
                        for x in legacy["passed_public_panel_reviews"]
                        if x["schema"]
                        == "benchmark-independent-map-rank-scalar-witness-v2"
                    ]
                    if len(witness_records) != 1:
                        raise ValueError(
                            f"expected one accepted v2 scalar witness: {summary_path}"
                        )
                    witness_record = witness_records[0]
                    witness_path = Path(witness_record["path"]).resolve()
                if (
                    not witness_path.is_file()
                    or sha256(witness_path) != witness_record["sha256"]
                ):
                    raise ValueError(f"scalar witness changed: {witness_path}")
                witness = json.loads(witness_path.read_text())
                if witness.get("status") != "passed":
                    raise ValueError(
                        f"scalar witness is not a clean pass: {witness_path}"
                    )
                witness_schema = witness.get("schema")
                if witness_schema == "benchmark-independent-map-rank-scalar-witness-v2":
                    if (
                        witness.get("comparison_identity") != identity
                        or Path(
                            witness.get("inputs", {})
                            .get("score_summary", {})
                            .get("path", "")
                        ).resolve()
                        != summary_path.resolve()
                        or witness.get("inputs", {})
                        .get("score_summary", {})
                        .get("sha256")
                        != sha256(summary_path)
                    ):
                        raise ValueError(
                            f"scalar witness does not bind this summary: {witness_path}"
                        )
                    implementation = witness["implementation"]
                    implementation_path = Path(implementation["path"])
                    if (
                        not implementation_path.is_file()
                        or sha256(implementation_path) != implementation["sha256"]
                    ):
                        implementation_path = (
                            ROOT / "code/objects" / implementation["sha256"]
                        )
                    if (
                        not implementation_path.is_file()
                        or sha256(implementation_path) != implementation["sha256"]
                    ):
                        raise ValueError(
                            f"witness implementation is unavailable: {implementation_path}"
                        )
                    witness_implementations.add(implementation["sha256"])
                else:
                    raise ValueError(
                        f"only fresh schema-v2 scalar witnesses qualify: {witness_path}"
                    )

                if user.get("fit_receipt") is not None:
                    fit_field, fit_sha_field = "fit_receipt", "fit_receipt_sha256"
                elif user.get("fit_complete_receipt") is not None:
                    fit_field, fit_sha_field = "fit_complete_receipt", "fit_complete_receipt_sha256"
                else:
                    raise ValueError("score summary lacks a fit receipt path")
                fit_path = Path(user[fit_field])
                if not fit_path.is_absolute():
                    fit_path = ROOT / fit_path
                fit_path = fit_path.resolve()
                fit_sha = user.get(fit_sha_field)
                if not fit_sha or not fit_path.is_file() or sha256(fit_path) != fit_sha:
                    raise ValueError(f"selected fit receipt is missing or changed: {summary_path}")

                fit_review_path = Path(user.get("fit_review_receipt", ""))
                if not fit_review_path.is_absolute():
                    fit_review_path = ROOT / fit_review_path
                fit_review_path = fit_review_path.resolve()
                fit_review_sha = user.get("fit_review_sha256")
                if (
                    not fit_review_path.is_file()
                    or not fit_review_sha
                    or sha256(fit_review_path) != fit_review_sha
                ):
                    raise ValueError(
                        f"fit review is missing or changed: {summary_path}"
                    )
                fit_review = json.loads(fit_review_path.read_text())
                accepted_fit = fit_review.get("fit_receipt", {})
                accepted_fit_path = Path(accepted_fit.get("path", ""))
                if not accepted_fit_path.is_absolute():
                    accepted_fit_path = ROOT / accepted_fit_path
                accepted_fit_path = accepted_fit_path.resolve()
                accepted_fit_sha = accepted_fit.get("sha256")
                if (
                    fit_review.get("status") != "passed"
                    or fit_review.get("failures")
                    or accepted_fit_sha != fit_sha
                    or not accepted_fit_path.is_file()
                    or sha256(accepted_fit_path) != accepted_fit_sha
                ):
                    raise ValueError(
                        f"legacy fit artifact does not match accepted fit review: {summary_path}"
                    )

                arrays = {}
                for name, relpath in summary.get("arrays", {}).items():
                    arr_path = (summary_path.parent / relpath).resolve()
                    arrays[name] = record(arr_path)
                required = {
                    "budget_labels",
                    "recall",
                    "coverage",
                    "truth_offsets",
                    "truth_ids",
                    "truth_weights",
                    "rank_min_one_based",
                    "rank_max_one_based",
                }
                if not required.issubset(arrays):
                    raise ValueError(
                        f"score summary lacks registered arrays: {summary_path}"
                    )
                labels = np.load(
                    arrays["budget_labels"]["path"], mmap_mode="r", allow_pickle=False
                )
                expected_labels = [
                    "B15",
                    "B250",
                    "B2000",
                    "fraction_0.01pct",
                    "fraction_0.1pct",
                    "fraction_1pct",
                ]
                if labels.tolist() != expected_labels:
                    raise ValueError(
                        f"score budget labels differ from reporting-v1: {summary_path}"
                    )

                panel = {
                    "query_role": query_role,
                    "reference_panel": canonical_panel,
                    "source_reference_panel": source_panel,
                    "summary": record(summary_path),
                    "fit_receipt": {"path": str(fit_path), "sha256": fit_sha},
                    "fit_review": {
                        "path": str(fit_review_path),
                        "sha256": fit_review_sha,
                    },
                    "manager_reviewed_fit_receipt": accepted_fit,
                    "fit_alias_sha256_equivalent": accepted_fit.get("sha256")
                    == fit_sha,
                    "legacy_fit_metadata_fields": {
                        "path_field": fit_field,
                        "sha_field": fit_sha_field,
                        "selected_path": str(fit_path),
                        "accepted_reviewed_path": str(accepted_fit_path),
                        "same_bytes_as_accepted_review": True,
                    },
                    "summary_role_manifest_sha256_present": bool(
                        user.get("role_manifest_sha256")
                    ),
                    "fit_receipt_sha256": fit_sha,
                    "score_array_files": arrays,
                    "individual_arithmetic_review": record(review_path),
                    "scalar_witness": record(witness_path),
                    "scalar_witness_schema": witness_schema,
                    "v2_witness_identity": {
                        "query_ids_sha256": witness.get("query_ids_sha256"),
                        "reference_ids_set_sha256": witness.get("reference_identity"),
                        "score_summary_input": witness.get("inputs", {}).get("score_summary"),
                    },
                }
                panel_records.append(panel)
                consolidated_panels.append({**panel, "method": method})
                bundle_review_panels.append(
                    {
                        "summary": record(summary_path),
                        "witness": record(witness_path),
                        "witness_schema": witness_schema,
                        "arithmetic_output": str(
                            output_dir
                            / "fresh-arithmetic"
                            / f"{method}-{query_role}-{canonical_panel}-arithmetic.json"
                        ),
                    }
                )

        if len(panel_records) != 6:
            raise ValueError(f"expected 6 accepted individual panels for {method}")
        if {
            p["reference_panel"]
            for p in panel_records
            if p["query_role"] == "dev_queries"
        } != reference_labels:
            raise ValueError(f"reference panel set differs for {method}")

        query_roles = {}
        for query_role in QUERIES:
            manifest_role = SOURCE_ROLES[query_role]
            ids_path = manifest_role_path(
                manifest, manifest_path, "role_id_arrays", manifest_role
            )
            rows_path = manifest_role_path(
                manifest, manifest_path, "role_arrays", manifest_role
            )
            if query_role == "dev_queries":
                group_raw = Path(
                    manifest["role_identity_component_arrays"]["dev_queries"]
                )
                group_path = (
                    group_raw
                    if group_raw.is_absolute()
                    else manifest_path.parent / group_raw
                ).resolve()
            else:
                group_path = (
                    ROOT
                    / "reports/openalex-rowwise-role-independent-audit-v1.fitted-query-components.u64.npy"
                )
            query_roles[query_role] = {
                "manifest_role": manifest_role,
                "prefix_rows": 4096
                if query_role == "fitted_train_prefix4096"
                else None,
                "ids": record(ids_path),
                "rows": record(rows_path),
                "groups": record(group_path),
            }

        cohort_dims = {}
        for dimension, item in cohort["roles"]["dev_queries"]["dimensions"].items():
            label_path = Path(item["labels"]["path"]).resolve()
            cohort_dims[dimension] = {
                "receipt": record(cohort_path),
                "labels": record(label_path),
            }
        cells.append(
            {
                "dataset_id": DATASET,
                "method": method,
                "training_rows": TRAINING_ROWS,
                "manifest_id": manifest["manifest_id"],
                "role_manifest": record(manifest_path),
                "role_audit": record(audit_path),
                "bundle_review": None,
                "query_roles": query_roles,
                "cohorts": cohort_dims,
                "panels": panel_records,
            }
        )

    output_dir.mkdir(parents=True, exist_ok=False)
    derived_review = {
        "schema": "benchmark-openalex-512k-individual-panel-bundle-consolidation-v3",
        "status": "pending_manager_bundle_review",
        "scope": "metadata-only consolidation of 18 previously accepted arithmetic panels using schema-v2 scalar witnesses only; N2 and U2-d received fresh witnesses, U2-n60 reuses accepted schema-v2 witnesses; score arrays were file-hashed and budget-label headers checked; no scoring or report calculation was run",
        "dataset_id": DATASET,
        "training_rows": TRAINING_ROWS,
        "manifest": record(manifest_path),
        "role_audit": record(audit_path),
        "panel_count": len(consolidated_panels),
        "panels": consolidated_panels,
        "review_requirement": "manager must independently validate each source arithmetic receipt, current score-array SHA set, and role/group identity before a passed bundle review may be issued",
        "created_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
    }
    review_path = output_dir / "individual-panel-consolidation-draft.json"
    review_path.write_text(json.dumps(derived_review, indent=2, sort_keys=True) + "\n")
    for cell in cells:
        cell["bundle_review"] = record(review_path)
    bundle = {
        "schema": "benchmark-method-comparison-input-bundle-v1",
        "campaign_root": str(ROOT),
        "dataset_id": DATASET,
        "training_rows": TRAINING_ROWS,
        "methods": list(METHODS),
        "reference_panels": sorted(reference_labels),
        "reporting_registration": record(ROOT / "registrations/reporting-v1.json"),
        "cells": cells,
        "status": "draft_pending_independent_bundle_review",
        "numerical_report_execution": "not authorized by this staging artifact",
    }
    bundle_path = output_dir / "openalex-denseon-512k-input-bundle-v3.json"
    bundle_path.write_text(json.dumps(bundle, indent=2, sort_keys=True) + "\n")
    receipt = {
        "schema": "benchmark-openalex-512k-panel-consolidation-output-v3",
        "status": "draft_pending_independent_bundle_review",
        "created_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "runner": record(Path(__file__)),
        "derived_review": record(review_path),
        "bundle": record(bundle_path),
        "previously_accepted_individual_panels": len(consolidated_panels),
        "rank_recomputation": False,
        "numeric_report_calculation": False,
    }
    receipt_path = output_dir / "consolidation-receipt.json"
    receipt_path.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n")
    score_bundle_spec = {
        "schema": "benchmark-openalex-512k-bundle-review-request-v3",
        "campaign_root": str(ROOT),
        "output": str(output_dir / "openalex512k-score-bundle-manager-review.json"),
        "panels": bundle_review_panels,
        "reviewed_witness_implementation_sha256": sorted(witness_implementations),
        "legacy_witness_compatibility": {
            "schema_v2_panels": sum(
                p["witness_schema"]
                == "benchmark-independent-map-rank-scalar-witness-v2"
                for p in bundle_review_panels
            ),
            "requires_manager_review": True,
            "note": "All 18 panels use schema-v2 full input bindings; no v1 compatibility path is used.",
        },
    }
    score_bundle_spec_path = output_dir / "score-bundle-review-spec.json"
    score_bundle_spec_path.write_text(
        json.dumps(score_bundle_spec, indent=2, sort_keys=True) + "\n"
    )
    receipt["score_bundle_review_spec"] = record(score_bundle_spec_path)
    receipt["score_bundle_review_spec"]["output"] = score_bundle_spec["output"]
    receipt_path.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n")
    return receipt


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()
    print(json.dumps(build(Path(args.output_dir)), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
