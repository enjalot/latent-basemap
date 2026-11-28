#!/usr/bin/env python3
"""Metadata-only audit of registered 512K pilot cell evidence.

This reads the immutable ROOT review snapshot, review JSON, and score summary
JSON identities only. It never opens score arrays, coordinates, embeddings, or
truth tensors and never mutates ROOT/reviews.json.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import shutil
from typing import Any

from experiments.benchmark_20261019.export_accepted_results_v2 import sha256_file

ROOT = Path("/data2/latent-basemap-research/benchmark-20261019")
PUBLIC_FIELDS = ("public_execution_review", "dev_execution_review", "consolidated_public_review",
                 "dev_arithmetic_review", "public_bundle_review", "public_review")
TEST_FIELDS = ("test_execution_review", "test_review")
REVIEW_FIELDS = (
    "fit_review", "native_fit_review", "diagnostics_review", "development_report_review",
    "six_budget_development_report_review", "six_budget_report_manager_acceptance",
    "development_year_bin_report_review", "test_report_review", "test_report_execution_review",
    "test_cohort_report_review",
)


def load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def clean_pass(value: dict[str, Any]) -> bool:
    return value.get("status") in ("passed", "complete") and not value.get("failures")


def ref_status(path_value: str | None) -> dict[str, Any]:
    if not path_value:
        return {"present": False, "status": "missing"}
    path = Path(path_value).resolve()
    if not path.is_file():
        return {"present": True, "path": str(path), "status": "missing_file"}
    digest = sha256_file(path)
    try:
        value = load_json(path)
    except (OSError, json.JSONDecodeError) as exc:
        return {"present": True, "path": str(path), "sha256": digest,
                "status": "invalid_json", "error": str(exc)}
    return {"present": True, "path": str(path), "sha256": digest,
            "status": value.get("status", "status_absent"),
            "passed": clean_pass(value), "failures": value.get("failures", [])}


def summary_identity(panel: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    summary_ref = panel.get("summary")
    if not isinstance(summary_ref, dict) or not summary_ref.get("path") or not summary_ref.get("sha256"):
        raise ValueError("panel summary reference is incomplete")
    path = Path(summary_ref["path"]).resolve()
    if not path.is_file() or sha256_file(path) != summary_ref["sha256"]:
        raise ValueError(f"panel summary hash mismatch: {path}")
    summary = load_json(path)
    comparison = summary.get("comparison_identity") or {}
    user = (((summary.get("identity") or {}).get("config") or {}).get("user") or {})
    source = summary.get("source_role_identity") or {}
    manifest_path, manifest_sha = source.get("manifest_path"), source.get("manifest_sha256")
    if not manifest_path or not manifest_sha:
        raise ValueError(f"summary has no source-role manifest identity: {path}")
    mp = Path(manifest_path).resolve()
    if not mp.is_file() or sha256_file(mp) != manifest_sha:
        raise ValueError(f"source-role manifest hash mismatch: {mp}")
    manifest = load_json(mp)
    dataset_values = (user.get("dataset_id"), manifest.get("dataset_id"))
    if not all(dataset_values) or len(set(dataset_values)) != 1:
        raise ValueError(f"missing/contradictory dataset identity: {path}")
    method_values = (user.get("method"), comparison.get("method"))
    training_values = (user.get("training_rows"), comparison.get("training_rows"))
    if not all(x is not None for x in method_values + training_values) or len(set(method_values)) != 1 or len({int(x) for x in training_values}) != 1:
        raise ValueError(f"missing/contradictory method or training identity: {path}")
    return ({"dataset": dataset_values[0], "method": method_values[0],
             "training_rows": int(training_values[0]),
             "dimension": comparison.get("map_dimensions"),
             "query_role": comparison.get("query_role"),
             "reference_panel": comparison.get("reference_panel"),
             "reference_count": comparison.get("reference_count"),
             "query_ids_sha256": comparison.get("query_ids_sha256"),
             "reference_ids_set_sha256": comparison.get("reference_ids_set_sha256"),
             "truth_identity_sha256": comparison.get("truth_identity_sha256")},
            {"path": str(path), "sha256": summary_ref["sha256"]})


def accepted_panels(cell: dict[str, Any], *, kind: str, key: tuple[str, int, str]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    fields = PUBLIC_FIELDS if kind == "public" else TEST_FIELDS
    selected: list[dict[str, Any]] = []
    refs: list[dict[str, Any]] = []
    seen: dict[tuple[Any, ...], tuple[Any, ...]] = {}
    for field in fields:
        raw_path = cell.get(field)
        if not raw_path:
            continue
        path = Path(raw_path).resolve()
        if not path.is_file():
            refs.append({"field": field, **ref_status(raw_path)})
            continue
        closure = load_json(path)
        refs.append({"field": field, "path": str(path), "sha256": sha256_file(path),
                     "status": closure.get("status"), "passed": clean_pass(closure)})
        if not clean_pass(closure) or not isinstance(closure.get("panels"), list):
            continue
        for panel in closure["panels"]:
            ident, summary_ref = summary_identity(panel)
            if (ident["dataset"], ident["training_rows"], ident["method"]) != key:
                continue
            expected_role = "test_queries" if kind == "test" else None
            if expected_role and ident["query_role"] != expected_role:
                continue
            if kind == "public" and ident["query_role"] == "test_queries":
                continue
            primary = (ident["query_role"], ident["reference_panel"])
            detail = (ident["query_ids_sha256"], ident["reference_ids_set_sha256"],
                      ident["truth_identity_sha256"], summary_ref["sha256"])
            if primary in seen and seen[primary] != detail:
                raise ValueError(f"conflicting accepted panel evidence for {key} {kind} {primary}")
            seen[primary] = detail
            selected.append({"identity": ident, "summary": summary_ref,
                             "source_closure": {"field": field, "path": str(path), "sha256": refs[-1]["sha256"]}})
    # Deduplicate same panel identity repeated via a bundle and an execution closure.
    unique = {}
    for panel in selected:
        ident = panel["identity"]
        unique[(ident["query_role"], ident["reference_panel"])] = panel
    return list(unique.values()), refs


def status_records(cell: dict[str, Any]) -> dict[str, Any]:
    return {name: ref_status(cell.get(name)) for name in REVIEW_FIELDS if cell.get(name)}


def _passed_any(records: dict[str, Any], names: tuple[str, ...]) -> bool:
    return any(records.get(name, {}).get("passed") for name in names)


def audit_cell(reg_cell: dict[str, Any], review_cell: dict[str, Any]) -> dict[str, Any]:
    key = (reg_cell["dataset"], int(reg_cell["training_size"]), reg_cell["method"])
    records = status_records(review_cell)
    public, public_refs = accepted_panels(review_cell, kind="public", key=key)
    sealed, sealed_refs = accepted_panels(review_cell, kind="test", key=key)
    public_ids = {(p["identity"]["query_role"], p["identity"]["reference_panel"]) for p in public}
    sealed_ids = {(p["identity"]["query_role"], p["identity"]["reference_panel"]) for p in sealed}
    report_accepted = _passed_any(records, ("development_report_review", "six_budget_development_report_review",
                                             "six_budget_report_manager_acceptance"))
    test_report_review = _passed_any(records, ("test_report_review",))
    test_report_execution = _passed_any(records, ("test_report_execution_review",))
    test_cohorts = _passed_any(records, ("test_cohort_report_review",))
    fit = _passed_any(records, ("fit_review", "native_fit_review"))
    diagnostics = _passed_any(records, ("diagnostics_review",))
    report_bindings = {k: v for k, v in records.items() if "report" in k}
    return {
        "dataset": key[0], "training_rows": key[1], "method": key[2],
        "matrix_status": review_cell.get("status", "unreviewed"),
        "fit_passed": fit,
        "public_panel_count": len(public), "public_expected_count": 6,
        "public_panel_keys": [list(x) for x in sorted(public_ids)],
        "public_panel_complete": len(public_ids) == 6,
        "sealed_panel_count": len(sealed), "sealed_expected_count": 3,
        "sealed_panel_keys": [list(x) for x in sorted(sealed_ids)],
        "sealed_panel_complete": len(sealed_ids) == 3,
        "diagnostics_passed": diagnostics,
        "development_report_passed": report_accepted,
        "test_report_review_passed": test_report_review,
        "test_report_execution_closure_passed": test_report_execution,
        "test_cohort_report_passed": test_cohorts,
        "public_execution_or_bundle_refs": public_refs,
        "test_execution_or_bundle_refs": sealed_refs,
        "report_review_refs": report_bindings,
        "review_refs": records,
        "full_registered_cell_predicate": all((fit, len(public_ids) == 6, len(sealed_ids) == 3,
                                               diagnostics, report_accepted, test_report_review,
                                               test_report_execution, test_cohorts)),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--reviews", type=Path, required=True)
    parser.add_argument("--registration", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(f"refusing to overwrite audit output: {args.output}")
    reviews_source = args.reviews.resolve()
    registration_path = args.registration.resolve()
    reviews_sha = sha256_file(reviews_source)
    registration_sha = sha256_file(registration_path)
    snapshot_path = args.output.with_name(args.output.stem + "-reviews-snapshot.json")
    if snapshot_path.exists():
        raise FileExistsError(f"refusing to overwrite review snapshot: {snapshot_path}")
    shutil.copyfile(reviews_source, snapshot_path)
    if sha256_file(snapshot_path) != reviews_sha:
        raise ValueError("captured reviews snapshot hash mismatch")
    reviews = load_json(snapshot_path)
    registration = load_json(registration_path)
    if len(registration.get("cells", [])) != 88 or len(reviews.get("cells", [])) != 88:
        raise ValueError("expected exactly 88 registered and reviewed cells")
    reg_keys = [(c["dataset"], int(c["training_size"]), c["method"]) for c in registration["cells"]]
    rev_keys = [(c["dataset"], int(c["size"]), c["method"]) for c in reviews["cells"]]
    if len(set(reg_keys)) != 88 or len(set(rev_keys)) != 88 or set(reg_keys) != set(rev_keys):
        raise ValueError("registered and reviewed cells do not join uniquely")
    review_index = {key: cell for key, cell in zip(rev_keys, reviews["cells"], strict=True)}
    pilot = [audit_cell(c, review_index[(c["dataset"], int(c["training_size"]), c["method"])])
             for c in registration["cells"] if int(c["training_size"]) == 524_288]
    if len(pilot) != 24:
        raise ValueError(f"expected 24 registered pilot cells, found {len(pilot)}")
    accepted = sum(row["full_registered_cell_predicate"] for row in pilot)
    value = {
        "schema": "latent-basemap-pilot-cell-completion-audit-v1",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "scope": "metadata-only; no score arrays, coordinates, embeddings, vectors, or truth tensors opened",
        "authority": {
            "reviews_snapshot": {"path": str(snapshot_path), "sha256": reviews_sha,
                                 "captured_from": str(reviews_source), "updated_utc": reviews.get("updated_utc")},
            "registration": {"path": str(registration_path), "sha256": registration_sha},
        },
        "predicate": ["accepted fit review", "exact six public score panels", "exact three sealed score panels",
                      "accepted diagnostics review", "accepted pooled/paired development report",
                      "accepted test report review", "accepted test report execution closure",
                      "accepted test cohort report review"],
        "registered_pilot_cells": 24,
        "full_predicate_passed_cells": accepted,
        "cells": pilot,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
