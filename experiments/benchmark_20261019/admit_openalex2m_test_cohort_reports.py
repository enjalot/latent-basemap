#!/usr/bin/env python3
"""Metadata-only preflight for the registered OA 2M sealed cohort reports.

This checker is deliberately dataset-specific. It verifies the staged cohort
specs against the completed nine-panel OA report, its passed numerical review,
the accepted report producer execution, the frozen evaluation recipe and the
independently audited test identity groups. It calls the real cohort consumer's
metadata validator, but never creates a report directory or opens score arrays,
test coordinates, or source vectors. Its output grants no execution authority.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from .test_cohort_report_v2 import validate_metadata_binding


DATASET = "openalex-denseon"
TRAINING_ROWS = 2_000_000
EXPECTED_AXES = {
    "raw field": ("field", "raw_field"),
    "work type": ("work_type", "work_type"),
    "year bin": ("year_bin5", "year_bin"),
}
EXPECTED_METHODS = {"N2", "U2-d", "U2-n60"}
EXPECTED_PANELS = {"ref_train_2m", "ref_heldout_1000000", "train_union_proj_3x_2m"}


def sha_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(8 << 20), b""):
            h.update(block)
    return h.hexdigest()


def read_bound(path_value: str | Path, expected_sha: str, label: str) -> tuple[Path, dict[str, Any]]:
    path = Path(path_value).resolve()
    if not path.is_file():
        raise ValueError(f"{label} is missing: {path}")
    actual = sha_file(path)
    if actual != expected_sha:
        raise ValueError(f"{label} SHA mismatch: {path}")
    return path, json.loads(path.read_text())


def _load_npy_header(path: Path, expected_sha: str, role: str) -> dict[str, Any]:
    if sha_file(path) != expected_sha:
        raise ValueError(f"{role} NPY payload SHA mismatch")
    array = np.load(path, mmap_mode="r", allow_pickle=False)
    shape, dtype = list(array.shape), array.dtype.str
    del array
    if shape != [4096]:
        raise ValueError(f"{role} must have exactly 4096 rows; got {shape}")
    return {"path": str(path), "sha256": expected_sha, "shape": shape, "dtype": dtype}


def _snapshot_files(snapshot_path: Path, expected_identity: str) -> dict[str, str]:
    snapshot = json.loads(snapshot_path.read_text())
    files = snapshot.get("files")
    if not isinstance(files, dict) or not files:
        raise ValueError("scheduler source snapshot has no file table")
    actual_identity = sha_bytes(json.dumps(files, sort_keys=True).encode())
    if actual_identity != expected_identity or snapshot.get("identity_sha256") != expected_identity:
        raise ValueError("scheduler source snapshot identity mismatch")
    return files


def check(contract_path: Path, output_path: Path) -> dict[str, Any]:
    if output_path.exists():
        raise FileExistsError(output_path)
    contract_path = contract_path.resolve()
    contract = json.loads(contract_path.read_text())
    if contract.get("schema") != "openalex-2m-test-cohort-report-admission-contract-v1":
        raise ValueError("unsupported narrow admission contract")

    index_path, index = read_bound(contract["staging_index_path"], contract["staging_index_sha256"], "staging index")
    review_path, review = read_bound(contract["numerical_review_path"], contract["numerical_review_sha256"], "pooled numerical review")
    if (index.get("schema") != "openalex-2m-test-cohort-report-staging-v1"
            or index.get("status") != "staged_pending_manager_admission"
            or index.get("dataset_id") != DATASET
            or int(index.get("training_rows", -1)) != TRAINING_ROWS
            or index.get("test_report_arithmetic_run") is not False):
        raise ValueError("staging index is not the expected unopened OA 2M cohort packet")
    if (review.get("schema") != "manager-test-report-review-v2"
            or review.get("status") != "passed"
            or review.get("saved_test_scores_read") is not True
            or review.get("source_vectors_or_test_coordinates_opened") is not False
            or len(review.get("reports", [])) != 1):
        raise ValueError("pooled test numerical review is not the passed OA 2M review")
    reviewed = review["reports"][0]
    if (reviewed.get("status") != "passed"
            or reviewed.get("dataset") != DATASET
            or reviewed.get("method_panels") != 9
            or reviewed.get("queries") != 4096
            or reviewed.get("families") != 4096
            or reviewed.get("absolute_family_intervals") != 54
            or reviewed.get("paired_family_intervals") != 18):
        raise ValueError("passed numerical review does not cover the exact nine-panel report")

    completion_path, completion = read_bound(
        index["base_test_report_completion"]["path"],
        index["base_test_report_completion"]["sha256"], "base report completion")
    review_completion = reviewed.get("completion", {})
    if (Path(review_completion.get("path", "")).resolve() != completion_path
            or review_completion.get("sha256") != sha_file(completion_path)
            or completion.get("schema") != "benchmark-test-report-completion-v1"
            or completion.get("status") != "complete"
            or completion.get("dataset_id") != DATASET
            or int(completion.get("training_rows", -1)) != TRAINING_ROWS
            or completion.get("query_count") != 4096
            or completion.get("family_count") != 4096
            or len(completion.get("scores", {})) != 9):
        raise ValueError("completion manifest is not the exact accepted nine-panel OA report")

    base_spec_path, base_spec = read_bound(
        completion["spec_path"], completion["spec_sha256"], "base producer spec")
    if (base_spec.get("schema") != "benchmark-test-report-spec-v2"
            or base_spec.get("dataset_id") != DATASET
            or int(base_spec.get("training_rows", -1)) != TRAINING_ROWS
            or Path(completion.get("role_manifest_path", "")).resolve()
               != Path(base_spec.get("role_manifest_path", "")).resolve()
            or completion.get("role_manifest_sha256") != base_spec.get("role_manifest_sha256")):
        raise ValueError("base report spec does not bind the completed role manifest")

    admission_path = Path(contract["base_report_admission_path"]).resolve()
    if sha_file(admission_path) != contract["base_report_admission_sha256"]:
        raise ValueError("base producer admission SHA mismatch")
    producer_admission = json.loads(admission_path.read_text())
    admission_spec = producer_admission.get("scheduler_spec", {})
    if (producer_admission.get("status") != "admitted"
            or producer_admission.get("failures")
            or Path(producer_admission.get("report_spec", {}).get("path", "")).resolve() != base_spec_path
            or producer_admission.get("report_spec", {}).get("sha256") != sha_file(base_spec_path)
            or Path(admission_spec.get("path", "")).resolve() != Path(contract["base_scheduler_spec_path"]).resolve()
            or admission_spec.get("sha256") != contract["base_scheduler_spec_sha256"]):
        raise ValueError("base report producer admission does not bind the exact completed spec")
    base_scheduler_path, base_scheduler = read_bound(
        contract["base_scheduler_spec_path"], contract["base_scheduler_spec_sha256"], "base scheduler spec")
    job_id = base_scheduler.get("id")
    if not job_id:
        raise ValueError("base scheduler job id missing")
    receipt_path = Path(contract["base_scheduler_receipt_path"]).resolve()
    receipt = json.loads(receipt_path.read_text())
    if (receipt.get("id") != job_id or receipt.get("status") != "complete"
            or receipt.get("returncode") != 0 or receipt.get("source_files_changed_during_job") != []
            or set(receipt.get("expected_outputs", [])) != {str(completion_path)}):
        raise ValueError("base report producer execution receipt is incomplete or changed source files")
    before = receipt.get("source_snapshot_before", {})
    after = receipt.get("source_snapshot_after", {})
    if (before.get("identity_sha256") != after.get("identity_sha256")
            or not before.get("path") or not after.get("path")):
        raise ValueError("base report producer snapshots are missing or differ")
    source_files = _snapshot_files(Path(before["path"]), before["identity_sha256"])
    for source_path, expected_sha in base_spec.get("reporter_code_sha256", {}).items():
        resolved = Path(source_path).resolve()
        try:
            relative = str(resolved.relative_to(Path("/home/enjalot/code/latent-basemap").resolve()))
        except ValueError as exc:
            raise ValueError(f"reporter source outside bound repo: {source_path}") from exc
        if source_files.get(relative) != expected_sha:
            raise ValueError(f"base producer snapshot omitted or mismatched reporter source {relative}")
    if review.get("reviewer", {}).get("path") is None:
        raise ValueError("numerical review does not pin its reviewer source")
    reviewer_source, reviewer_sha = review["reviewer"]["path"], review["reviewer"]["sha256"]
    if sha_file(Path(reviewer_source)) != reviewer_sha:
        raise ValueError("pooled numerical reviewer source changed")

    manifest_path = Path(base_spec["role_manifest_path"]).resolve()
    manifest_sha = sha_file(manifest_path)
    if manifest_sha != base_spec.get("role_manifest_sha256"):
        raise ValueError("base report role manifest changed")
    manifest = json.loads(manifest_path.read_text())
    audit_path = Path(base_spec["role_audit_path"]).resolve()
    audit_sha = sha_file(audit_path)
    if audit_sha != base_spec.get("role_audit_sha256"):
        raise ValueError("base report role audit changed")
    audit = json.loads(audit_path.read_text())
    if (audit.get("status") != "passed" or audit.get("failures")
            or audit.get("manifest_id") != manifest.get("manifest_id")
            or audit.get("manifest_sha256") != manifest_sha):
        raise ValueError("role audit is not passed for the exact manifest")
    if (index.get("reporter_code_sha256") != {
            str(Path(__file__).with_name("metrics.py").resolve()): sha_file(Path(__file__).with_name("metrics.py")),
            str(Path(__file__).with_name("report.py").resolve()): sha_file(Path(__file__).with_name("report.py")),
            str(Path(__file__).with_name("test_cohort_report_v2.py").resolve()): sha_file(Path(__file__).with_name("test_cohort_report_v2.py")),
            str(Path(__file__).with_name("test_report_v2.py").resolve()): sha_file(Path(__file__).with_name("test_report_v2.py"))}):
        raise ValueError("base cohort reporter source pins differ from current implementation")

    freeze_path = Path(base_spec["evaluation_freeze_path"]).resolve()
    if sha_file(freeze_path) != base_spec["evaluation_freeze_sha256"]:
        raise ValueError("frozen evaluation recipe changed")
    freeze = json.loads(freeze_path.read_text())
    if freeze.get("test_outcomes_accessed_before_freeze") is not False:
        raise ValueError("evaluation freeze has an invalid pre-test access state")
    registered = freeze.get("cohorts", {}).get("fields", {}).get(DATASET, [])
    if len(registered) != 3:
        raise ValueError("expected exactly three registered OA cohort axes")

    indexed_jobs = index.get("cohort_jobs", [])
    if len(indexed_jobs) != 3:
        raise ValueError("staging index must contain exactly three cohort jobs")
    checked_axes = []
    for entry in indexed_jobs:
        axis, dimension = entry["cohort_axis"], entry["cohort_dimension"]
        if axis not in EXPECTED_AXES or EXPECTED_AXES[axis][0] != dimension or axis not in registered:
            raise ValueError(f"unexpected/unregistered cohort axis: {axis}/{dimension}")
        spec_path, cohort_spec = read_bound(entry["spec"]["path"], entry["spec"]["sha256"], f"{axis} cohort spec")
        scheduler_path, scheduler_spec = read_bound(entry["scheduler_spec"]["path"], entry["scheduler_spec"]["sha256"], f"{axis} scheduler spec")
        if (cohort_spec.get("schema") != "benchmark-test-cohort-report-spec-v1"
                or cohort_spec.get("dataset_id") != DATASET
                or int(cohort_spec.get("training_rows", -1)) != TRAINING_ROWS
                or cohort_spec.get("cohort_axis") != axis
                or cohort_spec.get("cohort_dimension") != dimension
                or Path(cohort_spec.get("test_report_completion_path", "")).resolve() != completion_path
                or cohort_spec.get("test_report_completion_sha256") != sha_file(completion_path)
                or Path(cohort_spec.get("role_manifest_path", "")).resolve() != manifest_path
                or cohort_spec.get("role_manifest_sha256") != manifest_sha
                or Path(cohort_spec.get("role_audit_path", "")).resolve() != audit_path
                or cohort_spec.get("role_audit_sha256") != audit_sha
                or cohort_spec.get("reporter_code_sha256") != index.get("reporter_code_sha256")):
            raise ValueError(f"{axis} cohort spec is not bound to the exact accepted report, roles and code")
        expected_job_id = entry["job_id"]
        expected_output = str(Path(entry["expected_output"]).resolve())
        expected_output_dir = Path(cohort_spec["output_dir"]).resolve()
        if expected_output_dir.exists() or Path(expected_output).exists():
            raise FileExistsError(f"cohort output already exists; refusing overwrite: {expected_output_dir}")
        expected_argv = [
            "/home/enjalot/code/latent-basemap/.venv/bin/python", "-m",
            "experiments.benchmark_20261019.test_cohort_report_v2", "--spec", str(spec_path)]
        if (scheduler_spec.get("id") != expected_job_id
                or scheduler_spec.get("argv") != expected_argv
                or scheduler_spec.get("threads") != 1
                or scheduler_spec.get("memory_gib") != 2
                or not (1 <= int(scheduler_spec.get("seconds", 0)) <= 1200)
                or scheduler_spec.get("gpu") is not False
                or scheduler_spec.get("is_fit") is not False
                or scheduler_spec.get("expected_outputs") != [expected_output]):
            raise ValueError(f"{axis} cohort scheduler job violates the reviewed resource/argv/output contract")

        binding_path = Path(cohort_spec["cohort_binding_path"]).resolve()
        if sha_file(binding_path) != cohort_spec["cohort_binding_sha256"]:
            raise ValueError(f"{axis} source cohort binding hash mismatch")
        label_binding = json.loads(binding_path.read_text())
        ids_path = Path(manifest["role_id_arrays"]["test_queries"])
        rows_path = Path(manifest["role_arrays"]["test_queries"])
        if not ids_path.is_absolute(): ids_path = manifest_path.parent / ids_path
        if not rows_path.is_absolute(): rows_path = manifest_path.parent / rows_path
        ids_path, rows_path = ids_path.resolve(), rows_path.resolve()
        groups_path = Path(cohort_spec["identity_group_ids_path"]).resolve()
        group_sha = sha_file(groups_path)
        if group_sha != cohort_spec["identity_group_ids_sha256"]:
            raise ValueError(f"{axis} identity group sidecar hash mismatch")
        group_record = audit.get("query_identity_groups", {}).get("test_queries", {})
        if Path(group_record.get("path", "")).resolve() != groups_path or group_record.get("sha256") != group_sha:
            raise ValueError(f"{axis} identity groups are not the independently audited test components")
        # This is the production consumer's real metadata-only label/role validator.
        consumer_binding = validate_metadata_binding(
            label_binding, dataset_id=DATASET, dimension=dimension,
            manifest=manifest, manifest_path=manifest_path, manifest_sha=manifest_sha,
            rows_path=rows_path, ids_path=ids_path)
        labels = _load_npy_header(Path(label_binding["labels"]["path"]).resolve(),
                                  label_binding["labels"]["sha256"], f"{axis} labels")
        groups = _load_npy_header(groups_path, group_sha, f"{axis} groups")
        ids_record = _load_npy_header(ids_path, manifest["role_id_sha256"]["test_queries"], "test ordered IDs")
        rows_record = _load_npy_header(rows_path, manifest["role_array_sha256"]["test_queries"], "test selectors")
        checked_axes.append({
            "axis": axis, "dimension": dimension,
            "cohort_spec": {"path": str(spec_path), "sha256": sha_file(spec_path)},
            "scheduler_spec": {"path": str(scheduler_path), "sha256": sha_file(scheduler_path)},
            "job_id": expected_job_id, "expected_output": expected_output,
            "cohort_binding": {"path": str(binding_path), "sha256": sha_file(binding_path)},
            "consumer_metadata_validation": consumer_binding,
            "labels": labels, "identity_groups": groups,
            "test_ids": ids_record, "test_selectors": rows_record,
            "output_directory_absent": True,
        })
    if {(row["axis"], row["dimension"]) for row in checked_axes} != {
            (axis, pair[0]) for axis, pair in EXPECTED_AXES.items()}:
        raise ValueError("staged cohort jobs do not cover the exact three registered OA axes")

    # Ensure all nine base panel summary bytes and accepted execution reviews are
    # the exact artifacts reviewed in the passed numerical report audit.
    admitted_panels = producer_admission.get("panels", [])
    if len(admitted_panels) != 9:
        raise ValueError("base producer admission does not bind exactly nine score panels")
    by_key = {}
    for panel in admitted_panels:
        key = (panel.get("method"), panel.get("panel"))
        if key in by_key:
            raise ValueError("duplicate base producer panel binding")
        by_key[key] = panel
    for method in EXPECTED_METHODS:
        for panel in EXPECTED_PANELS:
            record = by_key.get((method, panel))
            if record is None:
                raise ValueError(f"missing accepted base panel {method}/{panel}")
            summary_binding = record.get("summary", {})
            filename = f"{method}-{panel}.json"
            completed_binding = completion["scores"].get(filename)
            if completed_binding is None:
                raise ValueError(f"base report completion is missing {method}/{panel}")
            report_path = Path(completed_binding.get("path", "")).resolve()
            if sha_file(report_path) != completed_binding.get("sha256"):
                raise ValueError(f"base per-panel report output changed for {method}/{panel}")
            report_output = json.loads(report_path.read_text())
            report_binding = report_output.get("binding", {})
            if (Path(summary_binding.get("path", "")).resolve() != Path(report_binding.get("summary_path", "")).resolve()
                    or summary_binding.get("sha256") != report_binding.get("summary_sha256")
                    or sha_file(Path(summary_binding["path"])) != summary_binding["sha256"]
                    or report_output.get("dataset_id") != DATASET
                    or report_output.get("method") != method
                    or report_output.get("reference_panel") != panel
                    or report_output.get("training_rows") != TRAINING_ROWS
                    or report_output.get("queries") != 4096):
                raise ValueError(f"base accepted summary does not match completion bytes for {method}/{panel}")
            exec_path, exec_sha = record.get("accepted_execution", {}).get("path"), record.get("accepted_execution", {}).get("sha256")
            if not exec_path or sha_file(Path(exec_path)) != exec_sha:
                raise ValueError(f"accepted execution review missing/changed for {method}/{panel}")
            execution = json.loads(Path(exec_path).read_text())
            if execution.get("status") != "passed" or execution.get("failures"):
                raise ValueError(f"base panel execution review not passed for {method}/{panel}")

    result = {
        "schema": "openalex-2m-test-cohort-report-admission-preflight-v1",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "status": "preflight_passed_ready_for_root_admission",
        "authority": "none; this checker does not authorize or execute cohort reporting",
        "scope": "metadata-only; no score arrays, test coordinates, source vectors, embeddings, or cohort outcomes opened",
        "inputs": {
            "contract": {"path": str(contract_path), "sha256": sha_file(contract_path)},
            "staging_index": {"path": str(index_path), "sha256": sha_file(index_path)},
            "passed_numerical_review": {"path": str(review_path), "sha256": sha_file(review_path)},
            "base_completion": {"path": str(completion_path), "sha256": sha_file(completion_path)},
            "base_report_spec": {"path": str(base_spec_path), "sha256": sha_file(base_spec_path)},
            "base_scheduler_spec": {"path": str(base_scheduler_path), "sha256": sha_file(base_scheduler_path)},
            "base_scheduler_receipt": {"path": str(receipt_path), "sha256": sha_file(receipt_path)},
            "base_report_admission": {"path": str(admission_path), "sha256": sha_file(admission_path)},
            "role_manifest": {"path": str(manifest_path), "sha256": manifest_sha},
            "role_audit": {"path": str(audit_path), "sha256": audit_sha},
            "evaluation_freeze": {"path": str(freeze_path), "sha256": sha_file(freeze_path)},
        },
        "base_report": {
            "dataset_id": DATASET, "training_rows": TRAINING_ROWS,
            "method_panels": len(by_key), "queries": reviewed["queries"],
            "identity_families": reviewed["families"],
            "absolute_family_intervals": reviewed["absolute_family_intervals"],
            "paired_family_intervals": reviewed["paired_family_intervals"],
            "report_producer_status": receipt["status"],
            "source_snapshot_identity": before["identity_sha256"],
            "unchanged_sources": receipt["source_files_changed_during_job"] == [],
            "all_9_execution_and_summary_bindings_verified": True,
        },
        "registered_cohort_axes": checked_axes,
        "resource_contract": {"threads": 1, "memory_gib": 2, "max_seconds": 1200, "gpu": False},
    }
    output_path = output_path.resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if output_path.exists():
        raise FileExistsError(output_path)
    output_path.write_text(json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n")
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--contract", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = check(args.contract, args.output)
    print(json.dumps({"status": result["status"], "output": str(args.output.resolve()),
                      "axes": len(result["registered_cohort_axes"])}, sort_keys=True))


if __name__ == "__main__":
    main()
