from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from experiments.benchmark_20261019 import review_remaining_2m_three_method_report_admission_v3 as admission
from experiments.benchmark_20261019 import stage_remaining_2m_reports_v3 as stager


def _write(path: Path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(value, (dict, list)):
        path.write_text(json.dumps(value, sort_keys=True) + "\n")
    else:
        path.write_bytes(value)
    return path


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _bind(path: Path):
    return {"path": str(path.resolve()), "sha256": _sha(path)}


def _fixture(tmp_path, monkeypatch):
    dataset = "minilm-mix"
    manifest_path = _write(tmp_path / "manifest.json", {
        "dataset_id": dataset, "manifest_id": "mini-manifest-v5",
        "identity_status": "verified"})
    labels_path = _write(tmp_path / "corpus.npy", b"opaque fixture labels")
    cohort_path = _write(tmp_path / "cohort.json", {
        "status": "complete", "dataset_id": dataset,
        "role_manifest": {"manifest_id": "mini-manifest-v5", "sha256": _sha(manifest_path)},
        "roles": {"dev_queries": {"dimensions": {"corpus": {
            "labels": _bind(labels_path)}}}}})
    fit_receipts = {}
    bundle_cells, validated_cells, board_cells = [], [], []
    methods = list(admission.METHODS)
    for method in methods:
        fit_path = _write(tmp_path / method / "fit.json", {"method": method})
        fit_review = _write(tmp_path / method / "fit-review.json", {
            "status": "passed", "failures": [], "fit_receipt": _bind(fit_path)})
        fit_receipts[method] = _bind(fit_path)
        review_panels, coordinate_panels, execution_panels = [], [], []
        bundle_panels = []
        validated_panels = {}
        for query in sorted(admission.EXPECTED_QUERIES):
            for ref in sorted(admission.EXPECTED_REFS):
                summary_path = _write(tmp_path / method / query / ref / "summary.json", {
                    "dataset_id": dataset, "method": method, "query_role": query,
                    "reference_panel": ref})
                summary = _bind(summary_path)
                review_panels.append({"summary": summary})
                coordinate_panels.append({"summary": summary})
                execution_panels.append({"summary": summary})
                bundle_panels.append({"query_role": query, "reference_panel": ref,
                    "source_reference_panel": ref, "summary": summary,
                    "fit_receipt_sha256": fit_receipts[method]["sha256"]})
                validated_panels[f"{query}::{ref}"] = {
                    "fit_receipt_path": fit_receipts[method]["path"],
                    "fit_receipt_sha256": fit_receipts[method]["sha256"]}
        bundle_review = _write(tmp_path / method / "bundle-review.json", {
            "status": "passed", "failures": [], "panels": review_panels})
        coordinate_review = _write(tmp_path / method / "coordinate-review.json", {
            "status": "passed", "failures": [], "panels": coordinate_panels})
        execution_review = _write(tmp_path / method / "execution-review.json", {
            "status": "passed", "failures": [], "panels": execution_panels})
        bundle_cells.append({"dataset_id": dataset, "method": method,
            "training_rows": admission.SIZE, "manifest_id": "mini-manifest-v5",
            "role_manifest": _bind(manifest_path), "bundle_review": _bind(bundle_review),
            "coordinate_review": _bind(coordinate_review),
            "execution_review": _bind(execution_review),
            "cohorts": {"corpus": {"labels": _bind(labels_path),
                                    "receipt": _bind(cohort_path)}} ,
            "panels": bundle_panels})
        validated_cells.append({"cell": bundle_cells[-1], "panels": validated_panels})
        board_cells.append({"dataset": dataset, "size": admission.SIZE, "method": method,
            "accepted_public_panels": 6, "fit_review": str(fit_review),
            "public_review": str(bundle_review), "coordinate_review": str(coordinate_review),
            "public_execution_review": str(execution_review)})

    bundle = {"schema": "benchmark-method-comparison-input-bundle-v1",
        "campaign_root": str(tmp_path), "dataset_id": dataset,
        "training_rows": admission.SIZE, "methods": methods,
        "reporting_registration": _bind(admission.REPORTING_REGISTRATION),
        "reference_panels": sorted(admission.EXPECTED_REFS),
        "status": "draft_for_manager_review", "cells": bundle_cells}
    bundle_path = _write(tmp_path / "input-bundle.json", bundle)
    report_path = tmp_path / "report.json"
    job = {"id": "mini-report-test", "argv": [str(admission.REPO / ".venv/bin/python"), "-m",
        "experiments.benchmark_20261019.run_method_comparison_report_v3", "--input-bundle",
        str(bundle_path.resolve()), "--output", str(report_path.resolve())],
        "threads": 2, "memory_gib": 1, "seconds": 900, "disk_gib": .02,
        "gpu": False, "is_fit": False, "expected_outputs": [str(report_path.resolve())]}
    job_path = _write(tmp_path / "job.json", job)
    request = {"schema": "benchmark-method-comparison-report-request-v1",
        "status": "draft_for_manager_admission", "dataset_id": dataset,
        "training_rows": admission.SIZE, "methods": methods,
        "query_roles": ["dev_queries", "fitted_train_prefix4096"],
        "references": sorted(admission.EXPECTED_REFS),
        "bootstrap": {"replicates": 2000, "seed": 20261019,
            "resampling_unit": "audited query identity family"},
        "input_bundle": _bind(bundle_path), "scheduler_spec": _bind(job_path),
        "expected_output": str(report_path.resolve()),
        "registered_cohort_dimensions": ["corpus"]}
    request_path = _write(tmp_path / "request.json", request)
    board_path = _write(tmp_path / "board.json", {"cells": board_cells})
    monkeypatch.setattr(admission.consumer, "validate_bundle",
        lambda path, load_values=False: (bundle,
            json.loads(admission.REPORTING_REGISTRATION.read_text()), validated_cells))
    return request_path, board_path, request, bundle, bundle_path, job_path, cohort_path


def test_accepts_exact_staged_three_method_report_contract(tmp_path, monkeypatch):
    request_path, board_path, *_ = _fixture(tmp_path, monkeypatch)
    checked = admission._validate_request_metadata(request_path, board_path)
    assert checked["dataset_id"] == "minilm-mix"
    assert checked["validated_public_cells"] == 3
    assert checked["validated_public_panels"] == 18
    assert checked["score_values_read"] is False


def test_request_dimension_keys_match_the_qualified_stager():
    assert admission.COHORT_DIMENSION_KEYS == {
        dataset: tuple(config["dimensions"].values())
        for dataset, config in stager.DATASETS.items()}


def test_rejects_live_mutable_board_path(tmp_path, monkeypatch):
    request_path, _, *_ = _fixture(tmp_path, monkeypatch)
    with pytest.raises(ValueError, match="immutable captured board"):
        admission._validate_request_metadata(request_path, admission.ROOT / "reviews.json")


@pytest.mark.parametrize("field,value,match", [
    ("dataset_id", "openalex-denseon", "outside the 2M completion scope"),
    ("training_rows", 524288, "outside the 2M completion scope"),
    ("methods", ["N2", "U2-d"], "method order/set"),
])
def test_rejects_wrong_request_identity(tmp_path, monkeypatch, field, value, match):
    request_path, board_path, request, *_ = _fixture(tmp_path, monkeypatch)
    request[field] = value
    _write(request_path, request)
    with pytest.raises(ValueError, match=match):
        admission._validate_request_metadata(request_path, board_path)


def test_rejects_scheduler_resource_change(tmp_path, monkeypatch):
    request_path, board_path, _, _, _, job_path, _ = _fixture(tmp_path, monkeypatch)
    request = json.loads(request_path.read_text())
    job = json.loads(job_path.read_text())
    job["memory_gib"] = 8
    _write(job_path, job)
    request["scheduler_spec"] = _bind(job_path)
    _write(request_path, request)
    with pytest.raises(ValueError, match="resource settings"):
        admission._validate_request_metadata(request_path, board_path)


def test_rejects_report_output_that_already_exists(tmp_path, monkeypatch):
    request_path, board_path, request, *_ = _fixture(tmp_path, monkeypatch)
    _write(Path(request["expected_output"]), {"old": True})
    with pytest.raises(ValueError, match="fresh and absent"):
        admission._validate_request_metadata(request_path, board_path)


def test_rejects_changed_input_bundle_binding(tmp_path, monkeypatch):
    request_path, board_path, request, *_ = _fixture(tmp_path, monkeypatch)
    request["input_bundle"]["sha256"] = "0" * 64
    _write(request_path, request)
    with pytest.raises(ValueError, match="input bundle binding changed"):
        admission._validate_request_metadata(request_path, board_path)


def test_rejects_wrong_registered_cohort_axis(tmp_path, monkeypatch):
    request_path, board_path, request, *_ = _fixture(tmp_path, monkeypatch)
    request["registered_cohort_dimensions"] = ["source_register"]
    _write(request_path, request)
    with pytest.raises(ValueError, match="cohort dimensions"):
        admission._validate_request_metadata(request_path, board_path)


def test_rejects_duplicate_method_cells_even_if_method_list_is_correct(tmp_path, monkeypatch):
    request_path, board_path, request, bundle, bundle_path, *_ = _fixture(tmp_path, monkeypatch)
    bundle["cells"][1]["method"] = "N2"
    _write(bundle_path, bundle)
    request["input_bundle"] = _bind(bundle_path)
    _write(request_path, request)
    monkeypatch.setattr(admission.consumer, "validate_bundle",
        lambda path, load_values=False: (bundle,
            json.loads(admission.REPORTING_REGISTRATION.read_text()), [
            {"cell": cell, "panels": {key: {"fit_receipt_path": "/tmp/fit.json",
                "fit_receipt_sha256": "f" * 64}
                for query in admission.EXPECTED_QUERIES for ref in admission.EXPECTED_REFS
                for key in [f"{query}::{ref}"]}}
            for cell in bundle["cells"]]))
    with pytest.raises(ValueError, match="method order/set"):
        admission._validate_request_metadata(request_path, board_path)


@pytest.mark.parametrize("mutation,match", [
    ("unknown-axis", "cohort axes differ"),
    ("failed-receipt", "cohort receipt does not bind"),
])
def test_rejects_wrong_or_failed_source_cohort(tmp_path, monkeypatch, mutation, match):
    request_path, board_path, request, bundle, bundle_path, _, cohort_path = _fixture(tmp_path, monkeypatch)
    if mutation == "unknown-axis":
        for cell in bundle["cells"]:
            cell["cohorts"]["invented"] = cell["cohorts"].pop("corpus")
    else:
        cohort = json.loads(cohort_path.read_text())
        cohort["status"] = "failed"
        _write(cohort_path, cohort)
        for cell in bundle["cells"]:
            cell["cohorts"]["corpus"]["receipt"] = _bind(cohort_path)
    _write(bundle_path, bundle)
    request["input_bundle"] = _bind(bundle_path)
    _write(request_path, request)
    monkeypatch.setattr(admission.consumer, "validate_bundle",
        lambda path, load_values=False: (bundle,
            json.loads(admission.REPORTING_REGISTRATION.read_text()), [
            {"cell": cell, "panels": {key: {"fit_receipt_path": "/tmp/fit.json",
                "fit_receipt_sha256": "f" * 64}
                for query in admission.EXPECTED_QUERIES for ref in admission.EXPECTED_REFS
                for key in [f"{query}::{ref}"]}}
            for cell in bundle["cells"]]))
    with pytest.raises(ValueError, match=match):
        admission._validate_request_metadata(request_path, board_path)
