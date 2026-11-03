from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from experiments.benchmark_20261019 import review_remaining_2m_three_method_report_admission_v4 as admission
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


def _npy(path: Path, values):
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(path, np.asarray(values), allow_pickle=False)
    return path


def _synthetic_production_board(tmp_path: Path, dataset: str, monkeypatch):
    """Small real-schema fixture passed through the qualified production builder."""
    from experiments.benchmark_20261019 import run_method_comparison_report_v3 as consumer

    root = tmp_path / dataset
    roles = root / "roles"
    ids = {
        "dev_queries": _npy(roles / "dev-ids.npy", np.asarray([101, 102], dtype=np.int64)),
        "train_512k": _npy(roles / "train-ids.npy", np.arange(4096, dtype=np.int64) + 1000),
    }
    rows = {
        "dev_queries": _npy(roles / "dev-rows.npy", np.asarray([4, 9], dtype=np.int64)),
        "train_512k": _npy(roles / "train-rows.npy", np.arange(4096, dtype=np.int64) + 20),
    }
    dims = tuple(stager.DATASETS[dataset]["dimensions"].values())
    labels = {dim: _npy(roles / f"{dim}.npy", np.asarray(["group-a", "group-b"], dtype="U16"))
              for dim in dims}
    groups = {
        "dev_queries": _npy(roles / "dev-groups.npy", np.asarray([1, 2], dtype=np.int64)),
        "fitted_queries": _npy(roles / "fit-groups.npy", np.arange(4096, dtype=np.int64)),
    }
    manifest_id = f"fixture-{dataset}-manifest"
    manifest_path = _write(root / "manifest.json", {
        "dataset_id": dataset, "manifest_id": manifest_id, "identity_status": "verified",
        "role_sizes": {"train_2m": 2_000_000, "ref_heldout": 4, "proj_4m": 8},
        "role_arrays": {key: str(path.resolve()) for key, path in rows.items()},
        "role_id_arrays": {key: str(path.resolve()) for key, path in ids.items()},
        "role_array_sha256": {key: _sha(path) for key, path in rows.items()},
        "role_id_sha256": {key: _sha(path) for key, path in ids.items()},
    })
    manifest_sha = _sha(manifest_path)
    audit_path = _write(root / "role-audit.json", {
        "status": "passed", "manifest_id": manifest_id, "manifest_sha256": manifest_sha,
        "query_identity_groups": {name: _bind(path) for name, path in groups.items()},
    })
    cohort_path = _write(root / "cohort.json", {
        "status": "complete", "dataset_id": dataset,
        "role_manifest": {"manifest_id": manifest_id, "sha256": manifest_sha},
        "checks": {"dev_and_test_query_roles_only": True,
            "query_order_matches_role_manifest": True, "embedding_values_opened": False,
            "model_outputs_opened": False, "scores_or_outcomes_opened": False},
        "roles": {"dev_queries": {"dimensions": {
            dim: {"labels": _bind(path)} for dim, path in labels.items()}}},
    })

    fit_paths, fit_reviews, board_cells = {}, {}, []
    for method in stager.METHODS:
        fit_path = _write(root / method / "fit-receipt.json", {"method": method})
        fit_review_path = _write(root / method / "fit-review.json", {
            "status": "passed", "failures": [], "fit_receipt": _bind(fit_path)})
        fit_paths[method] = fit_path
        fit_reviews[method] = fit_review_path
        arithmetic_panels, coordinate_panels, execution_panels = [], [], []
        checked_files = {}
        for query in sorted(stager.PUBLIC_QUERY_ROLES):
            source_role = "dev_queries" if query == "dev_queries" else "train_512k"
            qids = np.load(ids[source_role], allow_pickle=False)
            if query == "fitted_train_prefix4096":
                qids = qids[:4096]
            query_hash = consumer.query_ids_content_sha256(qids)
            for ref in sorted(stager.PUBLIC_REFERENCES):
                panel_dir = root / method / query / ref
                panel_dir.mkdir(parents=True, exist_ok=True)
                arrays = {
                    "budget_labels": np.asarray(["B15", "B250", "B2000", "fraction_0.01pct",
                        "fraction_0.1pct", "fraction_1pct"], dtype="U24"),
                    "budgets": np.asarray([15, 250, 2000, 1, 2, 3], dtype=np.int64),
                    "recall": np.zeros((len(qids), 6), dtype=np.float32),
                    "coverage": np.ones(len(qids), dtype=np.float32),
                    "conditional_recall": np.zeros((len(qids), 6), dtype=np.float32),
                    "excluded_mass": np.zeros((len(qids), 6), dtype=np.float32),
                    "eligible_but_missed": np.zeros((len(qids), 6), dtype=np.int64),
                    "rank_min_one_based": np.ones(len(qids), dtype=np.int64),
                    "rank_max_one_based": np.ones(len(qids), dtype=np.int64),
                    "truth_offsets": np.arange(len(qids) + 1, dtype=np.int64),
                    "truth_ids": np.arange(len(qids), dtype=np.int64),
                    "truth_weights": np.ones(len(qids), dtype=np.float32),
                    "categories_15_250_2000_beyond_excluded": np.zeros((len(qids), 3), dtype=np.int64),
                }
                array_records, array_paths, array_hashes = {}, {}, {}
                for name, values in arrays.items():
                    path = _npy(panel_dir / f"{name}.npy", values)
                    record = _bind(path)
                    array_records[name] = record
                    array_paths[name] = path.name
                    array_hashes[name] = record["sha256"]
                    checked_files[str(path.resolve())] = record["sha256"]
                summary_path = _write(panel_dir / "summary.json", {
                    "comparison_identity": {"method": method, "training_rows": stager.SIZE,
                        "query_role": query, "reference_panel": ref, "query_ids_sha256": query_hash},
                    "identity": {"config": {"user": {"dataset_id": dataset,
                        "fit_receipt": str(fit_paths[method].resolve()),
                        "fit_receipt_sha256": _sha(fit_paths[method])}},
                        "input_sha256": array_hashes},
                    "source_role_identity": {"manifest_id": manifest_id,
                        "manifest_path": str(manifest_path.resolve()), "manifest_sha256": manifest_sha},
                    "arrays": array_paths,
                })
                summary_binding = _bind(summary_path)
                arithmetic_panels.append({"summary": summary_binding,
                    "score_array_files": array_records})
                coordinate_panels.append({"summary": summary_binding,
                    "role_manifest": _bind(manifest_path), "fit": _bind(fit_paths[method])})
                execution_panels.append({"summary": summary_binding,
                    "output_arrays": array_records,
                    "arithmetic_review": {}, "coordinate_review": {}})
        arithmetic_path = _write(root / method / "arithmetic-review.json", {
            "status": "passed", "failures": [], "panels": arithmetic_panels})
        coordinate_path = _write(root / method / "coordinate-review.json", {
            "status": "passed", "failures": [], "panels": coordinate_panels})
        for panel in execution_panels:
            panel["arithmetic_review"] = _bind(arithmetic_path)
            panel["coordinate_review"] = _bind(coordinate_path)
        execution_path = _write(root / method / "execution-review.json", {
            "status": "passed", "failures": [], "checked_files": checked_files,
            "panels": execution_panels})
        board_cells.append({"dataset": dataset, "size": stager.SIZE, "method": method,
            "accepted_public_panels": 6, "fit_review": str(fit_reviews[method].resolve()),
            "public_review": str(arithmetic_path.resolve()),
            "coordinate_review": str(coordinate_path.resolve()),
            "public_execution_review": str(execution_path.resolve())})

    if dataset == "monet-clip":
        pilot_bundle_path = root / "pilot-bundle.json"
        pilot_bundle = {"dataset_id": dataset, "training_rows": 524_288,
            "methods": list(stager.METHODS), "cells": [{"dataset_id": dataset,
                "method": method, "training_rows": 524_288, "manifest_id": manifest_id,
                "cohorts": {"source_collection": {"receipt": _bind(cohort_path)}}}
                for method in stager.METHODS]}
        _write(pilot_bundle_path, pilot_bundle)
        pilot_spec_path = _write(root / "pilot-spec.json", {"argv": ["python", "-m", "report",
            "--input-bundle", str(pilot_bundle_path.resolve())]})
        _write(root / "pilot-review.json", {"status": "passed", "failures": [],
            "dataset_id": dataset, "training_rows": 524_288,
            "scheduler_spec": _bind(pilot_spec_path), "panels": [{"ok": True} for _ in range(3)]})

    data_root = tmp_path
    def relative(path):
        return str(Path(path).resolve().relative_to(data_root.resolve()))

    config = {"manifest": relative(manifest_path), "audit": relative(audit_path),
        "cohort": relative(cohort_path), "dimensions": dict(zip(stager.DATASETS[dataset]["dimensions"], dims)),
        "optional_dimensions": set()}
    if dataset == "monet-clip":
        config["pilot_input_bundle"] = relative(pilot_bundle_path)
        config["pilot_report_review"] = relative(root / "pilot-review.json")
    monkeypatch.setattr(stager, "ROOT", data_root)
    monkeypatch.setattr(stager, "DATASETS", {**stager.DATASETS, dataset: config})
    monkeypatch.setattr(stager, "FREEZE", admission.EVALUATION_FREEZE)
    monkeypatch.setattr(stager, "REPORTING", admission.REPORTING_REGISTRATION)
    monkeypatch.setattr(admission, "ROOT", data_root)
    return {"cells": board_cells}, root


@pytest.mark.parametrize("dataset", sorted(admission.DATASETS))
def test_actual_production_request_builder_and_consumer_accept_four_dataset_schemas(dataset, tmp_path, monkeypatch):
    board, _ = _synthetic_production_board(tmp_path, dataset, monkeypatch)
    output_root = tmp_path / "staged"
    index = stager.stage_public(dataset, board, output_root)
    request_path = Path(index["request"]["path"])
    board_path = _write(tmp_path / "captured-board.json", board)
    # Invoke the unmodified qualified consumer on the exact bundle emitted by
    # stage_public, then the real adapter against that emitted request.
    request = json.loads(request_path.read_text())
    bundle_path = Path(request["input_bundle"]["path"])
    checked_bundle, _, checked_cells = admission.consumer.validate_bundle(bundle_path, load_values=False)
    assert checked_bundle["dataset_id"] == dataset and len(checked_cells) == 3
    checked = admission._validate_request_metadata(request_path, board_path)
    assert checked["dataset_id"] == dataset
    assert checked["registered_cohort_dimensions"] == list(admission.COHORT_LABELS[dataset])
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
