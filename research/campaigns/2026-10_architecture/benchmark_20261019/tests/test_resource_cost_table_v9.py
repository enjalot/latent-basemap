from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from experiments.benchmark_20261019 import resource_cost_table_v9 as cost


def write_json(path: Path, payload: object) -> tuple[str, str]:
    raw = json.dumps(payload, sort_keys=True).encode() + b"\n"
    path.write_bytes(raw)
    return str(path), hashlib.sha256(raw).hexdigest()


def test_native_fit_throughput_and_bound_receipts(tmp_path: Path) -> None:
    model = tmp_path / "model.bin"
    model.write_bytes(b"model")
    train = tmp_path / "train.npy"
    train.write_bytes(b"train")
    proj = tmp_path / "proj.npy"
    proj.write_bytes(b"proj")
    fit_receipt = {
        "schema": "openalex-native-fit-v1", "status": "complete", "dataset": "toy",
        "method": "N2", "train_rows": 10, "dimension": 2, "fit_seconds": 2.0,
        "invocation_wall_seconds": 3.0, "max_rss_bytes": 100,
        "torch_peak_allocated_bytes": 20, "torch_peak_reserved_bytes": 30,
        "model_path": str(model), "checkpoint_path": str(model), "model_sha256": "m",
        "inference_roles": {
            "train": {"rows": 10, "projection_seconds": 0.5,
                      "coordinates": {"path": str(train), "bytes": 5, "sha256": "t"}},
            "dev_queries": {"rows": 4, "projection_seconds": 2.0,
                            "coordinates": {"path": str(proj), "bytes": 4, "sha256": "p"}},
            "projection": {"rows": 6, "projection_seconds": 3.0,
                           "coordinates": {"path": str(proj), "bytes": 4, "sha256": "p"}},
        },
    }
    fit_path, fit_sha = write_json(tmp_path / "fit.json", fit_receipt)
    scheduler_path, scheduler_sha = write_json(tmp_path / "scheduler.json", {
        "wall_seconds": 4.0, "cpu_seconds": 5.0, "peak_sampled_vram_bytes": 88
    })
    review = {"status": "passed", "failures": [], "method": "N2",
              "fit_receipt": {"path": fit_path, "sha256": fit_sha},
              "scheduler_receipt": {"path": scheduler_path, "sha256": scheduler_sha}}
    review_path, review_sha = write_json(tmp_path / "review.json", review)
    cell = {"dataset": "toy", "size": 10, "method": "N2", "status": "dev_checked", "fit_review": review_path}
    row, evidence = cost.build_cell(cell)
    assert row["fit_review_sha256"] == review_sha
    assert row["fit_seconds"] == 2.0
    assert row["fit_scheduler_wall_seconds"] == 4.0
    assert row["fit_scheduler_peak_sampled_vram_bytes"] == 88
    assert "separate process/device sampling" in row["fit_scheduler_vram_measurement_scope"]
    assert "torch allocated" in row["fit_scheduler_vram_measurement_scope"]
    assert row["projection_role_names"] == ["dev_queries", "projection"]
    assert row["projection_rows"] == 10
    assert row["projection_seconds"] == 5.0
    assert row["projection_rows_per_second"] == 2.0
    assert row["projection_output_bytes"] == 4
    assert row["fit_model_checkpoint_bytes"] == 5
    assert row["fit_train_coordinate_bytes"] == 5
    assert evidence["fit_receipt"]["sha256"] == fit_sha
    assert row["projection_peak_rss_bytes"] is None
    assert "does not isolate" in row["null_reasons"]["projection_peak_rss_bytes"]


def test_umap_dev_coordinate_alias_binds_projection_receipt(tmp_path: Path) -> None:
    train = tmp_path / "train.npy"
    train.write_bytes(b"train-coordinate")
    dev = tmp_path / "dev.npy"
    dev.write_bytes(b"dev-coordinate")
    proj = tmp_path / "proj.npy"
    proj.write_bytes(b"projection-coordinate")
    fit_payload = {"status": "complete", "method": "U2-d", "training_size": 10,
                   "dimension": 2, "fit_seconds": 6.0,
                   "coordinates": {"train": {"path": str(train), "bytes": len(train.read_bytes()), "sha256": "t"}},
                   "fit_state": {"path": str(train), "bytes": len(train.read_bytes()), "sha256": "t"},
                   "resource": {"max_rss_bytes": 100}}
    fit_path, fit_sha = write_json(tmp_path / "umap-fit.json", fit_payload)
    scheduler_path, scheduler_sha = write_json(tmp_path / "umap-job.json", {"wall_seconds": 8.0, "cpu_seconds": 7.0})
    projection = {"status": "complete", "projection_roles": {
        "dev_queries": {"shape": [4, 2], "projection_seconds": 2.0, "bytes": 32, "path": str(dev), "sha256": "d",
                        "projection": {"pipeline": "fixture"}},
        "projection": {"shape": [6, 2], "projection_seconds": 3.0, "bytes": 48, "path": str(proj), "sha256": "p",
                        "projection": {"pipeline": "fixture"}},
    }, "resource": {"max_rss_bytes": 200}}
    projection_path, projection_sha = write_json(tmp_path / "projection.json", projection)
    coordinate = {"status": "passed", "failures": [], "panels": [
        {"fit": {"path": fit_path, "sha256": fit_sha},
         "projection": {"path": projection_path, "sha256": projection_sha}}
    ]}
    coordinate_path, coordinate_sha = write_json(tmp_path / "coordinate.json", coordinate)
    review = {"status": "passed", "failures": [], "method": "U2-d",
              "fit_receipt": {"path": fit_path, "sha256": fit_sha},
              "scheduler_receipt": {"path": scheduler_path, "sha256": scheduler_sha}}
    review_path, _ = write_json(tmp_path / "fit-review.json", review)
    cell = {"dataset": "toy", "size": 10, "method": "U2-d", "status": "dev_checked",
            "fit_review": review_path, "dev_coordinate_review": coordinate_path}
    row, evidence = cost.build_cell(cell)
    assert row["coordinate_review_sha256"] == coordinate_sha
    assert row["projection_receipt_sha256"] == projection_sha
    assert row["projection_rows"] == 10
    assert row["projection_seconds"] == 5.0
    assert row["projection_rows_per_second"] == 2.0
    assert row["projection_peak_rss_bytes"] == 200
    assert row["projection_output_bytes"] == 80  # sum of the two distinct receipt-declared outputs
    assert evidence["projection_receipt"]["sha256"] == projection_sha


def test_passed_review_rejects_wrong_receipt_sha(tmp_path: Path) -> None:
    fit_path, _ = write_json(tmp_path / "fit.json", {"status": "complete", "rows": 2})
    review = {"status": "passed", "failures": [], "fit_receipt": {"path": fit_path, "sha256": "0" * 64}}
    review_path, _ = write_json(tmp_path / "review.json", review)
    with pytest.raises(ValueError, match="SHA mismatch"):
        cost.build_cell({"dataset": "toy", "size": 2, "method": "N2", "fit_review": review_path})


def test_missing_review_is_explicitly_null(tmp_path: Path) -> None:
    row, _ = cost.build_cell({"dataset": "toy", "size": 2, "method": "N2", "status": "planned"})
    assert row["fit_seconds"] is None
    assert row["projection_rows"] is None
    assert row["null_reasons"]["fit_seconds"] == "no_fit_review_in_accepted_board_snapshot"


def test_full_table_keeps_all_cells_and_failed_attempt(tmp_path: Path) -> None:
    ledger = {"schema": "benchmark-campaign-cost-ledger-v2", "snapshot_cutoff_utc": "2026-10-20T09:30:11Z",
              "inventory": [{"job_id": "failed-job", "status_at_cutoff": "failed",
                             "classification": {"stage": "fit", "method": "N2"},
                             "measured": {"wall_seconds": 7.0, "cpu_seconds": 2.0, "gpu_stage_seconds": 3.0, "reserved_thread_seconds": 14.0},
                             "receipt_snapshot": {"path": "/not/cell/receipt.json", "sha256": "f" * 64}},
                            {"job_id": "complete-job", "status_at_cutoff": "complete",
                             "classification": {"stage": "fit", "method": "N2"},
                             "measured": {"wall_seconds": 11.0, "cpu_seconds": 5.0, "gpu_stage_seconds": 4.0, "reserved_thread_seconds": 22.0},
                             "receipt_snapshot": {"path": "/not/cell/complete.json", "sha256": "e" * 64}},
                            {"job_id": "running-job", "status_at_cutoff": "running", "elapsed_to_cutoff_seconds": 9.0,
                             "measured": {"wall_seconds": None, "cpu_seconds": None, "gpu_stage_seconds": None, "reserved_thread_seconds": None}}],
              "method_attributed_stages": {}, "shared_and_support_stages": {}, "totals": {}}
    ledger_path, _ = write_json(tmp_path / "ledger.json", ledger)
    ledger_sha = hashlib.sha256(Path(ledger_path).read_bytes()).hexdigest()
    reconciliation = {
        "schema": "latent-basemap-cost-ledger-v10-all-attempt-reconciliation-v1",
        "inputs": {"ledger": {"sha256": ledger_sha}},
        "v10_attempt_receipt_totals": {"measured": {
            "wall_seconds": {"complete": 11.0, "failed": 7.0, "all_attempts_with_receipts": 18.0},
            "cpu_seconds": {"complete": 5.0, "failed": 2.0, "all_attempts_with_receipts": 7.0},
            "gpu_stage_seconds": {"complete": 4.0, "failed": 3.0, "all_attempts_with_receipts": 7.0},
            "reserved_thread_seconds": {"complete": 22.0, "failed": 14.0, "all_attempts_with_receipts": 36.0},
        }},
    }
    reconciliation_path, _ = write_json(tmp_path / "reconciliation.json", reconciliation)
    cells = [{"dataset": f"ds-{i}", "size": 524288, "method": "N2", "status": "planned"} for i in range(88)]
    reviews_path, _ = write_json(tmp_path / "reviews.json", {"updated_utc": "2026-10-20T09:00:00Z", "cells": cells})
    out_json, out_csv = tmp_path / "table.json", tmp_path / "table.csv"
    result = cost.build(Path(ledger_path), Path(reviews_path), Path(reconciliation_path), out_json, out_csv)
    table = json.loads(out_json.read_text())
    assert result["cell_count"] == 88
    assert table["campaign_attempt_count"] == 3
    assert table["schema"] == "latent-basemap-resource-cost-table-candidate-v9"
    assert "3 input ledger rows" in table["methodology"]["attempts"]
    assert table["campaign_attempts"][0]["status_at_cutoff"] == "failed"
    assert table["campaign_attempts"][0]["measured"]["wall_seconds"] == 7.0
    failed = table["attempt_receipt_cost_by_status"]["failed"]
    assert failed["job_count"] == 1
    assert failed["measured"]["wall_seconds"] == {
        "sum_of_recorded_values": 7.0, "records_with_value": 1, "records_without_value": 0
    }
    assert table["attempt_receipt_cost_by_status"]["complete"]["job_count"] == 1
    totals = table["reconciled_attempt_cost_totals"]
    assert totals["complete_measured_actuals"] == {"wall_seconds": 11.0, "cpu_seconds": 5.0, "gpu_stage_seconds": 4.0, "reserved_thread_seconds": 22.0}
    assert totals["failed_measured_actuals"] == {"wall_seconds": 7.0, "cpu_seconds": 2.0, "gpu_stage_seconds": 3.0, "reserved_thread_seconds": 14.0}
    assert totals["complete_plus_failed_measured_actuals"]["gpu_stage_seconds"] == 7.0
    assert totals["unfinished_elapsed_seconds_at_cutoff"] == 9.0
    assert totals["unfinished_elapsed_scope"].startswith("sum of elapsed_to_cutoff_seconds")
    assert len(table["cell_rows"]) == 88
    assert "failed-job" not in out_csv.read_text()  # CSV is the cell table; attempts remain in JSON.


def test_full_table_rejects_duplicate_or_missing_registered_cells(tmp_path: Path) -> None:
    ledger_path, _ = write_json(tmp_path / "ledger.json", {"schema": "benchmark-campaign-cost-ledger-v2", "inventory": []})
    cells = [{"dataset": f"ds-{i}", "size": 524288, "method": "N2"} for i in range(88)]
    cells[1] = dict(cells[0])
    reviews_path, _ = write_json(tmp_path / "reviews.json", {"cells": cells})
    with pytest.raises(ValueError, match="duplicate cell keys"):
        cost.build(Path(ledger_path), Path(reviews_path), Path(ledger_path), tmp_path / "out.json", tmp_path / "out.csv")


def test_interrupted_sample_bound_is_separate_from_terminal_costs(tmp_path: Path) -> None:
    ledger = {"schema": "benchmark-campaign-cost-ledger-v2", "snapshot_cutoff_utc": "2026-10-20T12:20:00Z",
              "inventory": [{"job_id": "complete", "status_at_cutoff": "complete",
                             "measured": {"wall_seconds": 2.0, "cpu_seconds": 1.0, "gpu_stage_seconds": 0.0, "reserved_thread_seconds": 1.0}}],
              "method_attributed_stages": {}, "shared_and_support_stages": {}, "totals": {}}
    ledger_path, _ = write_json(tmp_path / "ledger.json", ledger)
    ledger_sha = hashlib.sha256(Path(ledger_path).read_bytes()).hexdigest()
    reconciliation = {"schema": "latent-basemap-cost-ledger-v10-all-attempt-reconciliation-v1",
                      "inputs": {"ledger": {"sha256": ledger_sha}},
                      "v10_attempt_receipt_totals": {"measured": {
                          "wall_seconds": {"complete": 2.0, "failed": 0.0, "all_attempts_with_receipts": 2.0},
                          "cpu_seconds": {"complete": 1.0, "failed": 0.0, "all_attempts_with_receipts": 1.0},
                          "gpu_stage_seconds": {"complete": 0.0, "failed": 0.0, "all_attempts_with_receipts": 0.0},
                          "reserved_thread_seconds": {"complete": 1.0, "failed": 0.0, "all_attempts_with_receipts": 1.0}}}}
    reconciliation_path, _ = write_json(tmp_path / "reconciliation.json", reconciliation)
    cells = [{"dataset": f"ds-{i}", "size": 524288, "method": "N2", "status": "planned"} for i in range(88)]
    reviews_path, _ = write_json(tmp_path / "reviews.json", {"cells": cells})
    interrupted = {"schema": "manager-interrupted-sampled-lower-bound-v1",
                   "attempt": {"terminal_receipt_present": False, "included_in_complete_failed_actuals": False},
                   "resource_samples": {"sample_count": 51,
                       "sha256": "60790372407d5cd8624f9f8559f447d2feefd53c2d9afbe550f54738fea8adc0",
                       "last_observed_elapsed_seconds": 140.28179183322936,
                       "max_sampled_rss_bytes": 369344512}}
    interrupted_path, interrupted_sha = write_json(tmp_path / "interrupted.json", interrupted)
    output_json, output_csv = tmp_path / "out.json", tmp_path / "out.csv"
    reconciliation_sha = hashlib.sha256(Path(reconciliation_path).read_bytes()).hexdigest()
    classification = {"schema": "manager-interrupted-status-classification-v1",
                      "reconciliation": {"path": str(Path(reconciliation_path).resolve()), "sha256": reconciliation_sha},
                      "bucket_counts": {"match": False, "difference": {"interrupted": 1}},
                      "interrupted_job": {"terminal_runtime_inferred": False}}
    classification_path, classification_sha = write_json(tmp_path / "classification.json", classification)
    cost.build(Path(ledger_path), Path(reviews_path), Path(reconciliation_path), output_json, output_csv, Path(interrupted_path), Path(classification_path))
    table = json.loads(output_json.read_text())
    assert table["inputs"]["interrupted_sampled_lower_bound"]["sha256"] == interrupted_sha
    assert table["inputs"]["interrupted_status_classification"]["sha256"] == classification_sha
    assert table["interrupted_status_classification"]["bucket_counts"]["match"] is False
    assert table["interrupted_sampled_lower_bound"]["resource_samples"]["last_observed_elapsed_seconds"] == 140.28179183322936
    assert table["reconciled_attempt_cost_totals"]["complete_plus_failed_measured_actuals"]["wall_seconds"] == 2.0
