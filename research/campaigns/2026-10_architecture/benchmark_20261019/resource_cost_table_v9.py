#!/usr/bin/env python3
"""Build a receipt-bound resource-cost inventory without opening score/vector data."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
from typing import Any

ROOT = Path("/data2/latent-basemap-research/benchmark-20261019")
LEDGER = ROOT / "reports/campaign-cost-ledger-20261020T1220Z-v11.json"
RECONCILIATION = ROOT / "reports/campaign-cost-ledger-v10-all-attempt-reconciliation-v1.json"
CELL_FIELDS = [
    "dataset", "training_rows", "method", "board_status", "fit_review_status",
    "fit_seconds", "fit_scheduler_wall_seconds", "fit_scheduler_cpu_seconds",
    "fit_peak_rss_bytes", "fit_peak_vram_allocated_bytes", "fit_peak_vram_reserved_bytes",
    "fit_scheduler_peak_sampled_vram_bytes", "fit_scheduler_vram_measurement_scope",
    "fit_memory_measurement_scope", "projection_memory_measurement_scope",
    "fit_model_checkpoint_bytes", "fit_train_coordinate_bytes", "fit_state_bytes",
    "projection_role_names", "projection_rows", "projection_seconds",
    "projection_rows_per_second", "projection_peak_rss_bytes", "projection_output_bytes",
    "fit_review_path", "fit_review_sha256", "fit_receipt_path", "fit_receipt_sha256",
    "fit_job_receipt_path", "fit_job_receipt_sha256", "projection_receipt_path",
    "projection_receipt_sha256", "coordinate_review_path", "coordinate_review_sha256",
    "null_reasons",
]


def sha_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def load_bound(path_value: str | Path, expected_sha: str | None = None) -> tuple[dict[str, Any], dict[str, Any]]:
    path = Path(path_value).resolve()
    raw = path.read_bytes()
    actual = sha_bytes(raw)
    if expected_sha is not None and actual != expected_sha:
        raise ValueError(f"SHA mismatch for bound JSON {path}: {actual} != {expected_sha}")
    return json.loads(raw), {"path": str(path), "sha256": actual, "bytes": len(raw)}


def binding(value: Any) -> tuple[str | None, str | None]:
    if not isinstance(value, dict):
        return None, None
    return value.get("path"), value.get("sha256")


def _file_metadata(path_value: Any, declared_sha: Any = None, declared_bytes: Any = None) -> dict[str, Any] | None:
    if not path_value:
        return None
    path = Path(str(path_value))
    if not path.is_file():
        return {"path": str(path), "exists": False, "declared_bytes": declared_bytes,
                "declared_sha256": declared_sha}
    st = path.stat()
    return {"path": str(path.resolve()), "exists": True, "stat_bytes": st.st_size,
            "mtime_ns": st.st_mtime_ns, "declared_bytes": declared_bytes,
            "declared_sha256": declared_sha}


def _dedup_artifact_bytes(items: list[dict[str, Any] | None]) -> int | None:
    total = 0
    seen: set[str] = set()
    found = False
    for item in items:
        if not item or not item.get("exists"):
            continue
        path = str(item["path"])
        if path in seen:
            continue
        seen.add(path)
        size = item.get("declared_bytes")
        if size is None:
            size = item.get("stat_bytes")
        if size is None:
            continue
        total += int(size)
        found = True
    return total if found else None


def _fit_outputs(receipt: dict[str, Any]) -> tuple[int | None, int | None, int | None, list[dict[str, Any]]]:
    model_paths = []
    for key in ("model_path", "checkpoint_path"):
        p = receipt.get(key)
        if p:
            model_paths.append(_file_metadata(p, receipt.get("model_sha256") if key == "model_path" else receipt.get("checkpoint_sha256")))
    train_artifact = None
    # Native and UMAP receipts use different, explicit train-coordinate fields.
    inf = receipt.get("inference_roles") or {}
    train = inf.get("train", {}) if isinstance(inf, dict) else {}
    c = train.get("coordinates", {}) if isinstance(train, dict) else {}
    if c:
        train_artifact = _file_metadata(c.get("path"), c.get("sha256"), c.get("bytes"))
    if train_artifact is None:
        coords = receipt.get("coordinates") or {}
        train_coords = coords.get("train") if isinstance(coords, dict) else None
        if isinstance(train_coords, dict):
            train_artifact = _file_metadata(train_coords.get("path"), train_coords.get("sha256"), train_coords.get("bytes"))
    fit_state = receipt.get("fit_state")
    state_artifact = None
    if isinstance(fit_state, dict) and fit_state.get("path"):
        state_artifact = _file_metadata(fit_state.get("path"), fit_state.get("sha256"), fit_state.get("bytes"))
    return (_dedup_artifact_bytes(model_paths),
            _dedup_artifact_bytes([train_artifact]),
            _dedup_artifact_bytes([state_artifact]),
            [x for x in model_paths + [train_artifact, state_artifact] if x is not None])


def _native_projection(receipt: dict[str, Any]) -> dict[str, Any] | None:
    roles = receipt.get("inference_roles")
    if not isinstance(roles, dict):
        return None
    chosen = []
    for name, role in roles.items():
        if name == "train" or not isinstance(role, dict):
            continue
        secs = role.get("projection_seconds")
        coord = role.get("coordinates") or {}
        shape = coord.get("shape") or []
        rows = role.get("rows")
        if rows is None and shape:
            rows = shape[0]
        if secs is None and isinstance(role.get("rows_per_second"), (int, float)) and role["rows_per_second"] > 0 and rows is not None:
            secs = rows / float(role["rows_per_second"])
        if isinstance(secs, (float, int)) and isinstance(rows, int) and rows >= 0:
            chosen.append({"name": name, "rows": rows, "seconds": float(secs),
                           "output": _file_metadata(coord.get("path"), coord.get("sha256"), coord.get("bytes"))})
    if not chosen:
        return None
    seconds = sum(x["seconds"] for x in chosen)
    rows = sum(x["rows"] for x in chosen)
    return {"roles": chosen, "rows": rows, "seconds": seconds,
            "rows_per_second": rows / seconds if seconds > 0 else None,
            "peak_rss_bytes": None,
            "memory_scope": "fit receipt does not isolate inference-phase RSS; run-level fit max RSS is not relabeled as projection peak",
            "output_bytes": _dedup_artifact_bytes([x["output"] for x in chosen]),
            "scope": "non-training inference roles explicitly recorded in the accepted native fit receipt"}


def _umap_projection(cell: dict[str, Any], expected_fit: dict[str, Any]) -> tuple[dict[str, Any] | None, dict[str, Any] | None, dict[str, Any] | None]:
    path = cell.get("coordinate_review") or cell.get("dev_coordinate_review") or cell.get("public_coordinate_review")
    if not path:
        return None, None, None
    review, ref = load_bound(path)
    if review.get("status") != "passed" or review.get("failures"):
        return None, ref, None
    receipts: dict[tuple[str, str], tuple[dict[str, Any], dict[str, Any]]] = {}
    for panel in review.get("panels", []):
        pbind = panel.get("projection")
        if not isinstance(pbind, dict):
            continue
        if panel.get("fit", {}).get("path") != expected_fit.get("path") or panel.get("fit", {}).get("sha256") != expected_fit.get("sha256"):
            raise ValueError(f"coordinate panel fit binding differs for {cell['dataset']} {cell['size']} {cell['method']}")
        p, meta = load_bound(pbind["path"], pbind.get("sha256"))
        if p.get("status") != "complete":
            raise ValueError(f"projection receipt not complete: {pbind['path']}")
        receipts[(pbind["path"], pbind["sha256"])] = (p, meta)
    if len(receipts) != 1:
        return None, ref, None
    projection_receipt, projection_ref = next(iter(receipts.values()))
    role_rows = []
    for role_name, rec in (projection_receipt.get("projection_roles") or {}).items():
        if not isinstance(rec, dict):
            continue
        proj = rec.get("projection") or {}
        shape = rec.get("shape") or proj.get("shape") or []
        rows = int(shape[0]) if shape else None
        seconds = rec.get("projection_seconds")
        if role_name == "train":
            continue
        if rows is None or not isinstance(seconds, (float, int)):
            continue
        role_rows.append({"name": role_name, "rows": rows, "seconds": float(seconds),
                          "output": _file_metadata(rec.get("path"), rec.get("sha256"), rec.get("bytes"))})
    if not role_rows:
        return None, ref, projection_ref
    total_rows = sum(x["rows"] for x in role_rows)
    total_seconds = sum(x["seconds"] for x in role_rows)
    return ({"roles": role_rows, "rows": total_rows, "seconds": total_seconds,
             "rows_per_second": total_rows / total_seconds if total_seconds > 0 else None,
             "peak_rss_bytes": (projection_receipt.get("resource") or {}).get("max_rss_bytes"),
             "memory_scope": "accepted projection-only receipt resource.max_rss_bytes",
             "output_bytes": _dedup_artifact_bytes([x["output"] for x in role_rows]),
             "scope": "non-training roles in the accepted UMAP projection-only receipt"}, ref, projection_ref)


def _empty_cell(cell: dict[str, Any], reason: str) -> dict[str, Any]:
    row = {k: None for k in CELL_FIELDS}
    row.update({"dataset": cell["dataset"], "training_rows": cell["size"], "method": cell["method"],
                "board_status": cell.get("status"), "fit_review_status": None,
                "null_reasons": {k: reason for k in CELL_FIELDS if k not in ("dataset", "training_rows", "method", "board_status", "null_reasons")}})
    return row


def _attempt_totals_by_status(inventory: list[dict[str, Any]]) -> dict[str, Any]:
    fields = ("wall_seconds", "cpu_seconds", "gpu_stage_seconds", "reserved_thread_seconds")
    out: dict[str, Any] = {}
    for status in ("complete", "failed", "running", "staged_or_unknown"):
        rows = [r for r in inventory if r.get("status_at_cutoff") == status]
        measured: dict[str, Any] = {}
        for field in fields:
            values = [float(r["measured"][field]) for r in rows
                      if isinstance(r.get("measured"), dict) and isinstance(r["measured"].get(field), (int, float))]
            measured[field] = {"sum_of_recorded_values": sum(values) if values else None,
                               "records_with_value": len(values), "records_without_value": len(rows) - len(values)}
        out[status] = {"job_count": len(rows), "jobs_with_receipt": sum(bool(r.get("receipt_snapshot")) for r in rows),
                       "measured": measured}
    return out


def build_cell(cell: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    key = (cell["dataset"], int(cell["size"]), cell["method"])
    fr_path = cell.get("fit_review")
    if not fr_path:
        return _empty_cell(cell, "no_fit_review_in_accepted_board_snapshot"), {"cell": key, "fit_review": None}
    fit_review, fit_review_meta = load_bound(fr_path)
    if fit_review.get("status") != "passed" or fit_review.get("failures"):
        row = _empty_cell(cell, "fit_review_not_passed")
        row["fit_review_status"] = fit_review.get("status")
        row["fit_review_path"] = fit_review_meta["path"]
        row["fit_review_sha256"] = fit_review_meta["sha256"]
        return row, {"cell": key, "fit_review": fit_review_meta, "fit_review_status": fit_review.get("status")}
    fit_bind = fit_review.get("fit_receipt")
    if not isinstance(fit_bind, dict) or not fit_bind.get("path") or not fit_bind.get("sha256"):
        raise ValueError(f"passed fit review lacks exact fit receipt binding for {key}")
    fit_receipt, fit_meta = load_bound(fit_bind["path"], fit_bind["sha256"])
    if fit_receipt.get("status") not in ("complete", "passed"):
        raise ValueError(f"accepted fit receipt has non-complete status for {key}")
    recorded_training_rows = fit_receipt.get("training_size")
    if recorded_training_rows is None:
        recorded_training_rows = fit_receipt.get("rows")
    if recorded_training_rows is None:
        recorded_training_rows = fit_receipt.get("train_rows")
    if recorded_training_rows is None:
        recorded_training_rows = (fit_receipt.get("binding") or {}).get("recipe", {}).get("dataset_rows")
    if recorded_training_rows != int(cell["size"]):
        raise ValueError(f"fit receipt training size does not match board cell {key}")
    if fit_receipt.get("method") not in (None, cell["method"]):
        raise ValueError(f"fit receipt method mismatch for {key}")
    if fit_review.get("method") not in (None, cell["method"]):
        raise ValueError(f"fit receipt method mismatch for {key}")

    scheduler_bind = fit_review.get("scheduler_receipt") or fit_review.get("job_receipt")
    scheduler_meta = None
    scheduler = None
    if isinstance(scheduler_bind, dict) and scheduler_bind.get("path") and scheduler_bind.get("sha256"):
        scheduler, scheduler_meta = load_bound(scheduler_bind["path"], scheduler_bind["sha256"])

    model_bytes, train_bytes, fit_state_bytes, artifact_meta = _fit_outputs(fit_receipt)
    is_umap = str(cell["method"]).startswith("U")
    projection = None
    coordinate_meta = None
    projection_meta = None
    if is_umap:
        projection, coordinate_meta, projection_meta = _umap_projection(cell, fit_bind)
    else:
        projection = _native_projection(fit_receipt)

    nulls: dict[str, str] = {}
    fit_seconds = fit_receipt.get("fit_seconds", fit_receipt.get("elapsed_seconds"))
    if fit_seconds is None:
        nulls["fit_seconds"] = "accepted_fit_receipt_has_no_fit_seconds"
    if scheduler is None:
        nulls.update({"fit_scheduler_wall_seconds": "accepted_fit_review_has_no_scheduler_receipt_binding",
                      "fit_scheduler_cpu_seconds": "accepted_fit_review_has_no_scheduler_receipt_binding"})
    peak_rss = fit_receipt.get("max_rss_bytes") or (fit_receipt.get("resource") or {}).get("max_rss_bytes")
    if peak_rss is None and scheduler:
        peak_rss = scheduler.get("peak_sampled_rss_bytes")
    if peak_rss is None:
        nulls["fit_peak_rss_bytes"] = "fit_receipt_and_scheduler_receipt_have_no_peak_rss"
    fit_memory_scope = ("fit receipt max_rss_bytes; process-level scope as recorded by producer"
                        if fit_receipt.get("max_rss_bytes") is not None else
                        "fit receipt resource.max_rss_bytes; process-level scope as recorded by producer"
                        if (fit_receipt.get("resource") or {}).get("max_rss_bytes") is not None else
                        "scheduler sampled process RSS" if scheduler and scheduler.get("peak_sampled_rss_bytes") is not None else None)
    vram_alloc = fit_receipt.get("torch_peak_allocated_bytes")
    vram_reserved = fit_receipt.get("torch_peak_reserved_bytes")
    if vram_alloc is None:
        nulls["fit_peak_vram_allocated_bytes"] = "receipt_has_no_torch_peak_allocated_bytes_or_gpu_measurement"
    if vram_reserved is None:
        nulls["fit_peak_vram_reserved_bytes"] = "receipt_has_no_torch_peak_reserved_bytes_or_gpu_measurement"
    scheduler_vram = (scheduler or {}).get("peak_sampled_vram_bytes")
    if scheduler_vram is None:
        nulls["fit_scheduler_peak_sampled_vram_bytes"] = "bound_scheduler_receipt_has_no_sampled_vram_peak"
    if projection is None:
        nulls.update({"projection_role_names": "no accepted public inference/projection receipt with role counts and times",
                      "projection_rows": "no accepted public inference/projection receipt with role counts and times",
                      "projection_seconds": "no accepted public inference/projection receipt with role counts and times",
                      "projection_rows_per_second": "no accepted public inference/projection receipt with role counts and times",
                      "projection_peak_rss_bytes": "no accepted public inference/projection receipt with peak RSS",
                      "projection_output_bytes": "no accepted public inference/projection receipt with role output bytes"})
    elif projection.get("peak_rss_bytes") is None:
        nulls["projection_peak_rss_bytes"] = projection.get("memory_scope", "receipt does not isolate projection peak RSS")
    if model_bytes is None:
        nulls["fit_model_checkpoint_bytes"] = "fit receipt has no bound model/checkpoint artifacts"
    if train_bytes is None:
        nulls["fit_train_coordinate_bytes"] = "fit receipt has no bound training-coordinate artifact"
    if fit_state_bytes is None:
        nulls["fit_state_bytes"] = "fit receipt has no separate fuzzy/layout fit-state artifact"

    row = {k: None for k in CELL_FIELDS}
    row.update({
        "dataset": cell["dataset"], "training_rows": int(cell["size"]), "method": cell["method"],
        "board_status": cell.get("status"), "fit_review_status": fit_review.get("status"),
        "fit_seconds": fit_seconds,
        "fit_scheduler_wall_seconds": (scheduler or {}).get("wall_seconds"),
        "fit_scheduler_cpu_seconds": (scheduler or {}).get("cpu_seconds"),
        "fit_peak_rss_bytes": peak_rss,
        "fit_peak_vram_allocated_bytes": vram_alloc,
        "fit_peak_vram_reserved_bytes": vram_reserved,
        "fit_scheduler_peak_sampled_vram_bytes": scheduler_vram,
        "fit_scheduler_vram_measurement_scope": (
            "scheduler sampled VRAM peak; separate process/device sampling measure, not torch allocated or reserved counters"
            if scheduler_vram is not None else None
        ),
        "fit_memory_measurement_scope": fit_memory_scope,
        "projection_memory_measurement_scope": projection.get("memory_scope") if projection else None,
        "fit_model_checkpoint_bytes": model_bytes,
        "fit_train_coordinate_bytes": train_bytes,
        "fit_state_bytes": fit_state_bytes,
        "projection_role_names": [r["name"] for r in projection["roles"]] if projection else None,
        "projection_rows": projection.get("rows") if projection else None,
        "projection_seconds": projection.get("seconds") if projection else None,
        "projection_rows_per_second": projection.get("rows_per_second") if projection else None,
        "projection_peak_rss_bytes": projection.get("peak_rss_bytes") if projection else None,
        "projection_output_bytes": projection.get("output_bytes") if projection else None,
        "fit_review_path": fit_review_meta["path"], "fit_review_sha256": fit_review_meta["sha256"],
        "fit_receipt_path": fit_meta["path"], "fit_receipt_sha256": fit_meta["sha256"],
        "fit_job_receipt_path": scheduler_meta["path"] if scheduler_meta else None,
        "fit_job_receipt_sha256": scheduler_meta["sha256"] if scheduler_meta else None,
        "projection_receipt_path": projection_meta["path"] if projection_meta else None,
        "projection_receipt_sha256": projection_meta["sha256"] if projection_meta else None,
        "coordinate_review_path": coordinate_meta["path"] if coordinate_meta else None,
        "coordinate_review_sha256": coordinate_meta["sha256"] if coordinate_meta else None,
        "null_reasons": nulls,
    })
    evidence = {"cell": {"dataset": key[0], "training_rows": key[1], "method": key[2]},
                "fit_review": fit_review_meta, "fit_receipt": fit_meta,
                "fit_scheduler_receipt": scheduler_meta,
                "coordinate_review": coordinate_meta, "projection_receipt": projection_meta,
                "fit_artifacts_stat_only": artifact_meta,
                "projection_roles": projection.get("roles") if projection else None}
    return row, evidence


def _reconcile_attempt_totals(ledger: dict[str, Any], reconciliation: dict[str, Any], totals_by_status: dict[str, Any]) -> dict[str, Any]:
    if reconciliation.get("schema") != "latent-basemap-cost-ledger-v10-all-attempt-reconciliation-v1":
        raise ValueError("unexpected v10 all-attempt reconciliation schema")
    expected_ledger = reconciliation.get("inputs", {}).get("ledger", {})
    if expected_ledger.get("sha256") != ledger.get("_loaded_sha256"):
        raise ValueError("reconciliation is not bound to the exact input ledger bytes")
    measured = reconciliation.get("v10_attempt_receipt_totals", {}).get("measured")
    if not isinstance(measured, dict):
        raise ValueError("reconciliation lacks complete/failed measured totals")
    fields = ("wall_seconds", "cpu_seconds", "gpu_stage_seconds", "reserved_thread_seconds")
    status_sums: dict[str, dict[str, float]] = {}
    for status in ("complete", "failed"):
        status_sums[status] = {
            field: float(totals_by_status[status]["measured"][field]["sum_of_recorded_values"] or 0.0)
            for field in fields
        }
    combined = {field: status_sums["complete"][field] + status_sums["failed"][field] for field in fields}
    for field in fields:
        expected = measured[field]
        for status in ("complete", "failed"):
            recorded = expected[status]
            if not math.isclose(status_sums[status][field], float(recorded), rel_tol=1e-12, abs_tol=1e-6):
                raise ValueError(f"{status} {field} does not reconcile to independent v10 audit")
        if not math.isclose(combined[field], float(expected["all_attempts_with_receipts"]), rel_tol=1e-12, abs_tol=1e-6):
            raise ValueError(f"combined {field} does not reconcile to independent v10 audit")
    unfinished_elapsed = sum(float(r.get("elapsed_to_cutoff_seconds") or 0.0)
                             for r in ledger.get("inventory", [])
                             if r.get("status_at_cutoff") in ("running", "staged_or_unknown"))
    return {
        "complete_measured_actuals": status_sums["complete"],
        "failed_measured_actuals": status_sums["failed"],
        "complete_plus_failed_measured_actuals": combined,
        "unfinished_elapsed_seconds_at_cutoff": unfinished_elapsed,
        "unfinished_elapsed_scope": "sum of elapsed_to_cutoff_seconds for running/staged_or_unknown inventory rows; not charged as completed CPU/GPU actuals",
        "reconciliation_schema": reconciliation["schema"],
        "reconciliation_ledger_sha256": expected_ledger["sha256"],
    }


def build(ledger_path: Path, reviews_path: Path, reconciliation_path: Path, output_json: Path, output_csv: Path, interrupted_lower_bound_path: Path | None = None, interrupted_classification_path: Path | None = None) -> dict[str, Any]:
    if output_json.exists() or output_csv.exists():
        raise FileExistsError("refuse to overwrite resource cost table output")
    ledger, ledger_meta = load_bound(ledger_path)
    if ledger.get("schema") != "benchmark-campaign-cost-ledger-v2":
        raise ValueError("unexpected cost ledger schema")
    reviews, reviews_meta = load_bound(reviews_path)
    reconciliation, reconciliation_meta = load_bound(reconciliation_path)
    interrupted_meta = None
    interrupted_bound = None
    if interrupted_lower_bound_path is not None:
        interrupted_bound, interrupted_meta = load_bound(interrupted_lower_bound_path)
        if interrupted_bound.get("schema") != "manager-interrupted-sampled-lower-bound-v1":
            raise ValueError("unexpected interrupted lower-bound schema")
        interrupted_attempt = interrupted_bound.get("attempt") or {}
        if interrupted_attempt.get("terminal_receipt_present") is not False or interrupted_attempt.get("included_in_complete_failed_actuals") is not False:
            raise ValueError("interrupted samples must remain separate from terminal actuals")
        samples = interrupted_bound.get("resource_samples") or {}
        if samples.get("sample_count") != 51 or samples.get("sha256") != "60790372407d5cd8624f9f8559f447d2feefd53c2d9afbe550f54738fea8adc0":
            raise ValueError("interrupted Full-train sample binding differs from reviewed evidence")
        if samples.get("last_observed_elapsed_seconds") != 140.28179183322936 or samples.get("max_sampled_rss_bytes") != 369344512:
            raise ValueError("interrupted sample lower-bound measurements differ from reviewed evidence")
    classification_meta = None
    status_classification = None
    if interrupted_classification_path is not None:
        status_classification, classification_meta = load_bound(interrupted_classification_path)
        if status_classification.get("schema") != "manager-interrupted-status-classification-v1":
            raise ValueError("unexpected interrupted status classification schema")
        if (status_classification.get("reconciliation") != {"path": reconciliation_meta["path"], "sha256": reconciliation_meta["sha256"]} or
                status_classification.get("bucket_counts", {}).get("match") is not False or
                status_classification.get("bucket_counts", {}).get("difference") != {"interrupted": 1} or
                status_classification.get("interrupted_job", {}).get("terminal_runtime_inferred") is not False):
            raise ValueError("interrupted classification must bind the exact reconciliation and its status-bucket exception")
    ledger["_loaded_sha256"] = ledger_meta["sha256"]
    cells = reviews.get("cells")
    if not isinstance(cells, list) or len(cells) != 88:
        raise ValueError("expected exactly 88 registered benchmark cells in immutable reviews snapshot")
    keys = [(c.get("dataset"), c.get("size"), c.get("method")) for c in cells]
    if len(set(keys)) != len(keys):
        raise ValueError("duplicate cell keys in reviews snapshot")
    cell_rows, cell_evidence = [], []
    for cell in cells:
        row, evidence = build_cell(cell)
        cell_rows.append(row)
        cell_evidence.append(evidence)

    exact_receipts: dict[tuple[str, str], tuple[dict[str, Any], str]] = {}
    for e in cell_evidence:
        for name in ("fit_receipt", "fit_scheduler_receipt", "projection_receipt"):
            rec = e.get(name)
            if rec:
                exact_receipts[(rec["path"], rec["sha256"])] = (e["cell"], name)
    attempts = []
    for item in ledger.get("inventory", []):
        rec = item.get("receipt_snapshot") or {}
        ident = (rec.get("path"), rec.get("sha256"))
        exact = exact_receipts.get(ident) if all(ident) else None
        classification = item.get("classification") or {}
        attempts.append({
            "job_id": item.get("job_id"), "status_at_cutoff": item.get("status_at_cutoff"),
            "stage": classification.get("stage"), "method": classification.get("method"),
            "ownership": classification.get("ownership"), "classification_basis": classification.get("method_basis"),
            "started_utc": item.get("started_utc"), "ended_utc_at_cutoff": item.get("ended_utc_at_cutoff"),
            "receipt_path": rec.get("path"), "receipt_sha256": rec.get("sha256"),
            "spec_path": (item.get("spec_snapshot") or {}).get("path"),
            "spec_sha256": (item.get("spec_snapshot") or {}).get("sha256"),
            "measured": item.get("measured"),
            "exact_cell_binding": ({"cell": exact[0], "receipt_role": exact[1]} if exact else None),
            "cell_attribution_note": (None if exact else "No exact accepted-cell receipt path+SHA join; retained as campaign-level attempt without inferring cell from job name."),
        })
    method_stages = ledger.get("method_attributed_stages", {})
    shared_stages = ledger.get("shared_and_support_stages", {})
    shared_rows = []
    for stage, methods in method_stages.items():
        for method, metrics in methods.items():
            shared_rows.append({"scope": "method_aggregate_not_per_cell", "stage": stage, "method": method,
                               "metrics": metrics, "source": "input ledger method_attributed_stages"})
    for stage, metrics in shared_stages.items():
        shared_rows.append({"scope": "campaign_shared_or_support_aggregate", "stage": stage, "method": None,
                            "metrics": metrics, "source": "input ledger shared_and_support_stages"})

    attempt_totals = _attempt_totals_by_status(ledger.get("inventory", []))
    reconciled_totals = _reconcile_attempt_totals(ledger, reconciliation, attempt_totals)
    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    output = {
        "schema": "latent-basemap-resource-cost-table-candidate-v9",
        "authority": "candidate_only_pending_root_review",
        "created_utc": __import__("datetime").datetime.now(__import__("datetime").timezone.utc).isoformat(),
        "scope": "metadata and accepted-receipt metadata only; no vector, embedding, coordinate, score-array or model payload opened",
        "inputs": {"ledger": ledger_meta, "reviews_snapshot": reviews_meta, "all_attempts_reconciliation": reconciliation_meta,
                   "interrupted_sampled_lower_bound": interrupted_meta,
                   "interrupted_status_classification": classification_meta,
                   "ledger_snapshot_cutoff_utc": ledger.get("snapshot_cutoff_utc"),
                   "reviews_snapshot_updated_utc": reviews.get("updated_utc")},
        "interrupted_sampled_lower_bound": interrupted_bound,
        "interrupted_status_classification": status_classification,
        "methodology": {
            "accepted_fit": "Only fit_review references in the immutable board snapshot whose bound review status is passed and failures are empty; fit and scheduler receipt bytes must match exact path+SHA bindings.",
            "projection_throughput": "Native methods sum non-training inference_roles explicitly measured in the accepted fit receipt. UMAP uses the unique public projection-only receipt bound by accepted coordinate review. Rows divided by summed per-role projection_seconds; this is a receipt-defined aggregate, not an isolated kernel benchmark.",
            "storage": "Output sizes come from explicit receipt byte counts or stat metadata for receipt-bound output paths. Stat-only size fields do not assert content rehash. Fit state, model/checkpoint, training coordinates, and non-training projection outputs remain separate.",
            "attempts": f"All {len(attempts):,} input ledger rows are retained with complete/failed/running/staged status and measured fields. Complete and failed receipt-backed totals are separately reconciled to the independent v10 all-attempt audit; unfinished elapsed time is separate and is not charged as completed resource actuals. The interrupted Full-train sample is bound in a separate lower-bound appendix and is not added to terminal actuals. Cell attribution is attached only through exact accepted receipt path+SHA joins; job names are not used to infer cell identity.",
            "fit_vram": "Scheduler sampled VRAM peak is reported separately from fit receipt torch allocated/reserved counters; these are distinct measurement scopes and are not interchangeable.",
            "shared_cost": "Shared graph, source search, source truth, diagnostics, reporting, manager review, and unclassified costs are kept in distinct ledger aggregate records and a full attempt inventory; they are not apportioned to cells.",
            "ledger_limit": "Cost measurements stop at the bound ledger snapshot cutoff. The current board snapshot may reflect later accepted work; no post-cutoff job cost is inferred.",
        },
        "cell_count": len(cell_rows), "cell_rows": cell_rows, "cell_evidence": cell_evidence,
        "campaign_attempt_count": len(attempts), "campaign_attempts": attempts,
        "attempt_receipt_cost_by_status": attempt_totals,
        "reconciled_attempt_cost_totals": reconciled_totals,
        "method_aggregate_stages": [x for x in shared_rows if x["scope"] == "method_aggregate_not_per_cell"],
        "shared_and_support_stages": [x for x in shared_rows if x["scope"] == "campaign_shared_or_support_aggregate"],
        "cost_totals_at_cutoff": ledger.get("totals"),
        "acceptance_note": "This table does not upgrade board status. A pending cell has null accepted-fit metrics even when an unaccepted receipt or attempt exists.",
    }
    output_json.write_text(json.dumps(output, indent=2, sort_keys=True, allow_nan=False) + "\n")
    with output_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=CELL_FIELDS, extrasaction="raise")
        writer.writeheader()
        for row in cell_rows:
            flattened = {k: (json.dumps(v, sort_keys=True) if isinstance(v, (dict, list)) else v)
                         for k, v in row.items()}
            writer.writerow(flattened)
    return {"schema": output["schema"], "cell_count": len(cell_rows), "campaign_attempt_count": len(attempts),
            "accepted_fit_count": sum(r["fit_review_status"] == "passed" for r in cell_rows),
            "output_json": str(output_json.resolve()), "output_csv": str(output_csv.resolve()),
            "ledger_sha256": ledger_meta["sha256"], "reviews_snapshot_sha256": reviews_meta["sha256"]}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--ledger", type=Path, default=LEDGER)
    p.add_argument("--reconciliation", type=Path, default=RECONCILIATION)
    p.add_argument("--reviews-snapshot", type=Path, required=True)
    p.add_argument("--output-json", type=Path, required=True)
    p.add_argument("--output-csv", type=Path, required=True)
    p.add_argument("--interrupted-lower-bound", type=Path)
    p.add_argument("--interrupted-classification", type=Path)
    args = p.parse_args()
    print(json.dumps(build(args.ledger, args.reviews_snapshot, args.reconciliation, args.output_json, args.output_csv, args.interrupted_lower_bound, args.interrupted_classification), sort_keys=True))


if __name__ == "__main__":
    main()
