#!/usr/bin/env python3
"""Reconcile exact v10 receipt measurements with one captured status watcher snapshot."""
from __future__ import annotations
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
from typing import Any

GIB = 1024 ** 3


def sha_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def load_bytes(path: Path) -> tuple[bytes, dict[str, Any]]:
    before = path.stat()
    data = path.read_bytes()
    after = path.stat()
    stable = (before.st_size == after.st_size and before.st_mtime_ns == after.st_mtime_ns
              and len(data) == after.st_size)
    return data, {"path": str(path.resolve()), "size_bytes": len(data),
                  "mtime_ns_before": before.st_mtime_ns, "mtime_ns_after": after.st_mtime_ns,
                  "stable_during_read": stable, "sha256": sha_bytes(data)}


def _sum_measured(rows: list[dict[str, Any]], status: str, field: str) -> float:
    return sum(float((row.get("measured") or {}).get(field) or 0)
               for row in rows if row.get("status_at_cutoff") == status)


def build(ledger_path: Path, status_path: Path, snapshot_out: Path, output_path: Path) -> dict[str, Any]:
    for path in (snapshot_out, output_path):
        if path.exists():
            raise FileExistsError(path)
    ledger_path = ledger_path.resolve()
    status_path = status_path.resolve()
    ledger_data, ledger_read = load_bytes(ledger_path)
    ledger = json.loads(ledger_data)
    if ledger.get("schema") != "benchmark-campaign-cost-ledger-v2":
        raise ValueError("unexpected cost ledger schema")
    status_data, status_read = load_bytes(status_path)
    status = json.loads(status_data)
    if not status_read["stable_during_read"]:
        raise ValueError("status watcher changed while its captured bytes were read")
    snapshot_out.parent.mkdir(parents=True, exist_ok=True)
    snapshot_out.write_bytes(status_data)
    if sha_file(snapshot_out) != status_read["sha256"]:
        raise ValueError("captured status snapshot byte mismatch")

    inventory = ledger.get("inventory", [])
    receipt_metrics = ("cpu_seconds", "gpu_stage_seconds", "wall_seconds", "reserved_thread_seconds")
    receipt_totals: dict[str, Any] = {}
    for metric in receipt_metrics:
        complete = _sum_measured(inventory, "complete", metric)
        failed = _sum_measured(inventory, "failed", metric)
        receipt_totals[metric] = {"complete": complete, "failed": failed,
                                  "all_attempts_with_receipts": complete + failed}
    complete_count = sum(row.get("status_at_cutoff") == "complete" for row in inventory)
    failed_count = sum(row.get("status_at_cutoff") == "failed" for row in inventory)
    with_receipt = sum(row.get("receipt_snapshot") is not None and
                       (row.get("measured") or {}).get("cpu_seconds") is not None
                       for row in inventory)
    unfinished = [row for row in inventory if row.get("status_at_cutoff") in ("running", "staged_or_unknown")]
    live_pairs = [(row, (row.get("captured_live") or {}).get("elapsed_seconds"))
                  for row in unfinished if (row.get("captured_live") or {}).get("elapsed_seconds") is not None]
    cutoff_pairs = [(row, row.get("elapsed_to_cutoff_seconds")) for row in unfinished
                    if row.get("elapsed_to_cutoff_seconds") is not None]
    max_live = max(live_pairs, key=lambda pair: pair[1], default=(None, None))
    max_cutoff = max(cutoff_pairs, key=lambda pair: pair[1], default=(None, None))

    watcher_jobs = status.get("jobs", [])
    watcher_counts: dict[str, int] = {}
    watcher_gpu: dict[str, float] = {}
    for state in ("complete", "failed", "running", "deferred"):
        subset = [job for job in watcher_jobs if job.get("status") == state]
        watcher_counts[state] = len(subset)
        watcher_gpu[state] = sum(float(job.get("gpu_stage_seconds") or 0) for job in subset)
    ledger_ids = {row.get("job_id") for row in inventory}
    watcher_only = [job for job in watcher_jobs if job.get("id") not in ledger_ids]
    watcher_only_by_state = {}
    for state in ("complete", "failed", "running", "deferred"):
        subset = [job for job in watcher_only if job.get("status") == state]
        watcher_only_by_state[state] = {
            "count": len(subset),
            "gpu_stage_seconds": sum(float(job.get("gpu_stage_seconds") or 0) for job in subset),
        }

    st = os.statvfs(status_path.parent)
    data2_free_bytes = st.f_bavail * st.f_frsize
    status_utc = datetime.fromisoformat(status["updated_utc"].replace("Z", "+00:00"))
    campaign = Path(status_path).parent
    campaign_spec = json.loads((campaign / "campaign.json").read_text())
    gpu_cap_h = float(campaign_spec["resources"]["gpu_stage_hours_cap"])
    disk_cap_gib = campaign_spec["resources"]["new_disk_bytes_cap"] / GIB
    watcher_gpu_h = float(status["gpu_stage_hours"])
    watcher_disk_gib = float(status["disk_allocated_gib"])
    v10_path_gib = ledger["campaign_storage"]["path_allocated_bytes"] / GIB
    v10_inode_gib = ledger["campaign_storage"]["unique_inode_allocated_bytes"] / GIB
    output = {
        "schema": "latent-basemap-cost-ledger-v10-all-attempt-reconciliation-v1",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "scope": "metadata-only reconciliation; no score arrays, coordinates, source vectors, or embeddings read",
        "inputs": {
            "ledger": {"path": str(ledger_path), "sha256": ledger_read["sha256"],
                       "snapshot_cutoff_utc": ledger.get("snapshot_cutoff_utc"),
                       "captured_utc": ledger.get("captured_utc"), "stable_during_read": ledger_read["stable_during_read"]},
            "status_source": {**status_read, "updated_utc": status.get("updated_utc")},
            "captured_status_snapshot": {"path": str(snapshot_out.resolve()),
                                         "sha256": status_read["sha256"], "size_bytes": len(status_data)},
        },
        "v10_attempt_receipt_totals": {
            "inventory_jobs": len(inventory), "complete_receipt_jobs": complete_count,
            "failed_receipt_jobs": failed_count, "jobs_with_receipt_and_cpu_measurement": with_receipt,
            "measured": receipt_totals,
            "source_note": "complete and failed receipt-backed measurements are summed separately; failed attempts remain charged; running and staged rows have no completed CPU/GPU measurement and are excluded from actuals",
        },
        "v10_live_unfinished_observations": {
            "inventory_unfinished_jobs": len(unfinished),
            "observed_elapsed_job_count": ledger.get("totals", {}).get("live_elapsed_job_count"),
            "observed_elapsed_sum_seconds": ledger.get("totals", {}).get("live_elapsed_observed_seconds"),
            "cutoff_elapsed_sum_seconds": ledger.get("totals", {}).get("elapsed_to_cutoff_seconds_unfinished"),
            "max_observed_elapsed": ({"job_id": max_live[0]["job_id"], "seconds": max_live[1]}
                                     if max_live[0] else None),
            "max_cutoff_elapsed": ({"job_id": max_cutoff[0]["job_id"], "seconds": max_cutoff[1]}
                                   if max_cutoff[0] else None),
            "not_added_to_receipt_actuals": True,
        },
        "current_status_watcher": {
            "path": str(status_path), "snapshot_sha256": status_read["sha256"],
            "updated_utc": status.get("updated_utc"), "job_counts_field": status.get("job_counts"),
            "job_record_counts": watcher_counts,
            "job_record_counts_match_field": status.get("job_counts") == watcher_counts,
            "gpu_stage_hours_field": watcher_gpu_h,
            "gpu_stage_seconds_by_job_status": watcher_gpu,
            "gpu_stage_seconds_complete_and_failed": watcher_gpu["complete"] + watcher_gpu["failed"],
            "gpu_stage_seconds_running": watcher_gpu["running"],
            "watcher_only_relative_to_v10_inventory": watcher_only_by_state,
        },
        "resource_runway": {
            "gpu_stage_hours_cap": gpu_cap_h,
            "gpu_stage_hours_remaining_watcher_field": gpu_cap_h - watcher_gpu_h,
            "deadline_utc": campaign_spec.get("deadline_utc"),
            "seconds_to_deadline_from_watcher_timestamp": (datetime.fromisoformat(campaign_spec["deadline_utc"].replace("Z", "+00:00")) - status_utc).total_seconds(),
            "new_fit_cutoff_utc": campaign_spec.get("new_fit_cutoff_utc"),
            "seconds_to_fit_cutoff_from_watcher_timestamp": (datetime.fromisoformat(campaign_spec["new_fit_cutoff_utc"].replace("Z", "+00:00")) - status_utc).total_seconds(),
            "campaign_disk_cap_gib": disk_cap_gib,
            "watcher_disk_allocated_gib": watcher_disk_gib,
            "campaign_disk_cap_remaining_gib": disk_cap_gib - watcher_disk_gib,
            "v10_path_sum_allocated_gib": v10_path_gib,
            "v10_unique_inode_allocated_gib": v10_inode_gib,
            "v10_hardlink_path_minus_unique_gib": v10_path_gib - v10_inode_gib,
            "watcher_minus_v10_path_sum_gib": watcher_disk_gib - v10_path_gib,
            "data2_free_bytes_observed_at_capture": data2_free_bytes,
            "data2_free_gib_observed_at_capture": data2_free_bytes / GIB,
            "data2_free_floor_gib": campaign_spec["resources"]["data2_free_floor_gib"],
            "data2_floor_margin_gib": data2_free_bytes / GIB - campaign_spec["resources"]["data2_free_floor_gib"],
            "cpu_total_current_watcher_unavailable": True,
        },
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if output_path.exists():
        raise FileExistsError(output_path)
    output_path.write_text(json.dumps(output, indent=2, sort_keys=True, allow_nan=False) + "\n")
    return output


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--ledger", type=Path, required=True)
    p.add_argument("--status", type=Path, required=True)
    p.add_argument("--snapshot-out", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    result = build(args.ledger, args.status, args.snapshot_out, args.output)
    print(json.dumps({"schema": result["schema"], "ledger_sha256": result["inputs"]["ledger"]["sha256"],
                      "status_sha256": result["inputs"]["status_source"]["sha256"],
                      "output": str(args.output.resolve())}, sort_keys=True))


if __name__ == "__main__":
    main()
