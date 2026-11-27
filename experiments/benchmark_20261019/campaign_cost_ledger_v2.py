"""Build a cutoff-aware, replayable campaign resource ledger (v2).

Scheduler JSON inputs are read once and snapshotted by content hash. The
campaign disk walk does not follow symlinks and reports both path-level and
unique-inode allocation so hardlinks are visible rather than silently hidden.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import stat
from datetime import datetime, timezone
from pathlib import Path

METHOD_RE = re.compile(r"(?<![A-Za-z0-9])(?:N2|N3|U2-d|U2-n60|U3-d)(?![A-Za-z0-9])")
FIT_EXECUTABLES = {"native_fit.py", "parametric_fit.py", "run.py"}


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(8 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _dt(value):
    if not value:
        return None
    result = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if result.tzinfo is None:
        raise ValueError(f"naive scheduler timestamp: {value}")
    return result.astimezone(timezone.utc)


def _command_identity(spec):
    argv = spec.get("argv") or []
    if not isinstance(argv, list):
        return None, None
    executable = next((str(x) for x in argv if str(x).endswith(".py")), None)
    module = None
    if "-m" in argv:
        i = argv.index("-m")
        if i + 1 < len(argv):
            module = str(argv[i + 1])
    return (Path(executable).name if executable else None), module


def classify(job_id, spec):
    """Classify conservatively; review/control jobs outrank fit markers."""
    argv_name, module = _command_identity(spec)
    explicit_stage = spec.get("campaign_stage") or spec.get("stage")
    method = spec.get("method")
    method_basis = "explicit_spec_field" if method else None
    if not method:
        matches = sorted(set(METHOD_RE.findall(job_id)))
        if len(matches) == 1:
            method, method_basis = matches[0], "unique_method_token_in_job_id"
        elif len(matches) > 1:
            method_basis = "ambiguous_method_tokens_in_job_id"

    tokens = set(job_id.lower().replace("_", "-").split("-"))
    review_command = bool(module and any(x in module.lower() for x in ("review", "publish", "audit", "manager")))
    review_job = (job_id.lower().startswith("manager-") or "manager" in tokens
                  or review_command or bool(spec.get("is_manager")))
    if review_job:
        stage, stage_basis = "manager_review", "review_or_manager_job_precedence"
    elif explicit_stage:
        stage, stage_basis = str(explicit_stage), "explicit_spec_field"
    elif "source" in tokens and "search" in tokens:
        stage, stage_basis = "source_search", "job_id_tokens"
    elif "graph" in tokens or "knn" in tokens:
        stage, stage_basis = "graph", "job_id_tokens"
    elif "truth" in tokens:
        stage, stage_basis = "source_truth", "job_id_tokens"
    elif "score" in tokens:
        stage, stage_basis = "score", "job_id_tokens"
    elif "inference" in tokens or "insert" in tokens or "projection" in tokens:
        stage, stage_basis = "inference", "job_id_tokens"
    elif "diagnostic" in tokens or "geometry" in tokens or "collapse" in tokens:
        stage, stage_basis = "diagnostics", "job_id_tokens"
    elif "report" in tokens or "cohort" in tokens:
        stage, stage_basis = "reporting", "job_id_tokens"
    elif spec.get("is_fit") is True and argv_name in FIT_EXECUTABLES:
        stage, stage_basis = "fit", "is_fit_true_and_registered_fit_executable"
    elif explicit_stage:
        stage, stage_basis = str(explicit_stage), "explicit_spec_field"
    else:
        stage, stage_basis = "unclassified", "no_explicit_stage_or_recognized_job_id_tokens"

    if stage in {"graph", "source_search", "source_truth"}:
        ownership = "shared_stage"
    elif stage in {"manager_review", "diagnostics", "reporting"}:
        ownership = "campaign_support"
    elif stage == "fit" and method:
        ownership = "method_attributed"
    elif method and stage not in {"unclassified", "fit"}:
        ownership = "method_attributed"
    else:
        ownership = "unattributed"
    return {"stage": stage, "stage_basis": stage_basis, "method": method,
            "method_basis": method_basis, "ownership": ownership,
            "is_fit": spec.get("is_fit") is True, "executable": argv_name,
            "module": module}


def _read_json_once(path, snapshot_dir):
    """Read bytes once; persist those exact bytes and report read-race evidence."""
    path = Path(path).resolve()
    if not path.is_file():
        return None, None
    before = path.stat()
    captured = datetime.now(timezone.utc).isoformat()
    raw = path.read_bytes()
    after = path.stat()
    digest = sha256_bytes(raw)
    snapshot_dir.mkdir(parents=True, exist_ok=True)
    snapshot_path = snapshot_dir / f"{digest}.json"
    if snapshot_path.exists():
        if snapshot_path.read_bytes() != raw:
            raise RuntimeError(f"content-address collision at {snapshot_path}")
    else:
        with snapshot_path.open("xb") as f:
            f.write(raw)
    stable = (before.st_dev, before.st_ino, before.st_size, before.st_mtime_ns) == (
        after.st_dev, after.st_ino, after.st_size, after.st_mtime_ns)
    parsed = json.loads(raw)
    record = {"path": str(path), "sha256": digest,
              "snapshot_path": str(snapshot_path.resolve()),
              "captured_utc": captured, "size_bytes": len(raw),
              "stable_during_read": stable,
              "read_semantics": "captured byte stream is authoritative; pre/post stat mismatch flags concurrent mutation"}
    return parsed, record


def _walk_files(root):
    """Yield regular file paths without following directory or file symlinks."""
    root = Path(root)
    for current, dirs, files in os.walk(root, followlinks=False):
        dirs[:] = sorted(d for d in dirs if not (Path(current) / d).is_symlink())
        for name in sorted(files):
            p = Path(current) / name
            try:
                mode = p.lstat().st_mode
            except FileNotFoundError:
                continue
            if stat.S_ISREG(mode):
                yield p


def _storage(paths):
    path_rows = []
    inode_rows = {}
    for p in paths:
        try:
            s = p.stat(follow_symlinks=False)
        except FileNotFoundError:
            continue
        row = {"path": str(p), "apparent_bytes": s.st_size,
               "allocated_bytes": getattr(s, "st_blocks", 0) * 512,
               "device": s.st_dev, "inode": s.st_ino}
        path_rows.append(row)
        key = (s.st_dev, s.st_ino)
        prev = inode_rows.get(key)
        if prev is None:
            inode_rows[key] = {"apparent_bytes": s.st_size,
                               "allocated_bytes": getattr(s, "st_blocks", 0) * 512,
                               "paths": [str(p)]}
        else:
            prev["paths"].append(str(p))
    return {
        "path_count": len(path_rows),
        "path_apparent_bytes": sum(x["apparent_bytes"] for x in path_rows),
        "path_allocated_bytes": sum(x["allocated_bytes"] for x in path_rows),
        "unique_inode_count": len(inode_rows),
        "unique_inode_apparent_bytes": sum(x["apparent_bytes"] for x in inode_rows.values()),
        "unique_inode_allocated_bytes": sum(x["allocated_bytes"] for x in inode_rows.values()),
        "hardlink_path_groups": [sorted(x["paths"]) for x in inode_rows.values() if len(x["paths"]) > 1],
        "symlink_policy": "do not follow symlink files or directories",
        "hardlink_policy": "path totals count each path; unique-inode totals count physical inode once",
    }


def _walk_expected_outputs(paths):
    found, missing = {}, []
    for value in paths:
        path = Path(value)
        if not path.exists() and not path.is_symlink():
            missing.append(str(path.resolve())); continue
        if path.is_symlink():
            continue
        candidates = list(_walk_files(path)) if path.is_dir() else [path]
        for candidate in candidates:
            try:
                s = candidate.stat(follow_symlinks=False)
            except FileNotFoundError:
                continue
            if not stat.S_ISREG(candidate.lstat().st_mode):
                continue
            key = (s.st_dev, s.st_ino)
            if key in found:
                continue
            found[key] = {"path": str(candidate.resolve()), "apparent_bytes": s.st_size,
                          "allocated_bytes": getattr(s, "st_blocks", 0) * 512}
    return list(found.values()), missing


def _sum_known(rows, key):
    vals = [x["measured"].get(key) for x in rows if x["measured"].get(key) is not None]
    return sum(vals) if vals else None


def build_ledger(jobs_root, output, cutoff_utc=None, campaign_root=None):
    jobs_root, output = Path(jobs_root).resolve(), Path(output).resolve()
    campaign_root = Path(campaign_root).resolve() if campaign_root else jobs_root.parent
    if output.exists():
        raise FileExistsError(output)
    cutoff = _dt(cutoff_utc) if cutoff_utc else datetime.now(timezone.utc)
    snapshot_dir = output.parent / f"{output.stem}.snapshots"
    entries, captured_inputs, file_sizes, missing_outputs = [], [], {}, []
    job_dirs = sorted(p for p in jobs_root.iterdir() if p.is_dir() and (p / "spec.json").is_file())
    ids = set()
    for directory in job_dirs:
        spec_path = directory / "spec.json"
        spec, spec_snapshot = _read_json_once(spec_path, snapshot_dir)
        captured_inputs.append(spec_snapshot)
        job_id = str(spec.get("id") or directory.name)
        if job_id in ids:
            raise ValueError(f"duplicate scheduler job ID: {job_id}")
        ids.add(job_id)
        receipt_path, state_path = directory / "receipt.json", directory / "state.json"
        receipt, receipt_snapshot = _read_json_once(receipt_path, snapshot_dir)
        state, state_snapshot = _read_json_once(state_path, snapshot_dir)
        if receipt_snapshot:
            captured_inputs.append(receipt_snapshot)
        if state_snapshot:
            captured_inputs.append(state_snapshot)

        started_s = (receipt or {}).get("started_utc") or (state or {}).get("started_utc")
        ended_s = (receipt or {}).get("ended_utc")
        started, ended = _dt(started_s), _dt(ended_s)
        if started and started > cutoff:
            continue
        # Receipts completed after a historical cutoff describe a job still in
        # flight at that cutoff, not completed work at the cutoff.
        crossing = bool(started and ended and ended > cutoff)
        status = "running_at_cutoff" if crossing else (
            (receipt or {}).get("status") or (state or {}).get("status") or "staged_or_unknown")
        resource = receipt or {}
        completed_at_cutoff = bool(receipt and ended and ended <= cutoff)
        if completed_at_cutoff:
            wall = resource.get("wall_seconds")
            cpu = resource.get("cpu_seconds")
            gpu_stage = resource.get("gpu_stage_seconds")
            wall = float(wall) if wall is not None else None
            cpu = float(cpu) if cpu is not None else None
            gpu_stage = float(gpu_stage) if gpu_stage is not None else None
        elif started:
            elapsed = max(0.0, (cutoff - started).total_seconds())
            # This is a cutoff-derived elapsed duration, not a completed
            # scheduler measurement. Keep it separate from measured totals.
            wall = cpu = gpu_stage = None
        else:
            elapsed = None
            wall = cpu = gpu_stage = None
        threads = int(spec.get("threads") or 0)
        live_elapsed = (state or {}).get("elapsed_seconds")
        outputs, missing = ({}, [])
        if not crossing:
            outputs, missing = _walk_expected_outputs(spec.get("expected_outputs", []))
        file_sizes.update({x["path"]: x for x in outputs}); missing_outputs.extend(missing)
        attr = classify(job_id, spec)
        ended_for_cutoff = ended_s if completed_at_cutoff else None
        entries.append({
            "job_id": job_id, "job_directory": str(directory), "status_at_cutoff": status,
            "started_utc": started_s, "ended_utc_at_cutoff": ended_for_cutoff,
            "elapsed_to_cutoff_seconds": elapsed if not completed_at_cutoff else None,
            "spec_snapshot": spec_snapshot, "receipt_snapshot": receipt_snapshot,
            "state_snapshot": state_snapshot, "classification": attr,
            "measured": {"wall_seconds": wall, "cpu_seconds": cpu,
                         "gpu_stage_seconds": gpu_stage,
                         "reserved_thread_seconds": threads * wall if wall is not None else None,
                         "threads_reserved": threads,
                         "memory_gib_reserved": spec.get("memory_gib"),
                         "peak_sampled_rss_bytes": resource.get("peak_sampled_rss_bytes") if completed_at_cutoff else None,
                         "peak_sampled_vram_bytes": resource.get("peak_sampled_vram_bytes") if completed_at_cutoff else None},
            "captured_live": {"state_status": (state or {}).get("status"),
                              "elapsed_seconds": float(live_elapsed) if live_elapsed is not None else None,
                              "captured_utc": state_snapshot["captured_utc"] if state_snapshot else None},
            "expected_outputs": [str(Path(x).resolve()) for x in spec.get("expected_outputs", [])],
        })

    def sums(rows):
        return {key: _sum_known(rows, key) for key in
                ("wall_seconds", "cpu_seconds", "gpu_stage_seconds", "reserved_thread_seconds")}
    by_stage, by_method = {}, {}
    for entry in entries:
        attr = entry["classification"]
        by_stage.setdefault(attr["stage"], []).append(entry)
        if attr["ownership"] == "method_attributed":
            by_method.setdefault(attr["method"], {}).setdefault(attr["stage"], []).append(entry)
    live_entries = [x for x in entries if x["status_at_cutoff"] in {"running", "running_at_cutoff"}]
    completed_entries = [x for x in entries if x["status_at_cutoff"] == "complete"]
    expected_records = list(file_sizes.values())
    storage_files = list(_walk_files(campaign_root)) if campaign_root.exists() else []
    ledger = {
        "schema": "benchmark-campaign-cost-ledger-v2",
        "captured_utc": datetime.now(timezone.utc).isoformat(),
        "snapshot_cutoff_utc": cutoff.isoformat(),
        "snapshot_rule": "Jobs started after cutoff are excluded. A receipt ending after cutoff is represented as running_at_cutoff with elapsed cutoff-start and unknown CPU/GPU, even if currently complete. Live state is separately captured as a content-addressed snapshot.",
        "capture_semantics": {"json_read": "each spec/receipt/state file is read once into bytes; the exact bytes are saved under SHA256 before parsing",
                              "capture_race": "pre/post stat mismatch sets stable_during_read=false; captured byte stream remains authoritative",
                              "timestamps": "captured_utc is recorded for each file; live elapsed is an observational state value at that capture time"},
        "jobs_root": str(jobs_root), "campaign_root": str(campaign_root),
        "captured_input_snapshots": captured_inputs,
        "inventory": entries,
        "totals": {"unique_jobs": len(entries), "by_status": {
            status: sum(x["status_at_cutoff"] == status for x in entries)
            for status in sorted({x["status_at_cutoff"] for x in entries})},
            "completed_receipt_measurements": sums(completed_entries),
            "elapsed_to_cutoff_seconds_unfinished": sum(x["elapsed_to_cutoff_seconds"] or 0 for x in entries),
            "live_elapsed_observed_seconds": sum(x["captured_live"]["elapsed_seconds"] or 0 for x in live_entries),
            "live_elapsed_job_count": sum(x["captured_live"]["elapsed_seconds"] is not None for x in live_entries)},
        "shared_and_support_stages": {stage: {"job_count": len(rows), **sums(rows)}
            for stage, rows in sorted(by_stage.items()) if stage in
            {"graph", "source_search", "source_truth", "manager_review", "diagnostics", "reporting", "unclassified"}},
        "method_attributed_stages": {method: {stage: {"job_count": len(rows), **sums(rows)}
            for stage, rows in sorted(stages.items())}
            for method, stages in sorted(by_method.items())},
        "unattributed_jobs": [x["job_id"] for x in entries if x["classification"]["ownership"] == "unattributed"],
        "output_storage": {"unique_expected_output_files": len(expected_records),
            "apparent_bytes": sum(x["apparent_bytes"] for x in expected_records),
            "allocated_bytes": sum(x["allocated_bytes"] for x in expected_records),
            "missing_expected_output_paths": sorted(set(missing_outputs)),
            "measurement": "limited to existing expected-output paths; directory outputs are walked, deduplicated by resolved path"},
        "campaign_storage": _storage(storage_files),
        "measurement_limits": {"cpu_seconds": "null when scheduler provided no completed receipt measurement; never inferred from wall time",
            "gpu_stage_seconds": "null for unfinished/cutoff-crossing work; completed receipt field is scheduler-measured GPU stage, not total GPU occupancy",
            "live_elapsed": "state elapsed captured separately and must not be added to completed totals",
            "peak_memory": "scheduler sampled peak only, not guaranteed instantaneous peak",
            "reserved_thread_seconds": "threads in job spec times known wall; reservation estimate, not measured CPU use",
            "method_attribution": "explicit method or unique token in job ID; stage basis separately records spec/argv/job evidence"},
        "implementation": {"path": str(Path(__file__).resolve()), "sha256": sha256(__file__)},
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x") as f:
        json.dump(ledger, f, indent=2, sort_keys=True); f.write("\n")
    ledger["output_sha256"] = sha256(output)
    return ledger


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--jobs-root", required=True)
    p.add_argument("--campaign-root")
    p.add_argument("--out", required=True)
    p.add_argument("--cutoff-utc")
    args = p.parse_args()
    result = build_ledger(args.jobs_root, args.out, args.cutoff_utc, args.campaign_root)
    print(json.dumps({"output": result["output_sha256"], "jobs": result["totals"]["unique_jobs"],
                      "totals": result["totals"], "campaign_storage": result["campaign_storage"]}, indent=2))


if __name__ == "__main__":
    main()
