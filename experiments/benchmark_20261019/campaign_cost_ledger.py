"""Create a reproducible, unique-job resource ledger for a benchmark snapshot."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
from datetime import datetime, timezone
from pathlib import Path


METHOD_RE = re.compile(r"(?<![A-Za-z0-9])(?:N2|N3|U2-d|U2-n60|U3-d)(?![A-Za-z0-9])")


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(8 << 20), b""):
            h.update(block)
    return h.hexdigest()


def binding(path):
    p = Path(path).resolve()
    return {"path": str(p), "sha256": sha256(p)}


def classify(job_id, spec):
    explicit_stage = spec.get("campaign_stage") or spec.get("stage")
    method = spec.get("method")
    method_basis = "explicit_spec_field" if method else None
    if not method:
        matches = sorted(set(METHOD_RE.findall(job_id)))
        if len(matches) == 1:
            method, method_basis = matches[0], "unique_method_token_in_job_id"
        elif len(matches) > 1:
            method_basis = "ambiguous_method_tokens_in_job_id"
    if explicit_stage:
        stage, stage_basis = str(explicit_stage), "explicit_spec_field"
    else:
        tokens = set(job_id.lower().replace("_", "-").split("-"))
        if "source" in tokens and "search" in tokens:
            stage = "source_search"
        elif "graph" in tokens or "knn" in tokens:
            stage = "graph"
        elif "truth" in tokens:
            stage = "source_truth"
        elif "score" in tokens:
            stage = "score"
        elif "inference" in tokens or "insert" in tokens or "projection" in tokens:
            stage = "inference"
        elif "fit" in tokens or any(x in tokens for x in ("native", "parametric", "umap")):
            stage = "fit"
        elif "diagnostic" in tokens or "geometry" in tokens or "collapse" in tokens:
            stage = "diagnostics"
        elif "report" in tokens or "cohort" in tokens:
            stage = "reporting"
        elif "manager" in tokens or job_id.startswith("manager-"):
            stage = "manager_review"
        else:
            stage = "unclassified"
        stage_basis = "job_id_tokens" if stage != "unclassified" else "no_explicit_stage_or_recognized_job_id_tokens"
    if stage in {"graph", "source_search", "source_truth"}:
        ownership = "shared_stage"
    elif stage in {"manager_review", "diagnostics", "reporting"}:
        ownership = "campaign_support"
    elif method:
        ownership = "method_attributed"
    else:
        ownership = "unattributed"
    return {"stage": stage, "stage_basis": stage_basis, "method": method,
            "method_basis": method_basis, "ownership": ownership}


def _walk_expected_outputs(paths):
    found, missing = {}, []
    for value in paths:
        path = Path(value).resolve()
        if not path.exists():
            missing.append(str(path)); continue
        candidates = [path] if path.is_file() else []
        if path.is_dir():
            for root, dirs, files in os.walk(path):
                dirs.sort(); files.sort()
                candidates.extend(Path(root) / name for name in files)
        for file_path in candidates:
            p = file_path.resolve()
            if p in found or not p.is_file():
                continue
            st = p.stat()
            found[p] = {"path": str(p), "apparent_bytes": st.st_size,
                        "allocated_bytes": getattr(st, "st_blocks", 0) * 512}
    return found, missing


def build_ledger(jobs_root, output, cutoff_utc=None):
    jobs_root, output = Path(jobs_root).resolve(), Path(output).resolve()
    if output.exists():
        raise FileExistsError(output)
    cutoff = datetime.fromisoformat(cutoff_utc) if cutoff_utc else datetime.now(timezone.utc)
    if cutoff.tzinfo is None:
        raise ValueError("snapshot cutoff must include a timezone")
    entries, file_sizes, missing_outputs = [], {}, []
    job_dirs = sorted(p for p in jobs_root.iterdir() if p.is_dir() and (p / "spec.json").is_file())
    ids = set()
    for directory in job_dirs:
        spec_path = directory / "spec.json"
        spec = json.loads(spec_path.read_text())
        job_id = str(spec.get("id") or directory.name)
        if job_id in ids:
            raise ValueError(f"duplicate scheduler job ID: {job_id}")
        ids.add(job_id)
        receipt_path, state_path = directory / "receipt.json", directory / "state.json"
        receipt = json.loads(receipt_path.read_text()) if receipt_path.is_file() else None
        state = json.loads(state_path.read_text()) if state_path.is_file() else None
        started = (receipt or state or {}).get("started_utc")
        if started:
            started_time = datetime.fromisoformat(started)
            if started_time.tzinfo is None:
                raise ValueError(f"naive scheduler timestamp for {job_id}")
            if started_time > cutoff:
                continue
        status = (receipt or {}).get("status") or (state or {}).get("status") or "staged_or_unknown"
        resource = receipt or {}
        wall = float(resource.get("wall_seconds") or 0.0)
        cpu = float(resource.get("cpu_seconds") or 0.0)
        gpu_stage = float(resource.get("gpu_stage_seconds") or 0.0)
        threads = int(spec.get("threads") or 0)
        outputs, missing = _walk_expected_outputs(spec.get("expected_outputs", []))
        file_sizes.update(outputs); missing_outputs.extend(missing)
        attr = classify(job_id, spec)
        entries.append({
            "job_id": job_id, "job_directory": str(directory), "status_at_cutoff": status,
            "started_utc": started, "ended_utc": resource.get("ended_utc"),
            "spec": binding(spec_path), "receipt": binding(receipt_path) if receipt_path.is_file() else None,
            "live_state": binding(state_path) if state_path.is_file() else None,
            "classification": attr,
            "measured": {"wall_seconds": wall, "cpu_seconds": cpu,
                         "gpu_stage_seconds": gpu_stage,
                         "reserved_thread_seconds": threads * wall,
                         "threads_reserved": threads,
                         "memory_gib_reserved": spec.get("memory_gib"),
                         "peak_sampled_rss_bytes": resource.get("peak_sampled_rss_bytes"),
                         "peak_sampled_vram_bytes": resource.get("peak_sampled_vram_bytes")},
            "expected_outputs": [str(Path(x).resolve()) for x in spec.get("expected_outputs", [])],
        })
    # Totals sum each scheduler job once. Shared-stage work remains separate.
    def sums(selected):
        return {key: sum(x["measured"][key] for x in selected)
                for key in ("wall_seconds", "cpu_seconds", "gpu_stage_seconds", "reserved_thread_seconds")}
    by_stage = {}
    by_method = {}
    for entry in entries:
        attr = entry["classification"]
        by_stage.setdefault(attr["stage"], []).append(entry)
        if attr["ownership"] == "method_attributed":
            by_method.setdefault(attr["method"], {}).setdefault(attr["stage"], []).append(entry)
    output_records = list(file_sizes.values())
    ledger = {
        "schema": "benchmark-campaign-cost-ledger-v1",
        "captured_utc": datetime.now(timezone.utc).isoformat(),
        "snapshot_cutoff_utc": cutoff.isoformat(),
        "snapshot_rule": "One row per unique scheduler spec.json job ID present at cutoff; receipts and live states are bound separately; attempts, failures, and manager jobs are retained.",
        "jobs_root": str(jobs_root),
        "inventory": entries,
        "totals": {"unique_jobs": len(entries), "by_status": {
            status: sum(x["status_at_cutoff"] == status for x in entries)
            for status in sorted({x["status_at_cutoff"] for x in entries})},
            **sums(entries)},
        "shared_and_support_stages": {stage: {"job_count": len(rows), **sums(rows)}
            for stage, rows in sorted(by_stage.items()) if stage in
            {"graph", "source_search", "source_truth", "manager_review", "diagnostics", "reporting", "unclassified"}},
        "method_attributed_stages": {method: {stage: {"job_count": len(rows), **sums(rows)}
            for stage, rows in sorted(stages.items())}
            for method, stages in sorted(by_method.items())},
        "unattributed_jobs": [x["job_id"] for x in entries if x["classification"]["ownership"] == "unattributed"],
        "output_storage": {"unique_files": len(output_records),
            "apparent_bytes": sum(x["apparent_bytes"] for x in output_records),
            "allocated_bytes": sum(x["allocated_bytes"] for x in output_records),
            "missing_expected_output_paths": sorted(set(missing_outputs)),
            "measurement": "stat size and st_blocks*512 for unique existing expected-output files; directory outputs walked recursively; mmap source stores are not inferred from virtual size."},
        "measurement_limits": {
            "cpu_seconds": "scheduler receipt process CPU time; absent receipts report zero and remain staged/live in status",
            "gpu_stage_seconds": "scheduler-measured GPU stage only; does not replace wall time or fit-internal timing",
            "peak_memory": "scheduler sampled peak, not a guaranteed instantaneous peak",
            "reserved_thread_seconds": "threads in job spec multiplied by receipt wall time; reservation estimate, not measured CPU use",
            "method_attribution": "uses explicit spec method/stage fields when available, otherwise a unique known method token or stage token in job ID; basis is written per row",
        },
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
    p.add_argument("--out", required=True)
    p.add_argument("--cutoff-utc")
    args = p.parse_args()
    result = build_ledger(args.jobs_root, args.out, args.cutoff_utc)
    print(json.dumps({"output": result["output_sha256"], "jobs": result["totals"]["unique_jobs"],
                      "totals": result["totals"], "output_storage": result["output_storage"]}, indent=2))


if __name__ == "__main__":
    main()
