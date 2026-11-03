#!/usr/bin/env python3
"""Create a dataset-scoped view of an accepted shared manager audit.

This compatibility adapter copies only already-passed report records from a
root-reviewed, multi-dataset JSON. It never reads score arrays or recomputes
statistics. The output binds the complete parent review by absolute path and
SHA-256, plus the selected records' completion manifests by their original
path and SHA-256.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def bound(record: dict[str, Any], label: str) -> dict[str, Any]:
    path = Path(record["path"]).resolve()
    if not path.is_file() or sha(path) != record["sha256"]:
        raise ValueError(f"{label} path/SHA mismatch: {path}")
    return json.loads(path.read_text())


def slice_review(parent_path: Path, dataset: str, expected_records: int,
                 output_path: Path) -> dict[str, Any]:
    if output_path.exists():
        raise FileExistsError(output_path)
    parent_path = parent_path.resolve()
    parent_sha = sha(parent_path)
    parent = json.loads(parent_path.read_text())
    if parent.get("status") != "passed" or parent.get("failures"):
        raise ValueError("parent review is not a clean passed review")
    records = parent.get("reports")
    if not isinstance(records, list):
        raise ValueError("parent review does not contain a reports list")
    selected = [record for record in records if record.get("dataset") == dataset]
    if len(selected) != expected_records:
        raise ValueError(f"expected {expected_records} {dataset} report records, found {len(selected)}")
    seen = set()
    checked = []
    for record in selected:
        if record.get("status", "passed") != "passed":
            raise ValueError("selected report record is not passed")
        completion = record.get("completion")
        if not isinstance(completion, dict):
            raise ValueError("selected report record lacks a completion binding")
        key = (completion.get("path"), completion.get("sha256"))
        if key in seen:
            raise ValueError("duplicate selected completion")
        seen.add(key)
        completion_obj = bound(completion, "completion")
        if completion_obj.get("status") != "complete":
            raise ValueError("selected completion is not complete")
        if completion_obj.get("dataset_id") != dataset:
            raise ValueError("completion dataset differs from selected review dataset")
        checked.append({"path": completion["path"], "sha256": completion["sha256"]})
    if len(seen) != len(selected):
        raise ValueError("selected completion bindings are not unique")
    result = dict(parent)
    result["reports"] = selected
    result["dataset"] = dataset
    result["normalized_parent_review"] = {
        "path": str(parent_path), "sha256": parent_sha,
        "selected_report_records": len(selected),
        "selected_completions": checked,
    }
    result["normalization"] = {
        "schema": "dataset-scoped-exact-record-subset-v1",
        "method": "copy-only-exact-dataset-matching-records",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "statistics_recomputed": False,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("x") as stream:
        json.dump(result, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")
    return {"status": "complete", "dataset": dataset,
            "selected_report_records": len(selected),
            "output": {"path": str(output_path.resolve()), "sha256": sha(output_path)}}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parent", type=Path, required=True)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--expected-records", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(slice_review(args.parent, args.dataset,
                                  args.expected_records, args.output), sort_keys=True))


if __name__ == "__main__":
    main()
