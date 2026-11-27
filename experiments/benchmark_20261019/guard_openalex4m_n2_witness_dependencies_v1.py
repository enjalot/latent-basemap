"""Metadata-only readiness guard for replacement OA4M scalar witnesses."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(8 << 20), b""):
            h.update(block)
    return h.hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--diff", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    args = ap.parse_args()
    diff = json.loads(args.diff.read_text())
    if diff.get("schema") != "openalex4m-N2-witness-replacement-diff-v2":
        raise ValueError("unexpected replacement diff schema")
    checked = []
    for item in diff["replacements"]:
        spec_path = Path(item["score_spec"]["path"])
        if sha(spec_path) != item["score_spec"]["sha256"]:
            raise ValueError(f"published score spec changed: {spec_path}")
        score_spec = json.loads(spec_path.read_text())
        job_id = item["score_spec"]["id"]
        if score_spec.get("id") != job_id:
            raise ValueError(f"score spec ID mismatch for {job_id}")
        scheduler_root = Path("/data2/latent-basemap-research/benchmark-20261019/jobs")
        receipt_path = scheduler_root / job_id / "receipt.json"
        materialized_spec = scheduler_root / job_id / "spec.json"
        if not receipt_path.is_file() or not materialized_spec.is_file():
            raise FileNotFoundError(f"scheduler execution artifacts missing for {job_id}")
        receipt = json.loads(receipt_path.read_text())
        if receipt.get("id") != job_id or receipt.get("status") != "complete" or receipt.get("returncode") != 0:
            raise ValueError(f"score job is not successful: {job_id}")
        if receipt.get("spec_sha256") != sha(materialized_spec):
            raise ValueError(f"scheduler materialized spec hash mismatch: {job_id}")
        if receipt.get("expected_outputs") != score_spec.get("expected_outputs"):
            raise ValueError(f"scheduler output declaration mismatch: {job_id}")
        summary_path = Path(item["score_summary"]["path"])
        if summary_path not in [Path(x) for x in receipt["expected_outputs"]] or not summary_path.is_file():
            raise ValueError(f"expected summary is not present for {job_id}")
        if sha(summary_path) != item["score_summary"]["sha256"]:
            raise ValueError(f"score summary changed after staging: {job_id}")
        witness_path = Path(item["replacement_spec"]["path"])
        if sha(witness_path) != item["replacement_spec"]["sha256"]:
            raise ValueError(f"replacement witness spec changed: {witness_path}")
        witness = json.loads(witness_path.read_text())
        witness_output = Path(item["expected_output"])
        if witness.get("id") != item["replacement_spec"]["id"] or witness_output.exists():
            raise ValueError(f"replacement witness ID/output invalid: {witness_path}")
        checked.append({
            "score_job_id": job_id,
            "score_spec": {"path": str(spec_path), "sha256": sha(spec_path)},
            "score_scheduler_receipt": {"path": str(receipt_path), "sha256": sha(receipt_path)},
            "score_materialized_spec": {"path": str(materialized_spec), "sha256": sha(materialized_spec)},
            "score_summary": {"path": str(summary_path), "sha256": sha(summary_path)},
            "witness_spec": item["replacement_spec"],
            "witness_output_absent": True,
        })
    report = {
        "schema": "openalex4m-N2-witness-dependency-guard-v1",
        "status": "passed",
        "diff": {"path": str(args.diff.resolve()), "sha256": sha(args.diff)},
        "checked": checked,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    if args.out.exists():
        raise FileExistsError(args.out)
    args.out.write_text(json.dumps(report, sort_keys=True, indent=2) + "\n")


if __name__ == "__main__":
    main()
