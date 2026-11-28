"""Guard exact sealed-test scalar witnesses on their bound score execution."""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            h.update(block)
    return h.hexdigest()


def canonical_spec_sha(spec: dict) -> str:
    return hashlib.sha256(json.dumps(spec, sort_keys=True).encode()).hexdigest()


def launch(inventory_path: Path, score_spec_id: str, campaign_root: Path) -> int:
    inventory = json.loads(inventory_path.read_text())
    jobs = inventory.get("jobs", [])
    matches = [item for item in jobs if item.get("score_spec", {}).get("id") == score_spec_id]
    if len(matches) != 1:
        raise ValueError(f"expected exactly one inventory entry for {score_spec_id}, got {len(matches)}")
    item = matches[0]
    score_binding = item["score_spec"]
    score_spec_path = Path(score_binding["path"])
    if sha(score_spec_path) != score_binding["sha256"]:
        raise ValueError("bound score spec bytes changed")
    score_spec = json.loads(score_spec_path.read_text())
    if score_spec.get("id") != score_spec_id:
        raise ValueError("bound score spec id mismatch")

    summary_path = Path(item["score_summary"]["path"])
    if str(summary_path) not in score_spec.get("expected_outputs", []):
        raise ValueError("summary is not an expected output of the exact score spec")
    score_receipt_path = campaign_root / "jobs" / score_spec_id / "receipt.json"
    if not score_receipt_path.is_file():
        raise FileNotFoundError(f"score scheduler receipt missing: {score_receipt_path}")
    score_receipt = json.loads(score_receipt_path.read_text())
    if (score_receipt.get("id") != score_spec_id or score_receipt.get("status") != "complete"
            or score_receipt.get("returncode") != 0
            or score_receipt.get("spec_sha256") != canonical_spec_sha(score_spec)):
        raise ValueError("score scheduler receipt is not complete for the exact bound score spec")
    if str(summary_path) not in score_receipt.get("expected_outputs", []):
        raise ValueError("score scheduler receipt does not attest the bound summary output")
    if not summary_path.is_file():
        raise FileNotFoundError(f"bound score summary missing: {summary_path}")
    actual_summary_sha = sha(summary_path)
    expected_summary_sha = item["score_summary"].get("sha256")
    if expected_summary_sha and actual_summary_sha != expected_summary_sha:
        raise ValueError("score summary digest differs from the inventory binding")

    witness = item["witness_spec"]
    witness_spec_path = Path(witness["path"])
    if sha(witness_spec_path) != witness["sha256"]:
        raise ValueError("bound witness spec bytes changed")
    witness_spec = json.loads(witness_spec_path.read_text())
    if witness_spec.get("id") != witness.get("id"):
        raise ValueError("bound witness spec id mismatch")
    witness_output = Path(item["witness_output"])
    if witness_output.exists():
        raise FileExistsError(f"witness output already exists: {witness_output}")
    witness_receipt = campaign_root / "jobs" / witness["id"] / "receipt.json"
    if witness_receipt.exists():
        raise FileExistsError(f"witness scheduler receipt already exists: {witness_receipt}")

    print(json.dumps({
        "status": "dependency_guard_passed",
        "score_spec": {"path": str(score_spec_path), "sha256": sha(score_spec_path), "id": score_spec_id},
        "score_receipt": {"path": str(score_receipt_path), "sha256": sha(score_receipt_path)},
        "summary": {"path": str(summary_path), "sha256": actual_summary_sha},
        "witness_spec": {"path": str(witness_spec_path), "sha256": sha(witness_spec_path), "id": witness["id"]},
    }, sort_keys=True), flush=True)
    proc = subprocess.run([
        sys.executable, "-m", "experiments.benchmark_20261019.scheduler",
        "--root", str(campaign_root), "--spec", str(witness_spec_path),
    ], check=False)
    return proc.returncode


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--inventory", required=True)
    parser.add_argument("--score-spec-id", required=True)
    parser.add_argument("--root", required=True)
    args = parser.parse_args()
    raise SystemExit(launch(Path(args.inventory), args.score_spec_id, Path(args.root)))


if __name__ == "__main__":
    main()
