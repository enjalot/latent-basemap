"""Convert admitted public score/witness inventories into strict dependency guards.

The public inventories predate the normalized sealed-witness schema. This
adapter performs no scoring and delegates the exact score receipt, summary,
witness spec, and absent-output checks to guard_scalar_witness_dependencies_v1.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from experiments.benchmark_20261019.guard_scalar_witness_dependencies_v1 import guard


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(8 << 20), b""):
            h.update(block)
    return h.hexdigest()


def run(score_inventory: Path, witness_inventory: Path, score_id: str,
        campaign_root: Path, output: Path) -> dict:
    score_doc = json.loads(score_inventory.read_text())
    witness_doc = json.loads(witness_inventory.read_text())
    scores = [x for x in score_doc.get("entries", []) if x.get("id") == score_id]
    witnesses = [x for x in witness_doc.get("entries", []) if x.get("score_job_id") == score_id]
    if len(scores) != 1 or len(witnesses) != 1:
        raise ValueError(f"expected one score and witness entry for {score_id}")
    score, witness = scores[0], witnesses[0]
    score_spec = Path(score["spec_path"]).resolve()
    witness_spec = Path(witness["spec_path"]).resolve()
    summary = Path(score["output"]).resolve()
    witness_output = Path(witness["output"]).resolve()
    score_spec_doc = json.loads(score_spec.read_text())
    witness_spec_doc = json.loads(witness_spec.read_text())
    if sha(score_spec) != score["spec_sha256"] or score_spec_doc.get("id") != score_id:
        raise ValueError("score spec does not match its inventory binding")
    if sha(witness_spec) != witness["spec_sha256"] or witness_spec_doc.get("id") != witness["id"]:
        raise ValueError("witness spec does not match its inventory binding")
    if str(summary) not in score_spec_doc.get("expected_outputs", []):
        raise ValueError("summary path is not the score spec's expected output")
    if witness_spec_doc.get("expected_outputs") != [str(witness_output)]:
        raise ValueError("witness output path differs from its spec")
    normalized = output.with_suffix(".normalized-inventory.json")
    guard_output = output.with_suffix(".dependency-guard.json")
    if normalized.exists() or guard_output.exists() or output.exists():
        raise FileExistsError("guard output namespace already exists")
    normalized_doc = {
        "schema": "scalar-witness-dependency-inventory-v1",
        "witness_implementation": witness_doc["implementation"],
        "jobs": [{
            "score_spec": {"id": score_id, "path": str(score_spec), "sha256": sha(score_spec)},
            "score_summary": {"path": str(summary), "sha256": sha(summary)},
            "witness_spec": {"id": witness["id"], "path": str(witness_spec), "sha256": sha(witness_spec)},
            "witness_output": str(witness_output),
        }],
    }
    normalized.parent.mkdir(parents=True, exist_ok=True)
    normalized.write_text(json.dumps(normalized_doc, indent=2, sort_keys=True) + "\n")
    guard_report = guard(normalized, score_id, campaign_root, guard_output)
    result = {
        "schema": "public-scalar-witness-inventory-guard-v1",
        "status": "passed",
        "failures": [],
        "source_score_inventory": {"path": str(score_inventory.resolve()), "sha256": sha(score_inventory)},
        "source_witness_inventory": {"path": str(witness_inventory.resolve()), "sha256": sha(witness_inventory)},
        "normalized_guard_inventory": {"path": str(normalized.resolve()), "sha256": sha(normalized)},
        "strict_guard_report": {"path": str(guard_output.resolve()), "sha256": sha(guard_output), "status": guard_report["status"]},
        "score_id": score_id,
    }
    output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    return result


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--score-inventory", type=Path, required=True)
    p.add_argument("--witness-inventory", type=Path, required=True)
    p.add_argument("--score-id", required=True)
    p.add_argument("--campaign-root", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    print(json.dumps(run(a.score_inventory, a.witness_inventory, a.score_id, a.campaign_root, a.output), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
