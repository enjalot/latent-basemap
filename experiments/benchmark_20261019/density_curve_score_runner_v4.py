"""Scheduler entry point for the fixed-2M density curve scorer v4."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

from . import density_curve_score_v4

SCHEMA = "benchmark-density-curve-score-job-v1"


def _sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def run(spec_path: str | Path) -> dict[str, Any]:
    spec_path = Path(spec_path).resolve()
    spec = json.loads(spec_path.read_text())
    if spec.get("schema") != SCHEMA or spec.get("status") != "ready":
        raise ValueError("density score job spec has an invalid schema or status")
    required = {
        "id", "manifest_path", "role_audit_path", "review_bundle_path",
        "method_id", "training_rows", "query_role", "prefix_count",
        "truth_dir", "cohort_receipt_path", "cohort_labels_path", "output_dir",
        "expected_outputs", "bindings",
    }
    if not required.issubset(spec):
        raise ValueError(f"density score spec missing keys: {sorted(required - set(spec))}")
    outputs = [str(Path(spec["output_dir"]).resolve() / "summary.json")]
    if spec["expected_outputs"] != outputs:
        raise ValueError("expected_outputs must bind the score summary under output_dir")
    if Path(spec["output_dir"]).exists():
        raise FileExistsError(spec["output_dir"])
    for name, binding in spec["bindings"].items():
        path = Path(binding["path"]).resolve()
        if not path.is_file() or _sha(path) != binding["sha256"]:
            raise ValueError(f"density score input binding changed: {name}")
    result = density_curve_score_v4.score_density_curve_panel(
        manifest_path=spec["manifest_path"],
        role_audit_path=spec["role_audit_path"],
        review_bundle_path=spec["review_bundle_path"],
        method_id=spec["method_id"],
        training_rows=int(spec["training_rows"]),
        query_role=spec["query_role"],
        prefix_count=int(spec["prefix_count"]),
        truth_dir=spec["truth_dir"],
        cohort_receipt_path=spec["cohort_receipt_path"],
        cohort_labels_path=spec["cohort_labels_path"],
        output_dir=spec["output_dir"],
        test_gate_specs=None,
    )
    summary = Path(spec["output_dir"]).resolve() / "summary.json"
    if not summary.is_file():
        raise RuntimeError("density scorer returned without its registered summary")
    return {"id": spec["id"], "status": "complete", "summary": {
        "path": str(summary), "sha256": _sha(summary)},
        "score_identity_sha256": result["score_identity_sha256"]}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spec", required=True)
    args = parser.parse_args()
    print(json.dumps(run(args.spec), sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
