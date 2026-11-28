"""Bind completed Wiki2M U2-d scores and scalar witnesses for manager review."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

ROOT = Path("/data2/latent-basemap-research/benchmark-20261019")
REVIEW = ROOT / "reports/score-reviews"
SCORES = REVIEW / "minilm-wikipedia-en-rowwise2m-U2-d-public-score-job-inventory-v4.json"
WITNESSES = REVIEW / "minilm-wikipedia-en-rowwise2m-U2-d-public-witness-inventory-v4.json"


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(8 << 20), b""):
            h.update(block)
    return h.hexdigest()


def bind(path: Path) -> dict:
    path = Path(path).resolve()
    return {"path": str(path), "sha256": sha(path)}


def write_new(path: Path, value: dict) -> None:
    if path.exists():
        raise FileExistsError(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")


def main() -> None:
    score_inv = json.loads(SCORES.read_text())
    witness_inv = json.loads(WITNESSES.read_text())
    if len(score_inv["entries"]) != 6 or len(witness_inv["entries"]) != 6:
        raise ValueError("expected six score and six witness records")
    if score_inv["method"] != "U2-d" or witness_inv["method"] != "U2-d":
        raise ValueError("score/witness methods do not match U2-d")
    if score_inv["training_rows"] != 2_000_000 or witness_inv["training_rows"] != 2_000_000:
        raise ValueError("score/witness training size does not match 2M")

    witness_by_summary = {Path(e["score_summary"]).resolve(): e for e in witness_inv["entries"]}
    entries: list[dict] = []
    panels: list[dict] = []
    witness_implementations: set[str] = set()
    for score_rec in score_inv["entries"]:
        summary_path = Path(score_rec["output"]).resolve()
        witness_rec = witness_by_summary.get(summary_path)
        if witness_rec is None:
            raise ValueError(f"no scalar witness for {summary_path}")
        score_id = score_rec["id"]
        witness_id = witness_rec["id"]
        score_spec = Path(score_rec["spec_path"]).resolve()
        witness_spec = Path(witness_rec["spec_path"]).resolve()
        score_receipt = ROOT / "jobs" / score_id / "receipt.json"
        witness_receipt = ROOT / "jobs" / witness_id / "receipt.json"
        witness_output = Path(witness_rec["output"]).resolve()
        for path in (summary_path, score_spec, score_receipt, witness_spec,
                     witness_receipt, witness_output):
            if not path.is_file():
                raise FileNotFoundError(path)
        score_spec_json = json.loads(score_spec.read_text())
        witness_spec_json = json.loads(witness_spec.read_text())
        sr = json.loads(score_receipt.read_text())
        wr = json.loads(witness_receipt.read_text())
        summary = json.loads(summary_path.read_text())
        witness = json.loads(witness_output.read_text())
        if score_spec_json["id"] != score_id or witness_spec_json["id"] != witness_id:
            raise ValueError("inventory/spec job IDs disagree")
        if sha(score_spec) != score_rec["spec_sha256"] or sha(witness_spec) != witness_rec["spec_sha256"]:
            raise ValueError("inventory/spec SHA mismatch")
        if (sr.get("status") != "complete" or wr.get("status") != "complete" or
                sr.get("returncode") != 0 or wr.get("returncode") != 0):
            raise ValueError("score or witness scheduler receipt did not complete")
        if str(summary_path) not in sr.get("expected_outputs", []):
            raise ValueError("score receipt does not bind summary")
        if str(witness_output) not in wr.get("expected_outputs", []):
            raise ValueError("witness receipt does not bind output")
        if witness.get("status") != "passed" or witness.get("comparison_identity") != summary.get("comparison_identity"):
            raise ValueError("witness does not pass against saved score identity")
        impl = witness.get("implementation", {}).get("sha256")
        if not impl:
            raise ValueError("witness implementation digest missing")
        witness_implementations.add(impl)
        entry = {
            "query_role": score_rec["query_role"],
            "reference_panel": score_rec["reference_panel"],
            "score": {"id": score_id, "receipt_path": str(score_receipt),
                      "receipt_sha256": sha(score_receipt), "spec_path": str(score_spec),
                      "spec_sha256": sha(score_spec), "summary_path": str(summary_path),
                      "summary_sha256": sha(summary_path)},
            "witness": {"id": witness_id, "receipt_path": str(witness_receipt),
                        "receipt_sha256": sha(witness_receipt), "spec_path": str(witness_spec),
                        "spec_sha256": sha(witness_spec), "output_path": str(witness_output),
                        "output_sha256": sha(witness_output)},
        }
        entries.append(entry)
        panels.append({"summary": bind(summary_path), "witness": bind(witness_output)})

    if len(witness_implementations) != 1:
        raise ValueError("witness implementation changed across panels")

    stem = "minilm-wikipedia-en-rowwise2m-U2-d-dev-fitted"
    execution_path = REVIEW / f"{stem}-execution-inventory-v1.json"
    coordinate_path = REVIEW / f"{stem}-coordinate-review-v1.inputs.json"
    coordinate_output = REVIEW / f"{stem}-coordinate-review-v1.json"
    bundle_path = REVIEW / f"{stem}-bundle-review-v1.inputs.json"
    bundle_output = REVIEW / f"{stem}-bundle-review-v1.json"
    request_path = REVIEW / "minilm-wikipedia-en-rowwise2m-U2-d-public-score-execution-request-v1.json"
    outputs = (execution_path, coordinate_path, bundle_path, request_path)
    for path in outputs:
        if path.exists():
            raise FileExistsError(path)
    write_new(execution_path, {"schema": "manager-score-execution-inventory-v1",
                               "status": "complete", "dataset_id": "minilm-wikipedia-en",
                               "entries": entries})
    write_new(coordinate_path, {"output": str(coordinate_output), "panels": panels})
    bundle_panels = [
        {**panel, "arithmetic_output": str(REVIEW / f"{stem}-panel-{i}-arithmetic-v1.json")}
        for i, panel in enumerate(panels, 1)
    ]
    write_new(bundle_path, {"campaign_root": str(ROOT), "output": str(bundle_output),
                            "panels": bundle_panels,
                            "reviewed_witness_implementation_sha256": sorted(witness_implementations)})
    write_new(request_path, {"packets": [{"inventory": str(execution_path),
        "reviews": {"U2-d": {"coordinate": str(coordinate_output),
                                 "arithmetic": str(bundle_output)}}}]})
    print(json.dumps({"outputs": [bind(p) for p in outputs],
                      "witness_implementation_sha256": sorted(witness_implementations)}, indent=2))


if __name__ == "__main__":
    main()
