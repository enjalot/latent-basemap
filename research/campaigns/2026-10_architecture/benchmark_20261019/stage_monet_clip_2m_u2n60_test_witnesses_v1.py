"""Stage scalar witnesses for the admitted CLIP 2M U2-n60 sealed scores."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

ROOT = Path("/data2/latent-basemap-research/benchmark-20261019")
GATE = ROOT / "test-gates/monet-clip-rowwise2m-U2-n60-score-publication-continuation-v1/publication.json"
OUT = ROOT / "reports/score-reviews/monet-clip-rowwise2m-U2-n60-sealed-witnesses-v1"
JOB_DIR = ROOT / "jobs/specs/monet-clip-rowwise2m-U2-n60-sealed-witnesses-v1"


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def canonical_sha(value: object) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def flag(argv: list[str], name: str) -> str:
    return argv[argv.index(name) + 1]


def main() -> None:
    publication = json.loads(GATE.read_text())
    assert publication["status"] == "published" and publication["test_scores_computed"] is False
    witness_impl = Path("/home/enjalot/code/latent-basemap/experiments/benchmark_20261019/exact_map_rank_witness.py")
    witness_sha = sha(witness_impl)
    assert witness_sha == "61caf6f9376b80e48c8e68c9a839f43fd995ddc9b9ad3a84aaf1c0c8135a0d7c"
    entries = []
    for bound in publication["jobs"]:
        score_spec_path = Path(bound["path"])
        score_spec = json.loads(score_spec_path.read_text())
        assert sha(score_spec_path) == bound["sha256"]
        score_receipt = ROOT / "jobs" / score_spec["id"] / "receipt.json"
        score_receipt_json = json.loads(score_receipt.read_text())
        assert score_receipt_json["status"] == "complete" and score_receipt_json["returncode"] == 0
        assert score_receipt_json["spec_sha256"] == canonical_sha(score_spec)
        summary_path = Path(score_spec["expected_outputs"][0])
        assert summary_path.is_file()
        argv = score_spec["argv"]
        panel = json.loads(flag(argv, "--config"))["reference_panel"]
        out = OUT / f"{panel}.json"
        spec = {
            "schema": "benchmark-scheduled-job-v1",
            "id": f"monet-clip-rowwise2m-U2-n60-test-{panel}-scalar-witness-v1",
            "argv": [
                "/home/enjalot/code/latent-basemap/.venv/bin/python", "-m",
                "experiments.benchmark_20261019.exact_map_rank_witness",
                "--summary", str(summary_path),
                "--query-map", flag(argv, "--query-map"),
                "--reference-map", flag(argv, "--reference-map"),
                "--query-ids", flag(argv, "--query-ids"),
                "--reference-ids", flag(argv, "--reference-ids"),
                "--truth-dir", flag(argv, "--truth-dir"),
                "--out", str(out),
            ],
            "threads": 1, "memory_gib": 2.0, "seconds": 600, "disk_gib": 0.25,
            "gpu": False, "is_fit": False, "expected_outputs": [str(out)],
        }
        spec_path = JOB_DIR / f"{spec['id']}.job.json"
        if spec_path.exists() or out.exists():
            raise FileExistsError(spec_path if spec_path.exists() else out)
        spec_path.parent.mkdir(parents=True, exist_ok=True)
        spec_path.write_text(json.dumps(spec, indent=2, sort_keys=True) + "\n")
        entries.append({
            "id": spec["id"], "spec_path": str(spec_path), "spec_sha256": sha(spec_path),
            "score_spec_path": str(score_spec_path), "score_spec_sha256": sha(score_spec_path),
            "score_spec_canonical_sha256": canonical_sha(score_spec),
            "score_receipt_path": str(score_receipt), "score_receipt_sha256": sha(score_receipt),
            "summary_path": str(summary_path), "summary_sha256": sha(summary_path),
            "output": str(out), "query_role": flag(argv, "--query-source-role"),
            "reference_panel": panel,
        })
    inventory = {
        "schema": "monet-clip-rowwise2m-U2-n60-sealed-scalar-witness-inventory-v2",
        "status": "staged-and-guarded", "dataset_id": "monet-clip", "method": "U2-n60",
        "training_rows": 2_000_000, "publication": {"path": str(GATE), "sha256": sha(GATE)},
        "witness_implementation": {"path": str(witness_impl), "sha256": witness_sha},
        "entries": entries,
    }
    path = OUT / "inventory.json"
    if path.exists():
        raise FileExistsError(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(inventory, indent=2, sort_keys=True) + "\n")
    print(path)


if __name__ == "__main__":
    main()
