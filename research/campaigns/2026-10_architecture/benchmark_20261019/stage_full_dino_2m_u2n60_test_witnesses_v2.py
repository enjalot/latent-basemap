"""Stage Full-DINO 2M U2-n60 sealed scalar witnesses from published score jobs."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

ROOT = Path("/data2/latent-basemap-research/benchmark-20261019")
PUBLICATION = ROOT / "test-gates/monet-dino-full-rowwise2m-U2-n60-score-publication-continuation-v1/publication.json"
OUT = ROOT / "reports/score-reviews/monet-dino-full-rowwise2m-U2-n60-sealed-witnesses-v2"
JOB_DIR = ROOT / "jobs/specs/monet-dino-full-rowwise2m-U2-n60-sealed-witnesses-v2"


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def flag(argv: list[str], name: str) -> str:
    return argv[argv.index(name) + 1]


def main() -> None:
    publication = json.loads(PUBLICATION.read_text())
    assert publication["status"] == "published" and publication["test_scores_computed"] is False
    impl = Path("/home/enjalot/code/latent-basemap/experiments/benchmark_20261019/exact_map_rank_witness.py")
    impl_sha = sha(impl)
    assert impl_sha == "61caf6f9376b80e48c8e68c9a839f43fd995ddc9b9ad3a84aaf1c0c8135a0d7c"
    entries = []
    for bound in publication["jobs"]:
        score_spec_path = Path(bound["path"])
        score_spec = json.loads(score_spec_path.read_text())
        assert sha(score_spec_path) == bound["sha256"]
        argv = score_spec["argv"]
        config = json.loads(flag(argv, "--config"))
        panel = config["reference_panel"]
        summary = Path(score_spec["expected_outputs"][0])
        out = OUT / f"{panel}.json"
        witness = {
            "schema": "benchmark-scheduled-job-v1",
            "id": f"monet-dino-full-rowwise2m-U2-n60-test-{panel}-scalar-witness-v2",
            "argv": [
                "/home/enjalot/code/latent-basemap/.venv/bin/python", "-m",
                "experiments.benchmark_20261019.exact_map_rank_witness",
                "--summary", str(summary),
                "--query-map", flag(argv, "--query-map"),
                "--reference-map", flag(argv, "--reference-map"),
                "--query-ids", flag(argv, "--query-ids"),
                "--reference-ids", flag(argv, "--reference-ids"),
                "--truth-dir", flag(argv, "--truth-dir"), "--out", str(out),
            ],
            "threads": 1, "memory_gib": 2.0, "seconds": 600, "disk_gib": 0.25,
            "gpu": False, "is_fit": False, "expected_outputs": [str(out)],
        }
        path = JOB_DIR / f"{witness['id']}.job.json"
        if path.exists() or out.exists():
            raise FileExistsError(path if path.exists() else out)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(witness, indent=2, sort_keys=True) + "\n")
        entries.append({
            "id": witness["id"], "spec_path": str(path), "spec_sha256": sha(path),
            "score_spec_path": str(score_spec_path), "score_spec_sha256": sha(score_spec_path),
            "score_job_id": score_spec["id"], "summary_path": str(summary),
            "query_role": flag(argv, "--query-source-role"), "reference_panel": panel,
            "output": str(out),
        })
    inventory = {
        "schema": "monet-dino-full-rowwise2m-U2-n60-sealed-scalar-witness-inventory-v2",
        "status": "staged-conditional-on-terminal-score-receipts", "dataset_id": "monet-dino-full",
        "method": "U2-n60", "training_rows": 2_000_000,
        "publication": {"path": str(PUBLICATION), "sha256": sha(PUBLICATION)},
        "witness_implementation": {"path": str(impl), "sha256": impl_sha}, "entries": entries,
    }
    ip = OUT / "inventory.json"
    if ip.exists():
        raise FileExistsError(ip)
    OUT.mkdir(parents=True, exist_ok=True)
    ip.write_text(json.dumps(inventory, indent=2, sort_keys=True) + "\n")
    print(ip)


if __name__ == "__main__":
    main()
