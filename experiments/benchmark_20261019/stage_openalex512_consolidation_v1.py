"""Stage strict OA512 v2-witness consolidation after admitted witness runs."""
from __future__ import annotations

import datetime as dt
import hashlib
import json
from pathlib import Path

ROOT = Path("/data2/latent-basemap-research/benchmark-20261019")
REPO = Path("/home/enjalot/code/latent-basemap")
PLAN_PATH = ROOT / "jobs/specs/openalex512k-fresh-witness-v3/plan.json"
WITNESS_DIR = ROOT / "reports/score-reviews/openalex512k-fresh-witness-v3"
SPEC_DIR = ROOT / "jobs/specs/openalex512k-consolidation-v1"
OUTPUT_DIR = ROOT / "reports/method-comparison/openalex512k-consolidation-v3"
LEGACY_INVENTORY = ROOT / "reports/method-comparison/openalex512k-legacy-panel-consolidation-v1.json"
ADMISSION = ROOT / "reports/score-reviews/openalex512-fresh-witness-manager-admission-v1.json"
WITNESS_IMPL_SHA = "61caf6f9376b80e48c8e68c9a839f43fd995ddc9b9ad3a84aaf1c0c8135a0d7c"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(8 << 20), b""):
            h.update(block)
    return h.hexdigest()


def file_record(path: Path) -> dict:
    path = Path(path).resolve()
    if not path.is_file():
        raise FileNotFoundError(path)
    return {"path": str(path), "sha256": sha256(path), "bytes": path.stat().st_size}


def main() -> None:
    if SPEC_DIR.exists() or OUTPUT_DIR.exists():
        raise FileExistsError("refusing to overwrite staged OA512 consolidation artifacts")
    plan = json.loads(PLAN_PATH.read_text())
    if plan.get("status") != "prepared_for_manager_admission" or plan.get("job_count") != 12:
        raise ValueError("the admitted 12-panel witness plan is missing or changed")
    admission = json.loads(ADMISSION.read_text())
    if admission.get("status") != "admitted" or admission.get("failures"):
        raise ValueError("fresh witness plan does not have a passing manager admission")
    legacy = json.loads(LEGACY_INVENTORY.read_text())
    legacy_panels = {
        (p["method"], p["query_role"], p["legacy_reference_panel"]): p
        for p in legacy["panels"]
    }
    witness_entries = []
    for item in plan["jobs"]:
        spec_path = Path(item["job_spec"]["path"])
        spec = json.loads(spec_path.read_text())
        if file_record(spec_path)["sha256"] != item["job_spec"]["sha256"]:
            raise ValueError(f"witness spec changed: {spec_path}")
        job_receipt_path = ROOT / "jobs" / spec["id"] / "receipt.json"
        job_receipt = json.loads(job_receipt_path.read_text())
        spec_sha = hashlib.sha256(json.dumps(spec, sort_keys=True).encode()).hexdigest()
        if (job_receipt.get("status") != "complete" or job_receipt.get("returncode") != 0
                or job_receipt.get("spec_sha256") != spec_sha):
            raise ValueError(f"witness scheduler receipt is not complete and exact: {job_receipt_path}")
        output_path = Path(item["output"])
        if job_receipt.get("expected_outputs") != [str(output_path)]:
            raise ValueError(f"witness output path is not scheduler-bound: {job_receipt_path}")
        witness = json.loads(output_path.read_text())
        summary_path = Path(item["summary"]["path"])
        summary = json.loads(summary_path.read_text())
        witness_summary = witness.get("inputs", {}).get("score_summary", {})
        if (witness.get("status") != "passed"
                or witness.get("schema") != "benchmark-independent-map-rank-scalar-witness-v2"
                or witness.get("implementation", {}).get("sha256") != WITNESS_IMPL_SHA
                or witness.get("comparison_identity") != summary.get("comparison_identity")
                or witness_summary.get("path") != str(summary_path.resolve())
                or witness_summary.get("sha256") != sha256(summary_path)):
            raise ValueError(f"fresh scalar witness does not bind its accepted summary: {output_path}")
        if job_receipt.get("source_files_changed_during_job"):
            raise ValueError(f"source files changed during scalar witness job: {job_receipt_path}")
        witness_entries.append({
            "method": item["method"],
            "query_role": item["query_role"],
            "source_reference_panel": item["source_reference_panel"],
            "witness": file_record(output_path),
            "scheduler_receipt": file_record(job_receipt_path),
            "scheduler_spec": file_record(spec_path),
        })

    reused_n60 = []
    for key, panel in legacy_panels.items():
        if key[0] != "U2-n60":
            continue
        witnesses = [x for x in panel["passed_public_panel_reviews"]
                     if x.get("schema") == "benchmark-independent-map-rank-scalar-witness-v2"]
        if len(witnesses) != 1:
            raise ValueError(f"U2-n60 panel lacks one accepted schema-v2 witness: {key}")
        w = witnesses[0]
        path = Path(w["path"])
        if not path.is_file() or sha256(path) != w["sha256"]:
            raise ValueError(f"accepted U2-n60 witness changed: {path}")
        reused_n60.append({"method": key[0], "query_role": key[1],
                           "source_reference_panel": key[2], "witness": file_record(path)})
    if len(reused_n60) != 6:
        raise ValueError(f"expected six reusable U2-n60 witnesses, got {len(reused_n60)}")

    if len(witness_entries) != 12:
        raise ValueError("expected twelve fresh N2/U2-d witnesses")
    consolidator = REPO / "experiments/benchmark_20261019/consolidate_openalex_512k_panels_v3.py"
    job_id = "openalex512k-consolidation-v3"
    output_receipt = OUTPUT_DIR / "consolidation-receipt.json"
    score_bundle_spec = OUTPUT_DIR / "score-bundle-review-spec.json"
    argv = [
        str(REPO / ".venv/bin/python"), "-m",
        "experiments.benchmark_20261019.consolidate_openalex_512k_panels_v3",
        "--output-dir", str(OUTPUT_DIR),
    ]
    job_spec = {
        "id": job_id,
        "argv": argv,
        "threads": 1,
        "memory_gib": 1,
        "seconds": 600,
        "disk_gib": 0.1,
        "gpu": False,
        "is_fit": False,
        "expected_outputs": [str(output_receipt), str(score_bundle_spec)],
        "env": {},
    }
    SPEC_DIR.mkdir(parents=True)
    spec_path = SPEC_DIR / f"{job_id}.job.json"
    spec_path.write_text(json.dumps(job_spec, indent=2, sort_keys=True) + "\n")
    inventory = {
        "schema": "openalex512k-fresh-witness-execution-inventory-v1",
        "status": "complete_pending_consolidation_job_review",
        "created_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "witness_plan": file_record(PLAN_PATH),
        "witness_manager_admission": file_record(ADMISSION),
        "witness_implementation_sha256": WITNESS_IMPL_SHA,
        "fresh_witness_count": len(witness_entries),
        "reused_schema_v2_witness_count": len(reused_n60),
        "fresh_witnesses": witness_entries,
        "reused_u2_n60_witnesses": reused_n60,
        "public_only": True,
        "test_rows_or_vectors_opened": False,
        "embedding_source_vectors_read": False,
        "consolidator": file_record(consolidator),
        "unlaunched_consolidation_job": file_record(spec_path),
        "consolidation_output_dir": str(OUTPUT_DIR),
        "review_request_output": str(score_bundle_spec),
    }
    inventory_path = SPEC_DIR / "witness-execution-inventory.json"
    inventory_path.write_text(json.dumps(inventory, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"inventory": file_record(inventory_path),
                      "job_spec": file_record(spec_path),
                      "fresh_witnesses": len(witness_entries),
                      "reused_u2_n60_witnesses": len(reused_n60)}, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
