"""Stage the registered 1M-prefix OpenAlex N2 density score job.

This reads only frozen metadata, coordinates/IDs, truth metadata, and source
cohort labels; it does not access source embedding values or test outcomes.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

ROOT = Path("/data2/latent-basemap-research/benchmark-20261019")
PLAN = ROOT / "jobs/specs/openalex2m-N2-density-dev-score-plan-v1.json"
TRUTH_RECEIPT = ROOT / "truth-density-v1/openalex-denseon-N2-2m-dev/density_curve_truth_receipt.json"
TRUTH_DIR = ROOT / "truth-density-v1/openalex-denseon-N2-2m-dev/openalex-denseon/dev_queries__proj_4m_prefix_1000000"
JOB_SPEC = ROOT / "jobs/specs/openalex2m-N2-density-dev-field-proj_4m_prefix_1000000-score-v1.json"
SCHEDULER_SPEC = ROOT / "jobs/specs/openalex2m-N2-density-dev-field-proj_4m_prefix_1000000-score-v1.job.json"
STAGE_RECEIPT = ROOT / "reports/openalex2m-N2-density-dev-field-proj_4m_prefix_1000000-score-staging-v1.json"
TRUTH_EXEC_REVIEW = ROOT / "reports/openalex2m-density-truth-manager-execution-review-v2.json"
RUNNER = Path("/home/enjalot/code/latent-basemap/experiments/benchmark_20261019/density_curve_score_runner_v3.py")
SCORER = Path("/home/enjalot/code/latent-basemap/experiments/benchmark_20261019/density_curve_score_v3.py")


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(8 << 20), b""):
            h.update(block)
    return h.hexdigest()


def dump_new(path: Path, data: dict) -> None:
    if path.exists():
        raise FileExistsError(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n")


def main() -> None:
    for path in (PLAN, TRUTH_RECEIPT, TRUTH_EXEC_REVIEW, RUNNER, SCORER):
        if not path.is_file():
            raise FileNotFoundError(path)
    plan = json.loads(PLAN.read_text())
    plan_entry = next(x for x in plan["entries"] if x["prefix_count"] == 1_000_000)
    if (plan.get("schema") != "benchmark-density-curve-score-plan-v1"
            or plan_entry["method_id"] != "N2" or plan_entry["training_rows"] != 2_000_000
            or plan_entry["cohort_axis"] != "field"
            or plan_entry["reference_panel"] != "proj_4m_prefix_1000000"):
        raise ValueError("the selected plan entry differs from frozen N2 1M density recipe")
    accepted_bundle_path = Path(plan_entry["accepted_score_input_bundle"]["path"])
    accepted_bundle_sha = plan_entry["accepted_score_input_bundle"]["sha256"]
    if sha(accepted_bundle_path) != accepted_bundle_sha:
        raise ValueError("accepted coordinate/input bundle SHA changed")
    bundle = json.loads(accepted_bundle_path.read_text())
    if (bundle.get("status") != "passed" or bundle.get("failures")
            or bundle.get("method_id") != "N2" or bundle.get("training_rows") != 2_000_000
            or bundle.get("dataset_id") != "openalex-denseon"):
        raise ValueError("score input bundle is not an accepted exact OpenAlex N2 2M bundle")
    truth_receipt = json.loads(TRUTH_RECEIPT.read_text())
    truth_exec_review = json.loads(TRUTH_EXEC_REVIEW.read_text())
    if (truth_exec_review.get("status") != "passed" or truth_exec_review.get("failures")
            or truth_receipt.get("status") not in {"complete", "passed"}):
        raise ValueError("density truth execution is not independently accepted")
    metadata_path = TRUTH_DIR / "truth.json"
    metadata = json.loads(metadata_path.read_text())
    if (metadata.get("schema") != "benchmark-density-curve-truth-v1"
            or metadata.get("dataset_id") != "openalex-denseon"
            or metadata.get("manifest_id") != bundle["manifest_id"]
            or metadata.get("manifest_file_sha256") != bundle["manifest"]["sha256"]
            or metadata.get("query_role") != "dev_queries"
            or metadata.get("reference_role") != "proj_4m"
            or metadata.get("reference_panel") != "proj_4m_prefix_1000000"
            or metadata.get("reference_prefix_rows") != 1_000_000
            or metadata.get("fixed_model_training_rows") != 2_000_000
            or metadata.get("test_embeddings_opened") is not False
            or metadata.get("test_query_vectors_opened") is not False):
        raise ValueError("truth panel metadata does not match exact non-test density cell")
    for name, digest in metadata["files_sha256"].items():
        if sha(TRUTH_DIR / name) != digest:
            raise ValueError(f"density truth array changed: {name}")
    role_audit = Path(plan_entry["role_audit"]["path"])
    cohort_receipt = Path(plan_entry["cohort_receipt"]["path"])
    labels = Path(plan_entry["cohort_labels"]["path"])
    fit_review = Path(plan_entry["fit_review"]["path"])
    coordinate_review = Path(plan_entry["coordinate_review"]["path"])
    manifest = Path(plan_entry["manifest"]["path"])
    fit_receipt = Path(plan_entry["fit_receipt"]["path"])
    coords = plan_entry["coordinates"]
    query_ids = Path(plan_entry["query_ids"]["path"])
    projection_ids = Path(plan_entry["projection_ids"]["path"])
    fit_binding = fit_receipt.parent / "fit_binding.json"
    fit = json.loads(fit_receipt.read_text())
    fit_spec = Path(fit_review and json.loads(fit_review.read_text())["fit_spec"]["path"])
    plan_hash_files = [role_audit, cohort_receipt, labels, fit_review, coordinate_review,
                       manifest, fit_receipt, fit_binding, fit_spec, query_ids, projection_ids,
                       Path(coords["dev_queries"]["path"]), Path(coords["proj_4m"]["path"]),
                       TRUTH_RECEIPT, metadata_path]
    for key in ("model_path", "checkpoint_path"):
        value = fit.get(key)
        if value:
            plan_hash_files.append(Path(value))
    bindings = {p.name if p.name not in {"receipt.json", "manifest.json"} else f"{p.parent.name}_{p.name}":
                {"path": str(p.resolve()), "sha256": sha(p.resolve())} for p in plan_hash_files}
    for name in metadata["files_sha256"]:
        p = TRUTH_DIR / name
        bindings[f"truth_{name}"] = {"path": str(p.resolve()), "sha256": sha(p.resolve())}
    bindings["accepted_input_bundle"] = {"path": str(accepted_bundle_path.resolve()), "sha256": sha(accepted_bundle_path.resolve())}
    bindings["truth_execution_review"] = {"path": str(TRUTH_EXEC_REVIEW.resolve()), "sha256": sha(TRUTH_EXEC_REVIEW.resolve())}
    output_dir = Path(plan_entry["output_dir"])
    if output_dir.exists():
        raise FileExistsError(f"density score output must be fresh: {output_dir}")
    spec = {
        "schema": "benchmark-density-curve-score-job-v1", "status": "ready",
        "id": "openalex-denseon-N2-2m-dev-field-proj_4m_prefix_1000000-score-v1",
        "manifest_path": str(manifest.resolve()), "role_audit_path": str(role_audit.resolve()),
        "review_bundle_path": str(accepted_bundle_path.resolve()), "method_id": "N2",
        "training_rows": 2_000_000, "query_role": "dev_queries", "prefix_count": 1_000_000,
        "truth_dir": str(TRUTH_DIR.resolve()), "cohort_receipt_path": str(cohort_receipt.resolve()),
        "cohort_labels_path": str(labels.resolve()), "cohort_axis": "field",
        "output_dir": str(output_dir.resolve()), "expected_outputs": [str((output_dir / "summary.json").resolve())],
        "bindings": bindings,
        "registered_recipe": {"reference_role": "proj_4m", "prefix_count": 1_000_000,
                               "order": "first N rows in frozen proj_4m role order", "metric": metadata["metric"],
                               "arithmetic": metadata["distance_arithmetic"], "tie_policy": metadata["tie_policy"]},
    }
    dump_new(JOB_SPEC, spec)
    scheduler = {"id": "openalex2m-N2-density-dev-field-proj_4m_prefix_1000000-score-v1",
        "argv": ["/home/enjalot/code/latent-basemap/.venv/bin/python", "-m", "experiments.benchmark_20261019.density_curve_score_runner_v3", "--spec", str(JOB_SPEC)],
        "threads": 1, "memory_gib": 2, "disk_gib": 0.25, "seconds": 1800, "gpu": False,
        "is_fit": False, "expected_outputs": spec["expected_outputs"]}
    dump_new(SCHEDULER_SPEC, scheduler)
    stage = {"schema": "benchmark-density-score-staging-receipt-v1", "status": "staged_pending_manager_admission",
        "plan": {"path": str(PLAN), "sha256": sha(PLAN)}, "truth_receipt": {"path": str(TRUTH_RECEIPT), "sha256": sha(TRUTH_RECEIPT)},
        "truth_execution_review": {"path": str(TRUTH_EXEC_REVIEW), "sha256": sha(TRUTH_EXEC_REVIEW)},
        "runner": {"path": str(RUNNER), "sha256": sha(RUNNER)}, "scorer": {"path": str(SCORER), "sha256": sha(SCORER)},
        "job_spec": {"path": str(JOB_SPEC), "sha256": sha(JOB_SPEC)}, "scheduler_spec": {"path": str(SCHEDULER_SPEC), "sha256": sha(SCHEDULER_SPEC)},
        "output": spec["expected_outputs"][0], "bindings": bindings}
    dump_new(STAGE_RECEIPT, stage)
    print(json.dumps({"job_spec": str(JOB_SPEC), "job_spec_sha256": sha(JOB_SPEC),
        "scheduler_spec": str(SCHEDULER_SPEC), "scheduler_spec_sha256": sha(SCHEDULER_SPEC),
        "stage_receipt": str(STAGE_RECEIPT), "stage_receipt_sha256": sha(STAGE_RECEIPT)}, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
