"""Stage write-once 2M test pooled-report inputs for FineWeb and Wiki.

This is metadata/report-input preparation only. It reads accepted score
summaries and frozen cohort receipts, but it does not open score arrays,
embeddings, coordinates, or execute either report.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

ROOT = Path("/data2/latent-basemap-research/benchmark-20261019")
HERE = Path(__file__).resolve().parent
PANELS = ["ref_train_2m", "ref_heldout_1000000", "train_union_proj_3x_2m"]
METHODS = ["N2", "U2-d", "U2-n60"]
COMMON_CODE = [HERE / "test_report_v2.py", HERE / "report.py", HERE / "metrics.py"]


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(8 << 20), b""):
            h.update(block)
    return h.hexdigest()


def bind(path: Path) -> dict[str, str]:
    path = path.resolve()
    return {"path": str(path), "sha256": sha(path)}


def write_once(path: Path, value: object) -> None:
    if path.exists():
        raise FileExistsError(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x") as f:
        json.dump(value, f, indent=2, sort_keys=True)
        f.write("\n")


def role_path(manifest_path: Path, value: str) -> Path:
    path = Path(value)
    return (path if path.is_absolute() else manifest_path.parent / path).resolve()


DATASETS = {
    "jina-fineweb-en": {
        "manifest": "datasets/jina-fineweb-en/roles-rowwise-v2/manifest.json",
        "audit": "reports/fineweb-rowwise-role-independent-audit-v1.json",
        "cohort": "datasets/jina-fineweb-en/cohorts-rowwise-v2/cohort-receipt.json",
        "reviews": {
            "N2": "reports/score-reviews/fineweb2m-N2-sealed-review-v1/N2-test-manager-execution-review.json",
            "U2-d": "reports/score-reviews/larger-sealed-method-reviews-v4/jina-fineweb-en-2000000-U2-d-test-manager-execution-review.json",
            "U2-n60": "reports/score-reviews/larger-sealed-method-reviews-v4/jina-fineweb-en-2000000-U2-n60-test-manager-execution-review.json",
        },
        "axes": {"source register": "source_register"},
        "cohort_sha256": "fa4ce3dd92414bca0d4f872f709ce4e11aba0923ca73d516ca333487f7b9ad56",
    },
    "minilm-wikipedia-en": {
        "manifest": "datasets/minilm-wikipedia-en/roles-rowwise-partial-v1/manifest.json",
        "audit": "reports/wiki-rowwise-partial-role-independent-audit-v1.json",
        "cohort": "datasets/minilm-wikipedia-en/cohorts-rowwise-partial-v1/cohort-receipt.json",
        "reviews": {
            "N2": "reports/score-reviews/larger-sealed-method-reviews-v2/minilm-wikipedia-en-2000000-N2-test-manager-execution-review.json",
            "U2-d": "reports/score-reviews/larger-sealed-method-reviews-v4/minilm-wikipedia-en-2000000-U2-d-test-manager-execution-review.json",
            "U2-n60": "reports/score-reviews/larger-sealed-method-reviews-v4/minilm-wikipedia-en-2000000-U2-n60-test-manager-execution-review.json",
        },
        "axes": {"source register": "source_register"},
        "cohort_sha256": "6aedf19844926e1c25701d15ebdb59abd7fca01d7af650c7d21cfc86285396ce",
    },
}


def stage(dataset_id: str, config: dict[str, object]) -> dict[str, object]:
    manifest_path = ROOT / str(config["manifest"])
    audit_path = ROOT / str(config["audit"])
    cohort_path = ROOT / str(config["cohort"])
    freeze_path = ROOT / "registrations/evaluation-freeze-v1.json"
    registration_path = ROOT / "registrations/reporting-v1.json"
    manifest = json.loads(manifest_path.read_text())
    audit = json.loads(audit_path.read_text())
    cohort = json.loads(cohort_path.read_text())
    if manifest.get("dataset_id") != dataset_id:
        raise ValueError(f"manifest dataset mismatch: {dataset_id}")
    if (audit.get("status") != "passed" or audit.get("failures")
            or audit.get("manifest_id") != manifest.get("manifest_id")
            or audit.get("manifest_sha256") != sha(manifest_path)):
        raise ValueError(f"role audit does not pass for exact manifest: {dataset_id}")
    if (cohort.get("status") != "complete" or cohort.get("dataset_id") != dataset_id
            or cohort.get("role_manifest", {}).get("manifest_id") != manifest.get("manifest_id")
            or cohort.get("role_manifest", {}).get("sha256") != sha(manifest_path)
            or sha(cohort_path) != config["cohort_sha256"]):
        raise ValueError(f"cohort receipt does not bind the exact audited manifest: {dataset_id}")

    accepted_reviews = []
    score_entries = []
    for method in METHODS:
        review_path = ROOT / str(config["reviews"][method])
        review = json.loads(review_path.read_text())
        if review.get("status") != "passed" or review.get("failures"):
            raise ValueError(f"execution review not accepted: {review_path}")
        if len(review.get("panels", [])) != 3:
            raise ValueError(f"expected three test panels in {review_path}")
        accepted_reviews.append(bind(review_path))
        seen = set()
        for panel_record in review["panels"]:
            summary_binding = panel_record["summary"]
            summary_path = Path(summary_binding["path"]).resolve()
            if sha(summary_path) != summary_binding["sha256"]:
                raise ValueError(f"summary changed since accepted execution review: {summary_path}")
            summary = json.loads(summary_path.read_text())
            identity = summary.get("comparison_identity", {})
            panel = identity.get("reference_panel")
            if identity.get("method") != method or panel not in PANELS or panel in seen:
                raise ValueError(f"unexpected or duplicate method/panel in {summary_path}")
            seen.add(panel)
            arrays = {key: sha(summary_path.parent / filename)
                      for key, filename in summary["arrays"].items()}
            score_entries.append({
                "method": method,
                "reference_panel": panel,
                "summary_path": str(summary_path),
                "summary_sha256": sha(summary_path),
                "arrays_sha256": arrays,
                "reference_count": int(identity["reference_count"]),
            })
        if seen != set(PANELS):
            raise ValueError(f"incomplete registered test panel set in {review_path}: {seen}")

    if len(score_entries) != 9:
        raise ValueError("expected exactly nine accepted score panels")
    out = ROOT / f"reports/test-reports/{dataset_id}-2m-pooled-v1"
    report_code = {str(p.resolve()): sha(p) for p in COMMON_CODE}
    spec = {
        "schema": "benchmark-test-report-spec-v2",
        "dataset_id": dataset_id,
        "training_rows": 2_000_000,
        "evaluation_freeze_path": str(freeze_path),
        "evaluation_freeze_sha256": sha(freeze_path),
        "reporting_registration_path": str(registration_path),
        "reporting_registration_sha256": sha(registration_path),
        "role_manifest_path": str(manifest_path),
        "role_manifest_sha256": sha(manifest_path),
        "role_manifest_id": manifest["manifest_id"],
        "role_audit_path": str(audit_path),
        "role_audit_sha256": sha(audit_path),
        "scores": score_entries,
        "reporter_code_sha256": report_code,
        "output_dir": str(out / "output-v1"),
    }
    spec_path = out / f"{dataset_id}-2m-test-report-v1.spec.json"
    write_once(spec_path, spec)
    job_id = f"{dataset_id}-2m-test-report-v1"
    job = {
        "schema": "benchmark-scheduled-job-v1",
        "id": job_id,
        "argv": ["/home/enjalot/code/latent-basemap/.venv/bin/python", "-m",
                 "experiments.benchmark_20261019.test_report_v2", "--spec", str(spec_path)],
        "threads": 1, "memory_gib": 2.0, "seconds": 1800,
        "disk_gib": 0.25, "gpu": False, "is_fit": False,
        "expected_outputs": [str(out / "output-v1/completion-manifest.json")],
    }
    job_path = ROOT / f"jobs/specs/{job_id}.job.json"
    write_once(job_path, job)
    request = {
        "schema": "benchmark-test-report-admission-request-v2",
        "report_spec": bind(spec_path),
        "scheduler_spec": bind(job_path),
        "accepted_test_execution_reviews": accepted_reviews,
        "source_scope": f"sealed test report for accepted {dataset_id} 2M N2/U2-d/U2-n60 panels; pooled descriptive comparisons and registered family bootstrap only",
        "numerical_report_run": False,
    }
    request_path = out / f"{dataset_id}-2m-test-report-v1.request.json"
    write_once(request_path, request)

    # Bind the frozen source-register labels and role arrays for a follow-on
    # cohort report after the pooled report receives review.
    role_obj = cohort["roles"]["test_queries"]
    dimension = next(iter(config["axes"].values()))
    axis_rec = role_obj["dimensions"][dimension]
    role_rows = role_path(manifest_path, manifest["role_arrays"]["test_queries"])
    role_ids = role_path(manifest_path, manifest["role_id_arrays"]["test_queries"])
    labels = Path(axis_rec["labels"]["path"]).resolve()
    checks = cohort["checks"]
    if not all(checks.get(k) is True for k in ("dev_and_test_query_roles_only", "query_order_matches_role_manifest")):
        raise ValueError(f"cohort role checks incomplete: {dataset_id}")
    for key in ("embedding_values_opened", "model_outputs_opened", "scores_or_outcomes_opened"):
        if checks.get(key) is not False:
            raise ValueError(f"cohort receipt is not metadata-only: {dataset_id}/{key}")
    cohort_binding = {
        "schema": "benchmark-report-cohort-label-binding-v1",
        "status": "complete",
        "dataset_id": dataset_id,
        "role_manifest_id": manifest["manifest_id"],
        "role_manifest_sha256": sha(manifest_path),
        "role": "test_queries",
        "dimension": dimension,
        "source_cohort_receipt": bind(cohort_path),
        "role_audit": bind(audit_path),
        "dev_role_path": str(role_rows),
        "dev_role_sha256": sha(role_rows),
        "ordered_ids_path": str(role_ids),
        "ordered_ids_sha256": sha(role_ids),
        "source_candidate_pool_complete_sha256": None,
        "source_vector_receipt_sha256": None,
        "outputs": {labels.name: {"sha256": sha(labels)}},
        "labels": {"path": str(labels), "sha256": sha(labels),
                   "dtype": axis_rec["labels"]["dtype"], "shape": axis_rec["labels"]["shape"]},
        "raw_counts": axis_rec["raw_counts"],
        "minimum_queries": axis_rec["minimum_queries"],
        "missing_label": axis_rec.get("missing_label"),
        "unsupported_cohorts_are_missing": axis_rec.get("unsupported_cohorts_are_missing"),
        "checks": checks,
        "test_metadata_labels_accessed": True,
        "outcomes_opened": False,
        "policy": {"membership": cohort.get("membership_policy"), "dimension": dimension},
        "extractor_code_sha256": cohort.get("extractor_code_sha256"),
    }
    cohort_dir = out / "cohort-bindings-v1"
    binding_path = cohort_dir / f"{dimension}.test-binding-v1.json"
    write_once(binding_path, cohort_binding)
    cohort_plan = {
        "schema": "benchmark-test-cohort-report-pending-base-v1",
        "status": "awaiting_base_test_report_completion",
        "dataset_id": dataset_id,
        "training_rows": 2_000_000,
        "base_report_spec": bind(spec_path),
        "base_completion_path": str(out / "output-v1/completion-manifest.json"),
        "base_completion_sha256": None,
        "axes": {
            "source register": {
                "dimension": dimension,
                "binding": bind(binding_path),
                "cohort_spec_path": str(cohort_dir / f"{dimension}.test-cohort-v1.spec.json"),
                "status": "bind_completion_sha_after_base_report_review",
            }
        },
        "source_cohort_receipt": bind(cohort_path),
        "numerical_cohort_reports_run": False,
    }
    plan_path = cohort_dir / "cohort-report-dependency-plan-v1.json"
    write_once(plan_path, cohort_plan)
    return {
        "dataset_id": dataset_id,
        "score_panels": len(score_entries),
        "execution_reviews": accepted_reviews,
        "report_spec": bind(spec_path),
        "scheduler_spec": bind(job_path),
        "admission_request": bind(request_path),
        "cohort_binding": bind(binding_path),
        "cohort_plan": bind(plan_path),
        "numerical_reports_run": False,
    }


if __name__ == "__main__":
    print(json.dumps({dataset: stage(dataset, cfg) for dataset, cfg in DATASETS.items()}, indent=2, sort_keys=True))
