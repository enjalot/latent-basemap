"""Stage source-register test-cohort jobs from completed, reviewed base reports.

Metadata-only: binds already-frozen labels, test-role order, audited family
groups, report completion/review, and the exact evaluation-freeze axis labels.
No score arrays, coordinates, embeddings, or outcomes are read.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

ROOT = Path("/data2/latent-basemap-research/benchmark-20261019")
HERE = Path(__file__).resolve().parent
DATASETS = {
    "jina-fineweb-en": {
        "manifest": "datasets/jina-fineweb-en/roles-rowwise-v2/manifest.json",
        "audit": "reports/fineweb-rowwise-role-independent-audit-v1.json",
        "cohort": "datasets/jina-fineweb-en/cohorts-rowwise-v2/cohort-receipt.json",
        "cohort_sha256": "fa4ce3dd92414bca0d4f872f709ce4e11aba0923ca73d516ca333487f7b9ad56",
        "completion": "reports/test-reports/jina-fineweb-en-2m-pooled-v1/output-v1/completion-manifest.json",
        "base_review": "reports/test-reviews-v2/jina-fineweb-en-2m-pooled-review-v1.json",
        "axis": "English FineWeb source",
        "dimension": "source_register",
    },
    "minilm-wikipedia-en": {
        "manifest": "datasets/minilm-wikipedia-en/roles-rowwise-partial-v1/manifest.json",
        "audit": "reports/wiki-rowwise-partial-role-independent-audit-v1.json",
        "cohort": "datasets/minilm-wikipedia-en/cohorts-rowwise-partial-v1/cohort-receipt.json",
        "cohort_sha256": "6aedf19844926e1c25701d15ebdb59abd7fca01d7af650c7d21cfc86285396ce",
        "completion": "reports/test-reports/minilm-wikipedia-en-2m-pooled-v1/output-v1/completion-manifest.json",
        "base_review": "reports/test-reviews-v2/minilm-wikipedia-en-2m-pooled-review-v1.json",
        "axis": "English Wikipedia source",
        "dimension": "source_register",
    },
}
CODE = [HERE / "test_cohort_report_v2.py", HERE / "test_report_v2.py",
        HERE / "report.py", HERE / "metrics.py"]


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            h.update(block)
    return h.hexdigest()


def rec(path: Path):
    path = path.resolve()
    if not path.is_file():
        raise FileNotFoundError(path)
    return {"path": str(path), "sha256": sha(path)}


def write_once(path: Path, value):
    if path.exists():
        raise FileExistsError(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x") as stream:
        json.dump(value, stream, indent=2, sort_keys=True)
        stream.write("\n")


def main():
    freeze_path = ROOT / "registrations/evaluation-freeze-v1.json"
    freeze = json.loads(freeze_path.read_text())
    code_hashes = {str(p.resolve()): sha(p) for p in CODE}
    index_entries = []
    for dataset, cfg in DATASETS.items():
        manifest_path, audit_path, cohort_path, completion_path, base_review_path = (
            ROOT / cfg[k] for k in ("manifest", "audit", "cohort", "completion", "base_review"))
        manifest, audit, cohort = (json.loads(p.read_text()) for p in (manifest_path, audit_path, cohort_path))
        completion, base_review = json.loads(completion_path.read_text()), json.loads(base_review_path.read_text())
        manifest_sha = sha(manifest_path)
        if (manifest.get("dataset_id") != dataset or manifest.get("identity_status") != "verified"
                or audit.get("status") != "passed" or audit.get("failures")
                or audit.get("manifest_id") != manifest.get("manifest_id")
                or audit.get("manifest_sha256") != manifest_sha):
            raise ValueError(f"role lineage is not cleanly bound: {dataset}")
        if (cohort.get("status") != "complete" or cohort.get("dataset_id") != dataset
                or cohort.get("role_manifest", {}).get("manifest_id") != manifest.get("manifest_id")
                or cohort.get("role_manifest", {}).get("sha256") != manifest_sha
                or sha(cohort_path) != cfg.get("cohort_sha256", sha(cohort_path))):
            raise ValueError(f"source cohort receipt mismatch: {dataset}")
        checks = cohort.get("checks", {})
        if (checks.get("dev_and_test_query_roles_only") is not True
                or checks.get("query_order_matches_role_manifest") is not True
                or any(checks.get(k) is not False for k in
                       ("embedding_values_opened", "model_outputs_opened", "scores_or_outcomes_opened"))):
            raise ValueError(f"cohort extractor was not metadata-only: {dataset}")
        if (completion.get("schema") != "benchmark-test-report-completion-v1"
                or completion.get("status") != "complete"
                or completion.get("dataset_id") != dataset
                or completion.get("training_rows") != 2_000_000
                or completion.get("spec_sha256") != sha(Path(completion["spec_path"]))
                or completion.get("role_manifest_sha256") != manifest_sha
                or completion.get("role_audit_sha256") != sha(audit_path)
                or completion.get("cohort_axes") != {cfg["axis"]: "pending_metadata_labels"}):
            raise ValueError(f"base completion does not bind exact registered axis and report: {dataset}")
        if base_review.get("status") != "passed" or base_review.get("failures"):
            raise ValueError(f"base report numerical review is not passed: {base_review_path}")
        axis_name = cfg["axis"]
        if freeze.get("cohorts", {}).get("fields", {}).get(dataset) != [axis_name]:
            raise ValueError(f"requested cohort axis differs from evaluation freeze: {dataset}/{axis_name}")

        role = cohort["roles"]["test_queries"]
        axis_record = role["dimensions"][cfg["dimension"]]
        labels_path = Path(axis_record["labels"]["path"]).resolve()
        rows_path = Path(manifest["role_arrays"]["test_queries"])
        ids_path = Path(manifest["role_id_arrays"]["test_queries"])
        if not rows_path.is_absolute(): rows_path = manifest_path.parent / rows_path
        if not ids_path.is_absolute(): ids_path = manifest_path.parent / ids_path
        rows_path, ids_path = rows_path.resolve(), ids_path.resolve()
        group = audit["query_identity_groups"]["test_queries"]
        groups_path = Path(group["path"]).resolve()
        if (sha(labels_path) != axis_record["labels"]["sha256"]
                or sha(rows_path) != manifest["role_array_sha256"]["test_queries"]
                or sha(ids_path) != manifest["role_id_sha256"]["test_queries"]
                or sha(groups_path) != group["sha256"]):
            raise ValueError(f"test role label/ID/group bindings changed: {dataset}")

        out_root = ROOT / f"reports/test-reports/{dataset}-2m-pooled-v1/cohorts-v2/source-register"
        binding_path = out_root / "source-register.test-binding-v2.json"
        binding = {
            "schema": "benchmark-report-cohort-label-binding-v1", "status": "complete",
            "dataset_id": dataset, "role_manifest_id": manifest["manifest_id"],
            "role_manifest_sha256": manifest_sha, "role": "test_queries",
            "dimension": cfg["dimension"], "cohort_axis": axis_name,
            "source_cohort_receipt": rec(cohort_path), "role_audit": rec(audit_path),
            "dev_role_path": str(rows_path), "dev_role_sha256": sha(rows_path),
            "ordered_ids_path": str(ids_path), "ordered_ids_sha256": sha(ids_path),
            "source_candidate_pool_complete_sha256": None, "source_vector_receipt_sha256": None,
            "outputs": {labels_path.name: {"sha256": sha(labels_path)}},
            "labels": {"path": str(labels_path), "sha256": sha(labels_path),
                       "dtype": axis_record["labels"]["dtype"], "shape": axis_record["labels"]["shape"]},
            "raw_counts": axis_record["raw_counts"],
            "minimum_queries": axis_record["minimum_queries"],
            "missing_label": axis_record.get("missing_label"),
            "unsupported_cohorts_are_missing": axis_record.get("unsupported_cohorts_are_missing"),
            "checks": checks, "test_metadata_labels_accessed": True,
            "outcomes_opened": False,
            "policy": {"membership": cohort.get("membership_policy"), "dimension": cfg["dimension"]},
            "extractor_code_sha256": cohort.get("extractor_code_sha256"),
        }
        write_once(binding_path, binding)
        output_dir = out_root / "output-v2"
        job_id = f"{dataset}-2m-test-cohort-source-register-v2"
        spec_path = out_root / "source-register-v2.spec.json"
        spec = {
            "schema": "benchmark-test-cohort-report-spec-v1", "dataset_id": dataset,
            "training_rows": 2_000_000, "cohort_axis": axis_name,
            "cohort_dimension": cfg["dimension"],
            "test_report_completion_path": str(completion_path.resolve()),
            "test_report_completion_sha256": sha(completion_path),
            "evaluation_freeze_path": str(freeze_path.resolve()),
            "evaluation_freeze_sha256": sha(freeze_path),
            "role_manifest_path": str(manifest_path.resolve()),
            "role_manifest_sha256": manifest_sha, "role_manifest_id": manifest["manifest_id"],
            "role_audit_path": str(audit_path.resolve()), "role_audit_sha256": sha(audit_path),
            "cohort_binding_path": str(binding_path.resolve()),
            "cohort_binding_sha256": sha(binding_path),
            "identity_group_ids_path": str(groups_path),
            "identity_group_ids_sha256": sha(groups_path), "output_dir": str(output_dir.resolve()),
            "reporter_code_sha256": code_hashes,
        }
        write_once(spec_path, spec)
        job_path = ROOT / f"jobs/specs/{job_id}.job.json"
        job = {"schema": "benchmark-scheduled-job-v1", "id": job_id,
            "argv": ["/home/enjalot/code/latent-basemap/.venv/bin/python", "-m",
                     "experiments.benchmark_20261019.test_cohort_report_v2", "--spec", str(spec_path.resolve())],
            "threads": 1, "memory_gib": 2, "seconds": 1200, "disk_gib": 0.25,
            "gpu": False, "is_fit": False,
            "expected_outputs": [str((output_dir / "completion-manifest.json").resolve())]}
        write_once(job_path, job)
        request_path = out_root / "source-register-v2.request.json"
        request = {"schema": "benchmark-test-cohort-report-admission-request-v2",
            "status": "draft_for_manager_admission", "dataset_id": dataset,
            "training_rows": 2_000_000, "cohort_axis": axis_name,
            "cohort_dimension": cfg["dimension"],
            "base_test_report_completion": rec(completion_path),
            "base_test_report_review": rec(base_review_path),
            "cohort_binding": rec(binding_path), "report_spec": rec(spec_path),
            "scheduler_spec": rec(job_path),
            "expected_output": str((output_dir / "completion-manifest.json").resolve()),
            "claim_scope": "registered held-out test cohort descriptions; one represented source-register group only",
            "numerical_cohort_report_run": False}
        write_once(request_path, request)
        index_entries.append({"dataset_id": dataset, "cohort_axis": axis_name,
            "dimension": cfg["dimension"], "binding": rec(binding_path),
            "base_completion": rec(completion_path), "base_review": rec(base_review_path),
            "report_spec": rec(spec_path), "scheduler_spec": rec(job_path),
            "request": rec(request_path)})

    index_path = ROOT / "reports/test-reports/fineweb-wiki-2m-source-register-cohort-requests-v2.json"
    write_once(index_path, {"schema": "fineweb-wiki-2m-source-register-cohort-request-index-v2",
        "status": "draft_for_manager_admission", "cohorts": index_entries,
        "test_report_numerics_rerun": False})
    print(index_path)
    print(sha(index_path))
    for entry in index_entries:
        print(entry["dataset_id"], json.dumps(entry, sort_keys=True))


if __name__ == "__main__":
    main()
