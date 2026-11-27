"""Stage hash-bound 2M dev/fitted method-comparison report inputs.

This is a metadata-only stager. It reads accepted review/receipt JSON and
artifact hashes, and emits bundles plus scheduler requests; it does not load
score arrays or run a numerical report.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

ROOT = Path("/data2/latent-basemap-research/benchmark-20261019")
REPO = Path("/home/enjalot/code/latent-basemap")
METHODS = ("N2", "U2-d", "U2-n60")

DATASETS = {
    "jina-fineweb-en": {
        "manifest": "datasets/jina-fineweb-en/roles-rowwise-v2/manifest.json",
        "audit": "reports/fineweb-rowwise-role-independent-audit-v1.json",
        "cohort": "datasets/jina-fineweb-en/cohorts-rowwise-v2/cohort-receipt.json",
        "reviews": {
            "N2": "reports/score-reviews/fineweb-rowwise2m-N2-dev-fitted-review-packets-v1",
            "U2-d": "reports/score-reviews/fineweb-rowwise2m-U2-d-dev-fitted-review-packets-v1",
            "U2-n60": "reports/score-reviews/fineweb-rowwise2m-U2-n60-dev-fitted-review-packets-v1",
        },
    },
    "minilm-wikipedia-en": {
        "manifest": "datasets/minilm-wikipedia-en/roles-rowwise-partial-v1/manifest.json",
        "audit": "reports/wiki-rowwise-partial-role-independent-audit-v1.json",
        "cohort": "datasets/minilm-wikipedia-en/cohorts-rowwise-partial-v1/cohort-receipt.json",
        "reviews": {
            "N2": "reports/score-reviews/minilm-wikipedia-en-rowwise2m-N2-public-dev-fitted-bundle-review-v1.json",
            "U2-d": "reports/score-reviews/minilm-wikipedia-en-rowwise2m-U2-d-dev-fitted-bundle-review-v1.json",
            "U2-n60": "reports/score-reviews/minilm-wikipedia-en-rowwise2m-U2-n60-dev-fitted-review-packets-v1/bundle-review.json",
        },
        "execution_overrides": {
            "N2": "reports/score-reviews/wiki2m-N2-public-score-manager-execution-closure-v1.json",
            "U2-d": "reports/score-reviews/wikipedia2m-U2-d-public-score-manager-execution-review-v1.json",
            "U2-n60": "reports/score-reviews/minilm-wikipedia-en-rowwise2m-U2-n60-dev-fitted-review-packets-v1/manager-execution-review.json",
        },
    },
}


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            h.update(block)
    return h.hexdigest()


def load(path: Path):
    return json.loads(path.read_text())


def rec(path: Path):
    path = path.resolve()
    if not path.is_file():
        raise FileNotFoundError(path)
    return {"path": str(path), "sha256": sha(path)}


def role_array(manifest: dict, manifest_path: Path, section: str, role: str) -> Path:
    value = manifest[section][role]
    path = Path(value)
    return (path if path.is_absolute() else manifest_path.parent / path).resolve()


def accepted_review(path: Path, expected_dataset: str, expected_method: str):
    review = load(path)
    if review.get("status") != "passed" or review.get("failures"):
        raise ValueError(f"review is not a clean pass: {path}")
    panels = review.get("panels")
    if not isinstance(panels, list) or len(panels) != 6:
        raise ValueError(f"expected six reviewed panels: {path}")
    refs = set()
    keys = set()
    summaries = []
    for panel in panels:
        summary_path = Path(panel["summary"]["path"]).resolve()
        if sha(summary_path) != panel["summary"].get("sha256"):
            raise ValueError(f"review summary binding changed: {summary_path}")
        summary = load(summary_path)
        identity = summary["comparison_identity"]
        config_user = summary.get("identity", {}).get("config", {}).get("user", {})
        if (identity.get("training_rows") != 2_000_000
                or identity.get("method") != expected_method
                or config_user.get("dataset_id") != expected_dataset):
            raise ValueError(f"score identity mismatch in {summary_path}")
        role = identity.get("query_role")
        panel_name = identity.get("reference_panel")
        if role not in {"dev_queries", "fitted_train_prefix4096"}:
            raise ValueError(f"unregistered report query role in {summary_path}")
        refs.add(panel_name)
        keys.add((role, panel_name))
        summaries.append((summary_path, summary, role, panel_name))
    if (len(keys) != 6 or len(refs) != 3
            or sum(role == "dev_queries" for role, _ in keys) != 3
            or sum(role == "fitted_train_prefix4096" for role, _ in keys) != 3):
        raise ValueError(f"review does not cover exact 2 query roles × 3 references: {path}")
    return review, summaries, refs


def main():
    reg_path = ROOT / "registrations/reporting-v1.json"
    registration = rec(reg_path)
    spec_dir = ROOT / "reports/method-comparison/input-bundles-2m-v3"
    request_dir = ROOT / "reports/method-comparison/draft-inputs"
    jobs_dir = ROOT / "jobs/specs"
    for path in (spec_dir, request_dir, jobs_dir):
        path.mkdir(parents=True, exist_ok=True)

    staged = []
    for dataset, cfg in DATASETS.items():
        manifest_path = ROOT / cfg["manifest"]
        audit_path = ROOT / cfg["audit"]
        cohort_path = ROOT / cfg["cohort"]
        manifest = load(manifest_path)
        audit = load(audit_path)
        cohort = load(cohort_path)
        manifest_sha = sha(manifest_path)
        if manifest.get("identity_status") != "verified":
            raise ValueError(f"role manifest is not verified: {manifest_path}")
        if (audit.get("status") != "passed" or audit.get("failures")
                or audit.get("manifest_id") != manifest.get("manifest_id")
                or audit.get("manifest_sha256") != manifest_sha):
            raise ValueError(f"independent role audit does not bind the manifest: {audit_path}")
        if (cohort.get("status") != "complete"
                or cohort.get("role_manifest", {}).get("manifest_id") != manifest.get("manifest_id")
                or cohort.get("role_manifest", {}).get("sha256") != manifest_sha
                or cohort.get("checks", {}).get("embedding_values_opened") is not False
                or cohort.get("checks", {}).get("model_outputs_opened") is not False
                or cohort.get("checks", {}).get("scores_or_outcomes_opened") is not False):
            raise ValueError(f"source-register cohort receipt is not metadata-only or bound: {cohort_path}")

        cells = []
        common_refs = None
        for method in METHODS:
            review_path = ROOT / cfg["reviews"][method]
            review, panel_summaries, refs = accepted_review(review_path, dataset, method)
            execution_path = ROOT / cfg.get("execution_overrides", {}).get(method,
                str(Path(cfg["reviews"][method]).parent / "manager-execution-review.json"))
            execution = load(execution_path)
            if execution.get("status") != "passed" or execution.get("failures"):
                raise ValueError(f"execution review is not a clean pass: {execution_path}")
            if common_refs is None:
                common_refs = refs
            elif common_refs != refs:
                raise ValueError(f"methods use different reference panels for {dataset}")

            panels = []
            for summary_path, summary, role, panel_name in panel_summaries:
                user = summary.get("identity", {}).get("config", {}).get("user", {})
                fit_sha = user.get("fit_receipt_sha256")
                fit_path = Path(user.get("fit_receipt", ""))
                if not fit_path.is_absolute():
                    fit_path = ROOT / fit_path
                fit_path = fit_path.resolve()
                if not fit_sha or not fit_path.is_file() or sha(fit_path) != fit_sha:
                    raise ValueError(f"score does not bind its current fit receipt: {summary_path}")
                panels.append({
                    "query_role": role,
                    "reference_panel": panel_name,
                    "source_reference_panel": panel_name,
                    "summary": rec(summary_path),
                    "fit_receipt_sha256": fit_sha,
                })

            query_roles = {}
            for report_role, manifest_role in (("dev_queries", "dev_queries"),
                                                 ("fitted_train_prefix4096", "train_512k")):
                ids = role_array(manifest, manifest_path, "role_id_arrays", manifest_role)
                rows = role_array(manifest, manifest_path, "role_arrays", manifest_role)
                if report_role == "dev_queries":
                    group_path = Path(audit["query_identity_groups"]["dev_queries"]["path"])
                    group_sha = audit["query_identity_groups"]["dev_queries"]["sha256"]
                else:
                    group_path = Path(audit["query_identity_groups"]["fitted_queries"]["path"])
                    group_sha = audit["query_identity_groups"]["fitted_queries"]["sha256"]
                if not group_path.is_absolute():
                    group_path = ROOT / group_path
                group_path = group_path.resolve()
                if not group_path.is_file() or sha(group_path) != group_sha:
                    raise ValueError(f"audited query-family sidecar changed: {group_path}")
                query_roles[report_role] = {
                    "manifest_role": manifest_role,
                    "prefix_rows": 4096 if report_role == "fitted_train_prefix4096" else None,
                    "ids": rec(ids), "rows": rec(rows), "groups": rec(group_path),
                }

            dev_dimensions = cohort["roles"]["dev_queries"]["dimensions"]
            if "source_register" not in dev_dimensions:
                raise ValueError(f"source_register labels absent from {cohort_path}")
            label_path = Path(dev_dimensions["source_register"]["labels"]["path"]).resolve()
            if sha(label_path) != dev_dimensions["source_register"]["labels"]["sha256"]:
                raise ValueError(f"source-register labels changed: {label_path}")
            cohorts = {"source_register": {
                "labels": rec(label_path), "receipt": rec(cohort_path),
            }}
            cells.append({
                "dataset_id": dataset, "method": method, "training_rows": 2_000_000,
                "manifest_id": manifest["manifest_id"],
                "role_manifest": rec(manifest_path), "role_audit": rec(audit_path),
                "bundle_review": rec(review_path), "execution_review": rec(execution_path),
                "query_roles": query_roles, "cohorts": cohorts, "panels": panels,
            })

        bundle = {
            "schema": "benchmark-method-comparison-input-bundle-v1",
            "campaign_root": str(ROOT), "dataset_id": dataset,
            "training_rows": 2_000_000, "methods": list(METHODS),
            "reference_panels": sorted(common_refs), "reporting_registration": registration,
            "cells": cells, "status": "draft_for_manager_review",
            "numerical_report_execution": "not authorized by this staging artifact",
        }
        bundle_path = spec_dir / f"{dataset}-2m-three-method-dev-fitted-input-bundle-v1.json"
        output_path = request_dir / f"{dataset}-2m-three-method-development-report-v1.json"
        job_id = f"{dataset}-2m-three-method-development-report-v1"
        job_path = jobs_dir / f"{job_id}.job.json"
        request_path = request_dir / f"{dataset}-2m-three-method-development-report-v1.request.json"
        for target in (bundle_path, output_path, job_path, request_path):
            if target.exists():
                raise FileExistsError(f"refusing to overwrite existing artifact: {target}")
        bundle_path.write_text(json.dumps(bundle, indent=2, sort_keys=True) + "\n")
        job = {
            "id": job_id,
            "argv": [str(REPO / ".venv/bin/python"), "-m",
                     "experiments.benchmark_20261019.run_method_comparison_report_v3",
                     "--input-bundle", str(bundle_path.resolve()), "--output", str(output_path.resolve())],
            "threads": 2, "memory_gib": 1, "seconds": 900, "disk_gib": 0.02,
            "gpu": False, "is_fit": False, "env": {},
            "expected_outputs": [str(output_path.resolve())],
        }
        job_path.write_text(json.dumps(job, indent=2, sort_keys=True) + "\n")
        request = {
            "schema": "benchmark-method-comparison-report-request-v1",
            "status": "draft_for_manager_admission",
            "dataset_id": dataset, "training_rows": 2_000_000,
            "methods": list(METHODS), "query_roles": ["dev_queries", "fitted_train_prefix4096"],
            "references": sorted(common_refs), "bootstrap": {"replicates": 2000, "seed": 20261019,
                "resampling_unit": "audited query identity family"},
            "interpretation": "fitted-prefix minus dev differences are descriptive, not paired; method ratios and paired contrasts use the frozen registered family bootstrap",
            "input_bundle": rec(bundle_path), "scheduler_spec": rec(job_path),
            "expected_output": str(output_path.resolve()),
            "source_register_cohort_only": True,
        }
        request_path.write_text(json.dumps(request, indent=2, sort_keys=True) + "\n")
        staged.append({"dataset_id": dataset, "bundle": rec(bundle_path),
                       "request": rec(request_path), "scheduler_spec": rec(job_path),
                       "expected_output": str(output_path.resolve())})
    index = ROOT / "reports/method-comparison/draft-inputs/wiki-fineweb-2m-development-report-requests-v1.json"
    if index.exists():
        raise FileExistsError(index)
    index.write_text(json.dumps({"schema": "wiki-fineweb-2m-development-report-request-index-v1",
        "status": "draft_for_manager_admission", "staged": staged}, indent=2, sort_keys=True) + "\n")
    print(index)
    print(sha(index))
    for entry in staged:
        print(entry["dataset_id"], entry["bundle"]["path"], entry["bundle"]["sha256"])
        print(entry["dataset_id"], entry["request"]["path"], entry["request"]["sha256"])
        print(entry["dataset_id"], entry["scheduler_spec"]["path"], entry["scheduler_spec"]["sha256"])


if __name__ == "__main__":
    main()
