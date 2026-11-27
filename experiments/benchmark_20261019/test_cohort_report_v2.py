"""Attach fixed metadata cohorts to a completed, hash-bound test report.

This is a post-report adapter: it does not rerun scoring or alter test score
files.  It binds exact test labels/components and adds registered absolute
cohort summaries plus paired family-bootstrap cohort comparisons.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from .metrics import array_sha256, paired_query_bootstrap
from .report import compare_methods, make_report
from .test_report_v2 import _load_score


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(8 << 20), b""):
            h.update(block)
    return h.hexdigest()


def binding(path):
    path = Path(path).resolve()
    return {"path": str(path), "sha256": sha(path)}


def validate_metadata_binding(label_binding, *, dataset_id, dimension, manifest,
                              manifest_path, manifest_sha, rows_path, ids_path):
    """Verify the fixed metadata receipt and its exact test-role label binding."""
    upstream = label_binding.get("source_cohort_receipt", {})
    upstream_path = Path(upstream.get("path", "")).resolve()
    if not upstream_path.is_file() or sha(upstream_path) != upstream.get("sha256"):
        raise ValueError("source cohort metadata receipt is missing or has the wrong SHA")
    receipt = json.loads(upstream_path.read_text())
    manifest_binding = receipt.get("role_manifest", {})
    checks = receipt.get("checks", {})
    if (receipt.get("status") != "complete"
            or receipt.get("dataset_id") != dataset_id
            or manifest_binding.get("manifest_id") != manifest.get("manifest_id")
            or manifest_binding.get("sha256") != manifest_sha
            or Path(manifest_binding.get("path", "")).resolve() != manifest_path
            or checks.get("dev_and_test_query_roles_only") is not True
            or checks.get("embedding_values_opened") is not False
            or checks.get("model_outputs_opened") is not False
            or checks.get("scores_or_outcomes_opened") is not False):
        raise ValueError("source cohort receipt is not bound to this metadata-only role manifest")
    role = receipt.get("roles", {}).get("test_queries", {})
    axis = role.get("dimensions", {}).get(dimension, {})
    labels = label_binding.get("labels", {})
    if (not role or not axis
            or Path(label_binding.get("source_cohort_receipt", {}).get("path", "")).resolve() != upstream_path
            or Path(label_binding.get("dev_role_path", "")).resolve() != rows_path
            or label_binding.get("dev_role_sha256") != sha(rows_path)
            or Path(label_binding.get("ordered_ids_path", "")).resolve() != ids_path
            or label_binding.get("ordered_ids_sha256") != sha(ids_path)
            or axis.get("labels", {}).get("sha256") != labels.get("sha256")
            or Path(axis.get("labels", {}).get("path", "")).resolve() != Path(labels.get("path", "")).resolve()
            or axis.get("labels", {}).get("shape") != labels.get("shape")
            or axis.get("labels", {}).get("dtype") != labels.get("dtype")):
        raise ValueError("test cohort labels do not match the frozen source metadata role binding")
    return {"source_cohort_receipt": binding(upstream_path),
            "source_receipt_schema": receipt.get("schema"),
            "source_metadata_only_checks": checks}


def run(spec_path):
    spec_path = Path(spec_path).resolve()
    spec = json.loads(spec_path.read_text())
    code_paths = {
        str(Path(__file__).resolve()): sha(__file__),
        str(Path(__file__).with_name("test_report_v2.py").resolve()): sha(Path(__file__).with_name("test_report_v2.py")),
        str(Path(__file__).with_name("report.py").resolve()): sha(Path(__file__).with_name("report.py")),
        str(Path(__file__).with_name("metrics.py").resolve()): sha(Path(__file__).with_name("metrics.py")),
    }
    if spec.get("reporter_code_sha256") != code_paths:
        raise ValueError(f"cohort reporter source hashes differ from explicit spec: expected={spec.get('reporter_code_sha256')} actual={code_paths}")

    completion_path = Path(spec["test_report_completion_path"]).resolve()
    if sha(completion_path) != spec.get("test_report_completion_sha256"):
        raise ValueError("base test report completion SHA mismatch")
    completion = json.loads(completion_path.read_text())
    if completion.get("status") != "complete" or completion.get("schema") != "benchmark-test-report-completion-v1":
        raise ValueError("base test report is not a completed registered report")
    base_spec_path = Path(completion["spec_path"]).resolve()
    if sha(base_spec_path) != completion["spec_sha256"]:
        raise ValueError("base test report spec SHA mismatch")
    base_spec = json.loads(base_spec_path.read_text())

    freeze_path = Path(spec["evaluation_freeze_path"]).resolve()
    if sha(freeze_path) != spec.get("evaluation_freeze_sha256"):
        raise ValueError("evaluation freeze SHA mismatch")
    freeze = json.loads(freeze_path.read_text())
    if (freeze.get("schema") != "benchmark-frozen-evaluation-recipes-v1"
            or freeze.get("test_outcomes_accessed_before_freeze") is not False):
        raise ValueError("unsupported evaluation freeze")

    dataset_id = spec["dataset_id"]
    training_rows = int(spec["training_rows"])
    if (completion.get("dataset_id") != dataset_id
            or int(completion.get("training_rows", -1)) != training_rows
            or base_spec.get("dataset_id") != dataset_id
            or int(base_spec.get("training_rows", -1)) != training_rows
            or Path(base_spec["evaluation_freeze_path"]).resolve() != freeze_path
            or base_spec.get("evaluation_freeze_sha256") != spec["evaluation_freeze_sha256"]):
        raise ValueError("base test report context differs from cohort report spec")
    axes = freeze["cohorts"]["fields"].get(dataset_id, [])
    axis = spec["cohort_axis"]
    if axis not in axes:
        raise ValueError("cohort axis is not registered for this dataset")
    dimension = spec["cohort_dimension"]

    manifest_path = Path(spec["role_manifest_path"]).resolve()
    manifest_sha = sha(manifest_path)
    if manifest_sha != spec.get("role_manifest_sha256"):
        raise ValueError("role manifest SHA mismatch")
    manifest = json.loads(manifest_path.read_text())
    if (manifest.get("dataset_id") != dataset_id
            or manifest.get("manifest_id") != spec.get("role_manifest_id")
            or completion.get("role_manifest_sha256") != manifest_sha
            or Path(completion.get("role_manifest_path", "")).resolve() != manifest_path
            or Path(base_spec.get("role_manifest_path", "")).resolve() != manifest_path
            or base_spec.get("role_manifest_sha256") != manifest_sha):
        raise ValueError("role manifest does not match the completed test report")
    audit_path = Path(spec["role_audit_path"]).resolve()
    if sha(audit_path) != spec.get("role_audit_sha256"):
        raise ValueError("role audit SHA mismatch")
    audit = json.loads(audit_path.read_text())
    if (audit.get("status") != "passed" or audit.get("failures")
            or audit.get("manifest_id") != manifest.get("manifest_id")
            or audit.get("manifest_sha256") != manifest_sha
            or Path(audit.get("manifest_path", "")).resolve() != manifest_path):
        raise ValueError("role audit is not passed for the exact manifest")

    binding_path = Path(spec["cohort_binding_path"]).resolve()
    if sha(binding_path) != spec.get("cohort_binding_sha256"):
        raise ValueError("role-specific cohort binding SHA mismatch")
    label_binding = json.loads(binding_path.read_text())
    if (label_binding.get("schema") != "benchmark-report-cohort-label-binding-v1"
            or label_binding.get("status") != "complete"
            or label_binding.get("role") != "test_queries"
            or label_binding.get("dimension") != dimension
            or label_binding.get("dataset_id") != dataset_id
            or label_binding.get("role_manifest_id") != manifest.get("manifest_id")
            or label_binding.get("role_manifest_sha256") != manifest_sha):
        raise ValueError("cohort label binding has the wrong role, axis, or manifest")
    ids_path = Path(manifest["role_id_arrays"]["test_queries"])
    rows_path = Path(manifest["role_arrays"]["test_queries"])
    if not ids_path.is_absolute(): ids_path = manifest_path.parent / ids_path
    if not rows_path.is_absolute(): rows_path = manifest_path.parent / rows_path
    ids_path, rows_path = ids_path.resolve(), rows_path.resolve()
    if (sha(ids_path) != manifest["role_id_sha256"]["test_queries"]
            or sha(rows_path) != manifest["role_array_sha256"]["test_queries"]
            or Path(label_binding["ordered_ids_path"]).resolve() != ids_path
            or label_binding["ordered_ids_sha256"] != sha(ids_path)
            or Path(label_binding["dev_role_path"]).resolve() != rows_path
            or label_binding["dev_role_sha256"] != sha(rows_path)):
        raise ValueError("cohort label binding differs from exact ordered test role")
    source_metadata_binding = validate_metadata_binding(
        label_binding, dataset_id=dataset_id, dimension=dimension,
        manifest=manifest, manifest_path=manifest_path, manifest_sha=manifest_sha,
        rows_path=rows_path, ids_path=ids_path)
    ids = np.asarray(np.load(ids_path, mmap_mode="r", allow_pickle=False), dtype=np.int64)
    labels_path = Path(label_binding["labels"]["path"]).resolve()
    if sha(labels_path) != label_binding["labels"]["sha256"]:
        raise ValueError("raw cohort label bytes changed")
    labels = np.load(labels_path, mmap_mode="r", allow_pickle=False)
    if labels.shape != ids.shape:
        raise ValueError("test cohort labels do not align with registered test IDs")

    groups_path = Path(spec["identity_group_ids_path"]).resolve()
    group_sha = sha(groups_path)
    if group_sha != spec.get("identity_group_ids_sha256"):
        raise ValueError("test identity component sidecar SHA mismatch")
    audited = audit["query_identity_groups"]["test_queries"]
    if (Path(audited["path"]).resolve() != groups_path
            or audited["sha256"] != group_sha):
        raise ValueError("test bootstrap groups are not the independently audited components")
    groups = np.load(groups_path, mmap_mode="r", allow_pickle=False)
    if groups.shape != ids.shape:
        raise ValueError("test bootstrap groups do not align with the ordered test role")

    reporting_path = Path(base_spec["reporting_registration_path"]).resolve()
    if sha(reporting_path) != base_spec["reporting_registration_sha256"]:
        raise ValueError("reporting registration SHA mismatch")
    registration = json.loads(reporting_path.read_text())
    if (registration.get("uncertainty", {}).get("bootstrap_replicates") != 2000
            or registration.get("uncertainty", {}).get("seed") != 20261019):
        raise ValueError("paired cohort bootstrap differs from registered policy")
    paired_path = Path(completion["paired_comparisons_path"]).resolve()
    if sha(paired_path) != completion.get("paired_comparisons_sha256"):
        raise ValueError("base paired report SHA mismatch")
    base_comparisons = json.loads(paired_path.read_text())
    expected_claim_scope = (
        "pipeline/pilot diagnostic only; below registered comparative-claim training-size threshold"
        if training_rows < int(registration.get("comparative_claim_min_training_rows", 0))
        else "registered comparison")
    if ({row.get("claim_scope") for row in base_comparisons}
            - {expected_claim_scope}):
        raise ValueError("base report claim scope is missing or differs from the registered training-size policy")

    core = freeze["core_metrics"]
    expected_labels = [f"B{int(x)}" for x in core["budgets"]]
    expected_labels += [f"fraction_{float(x) * 100:g}pct" for x in core["fraction_budgets"]]
    budget_labels = None
    minimum = int(freeze["cohorts"]["support_min_queries"])
    loaded, per_method = {}, {}
    output_dir = Path(spec["output_dir"]).resolve()
    if output_dir.exists():
        raise FileExistsError(output_dir)
    output_dir.mkdir(parents=True)
    report_files = {}
    for entry in base_spec["scores"]:
        key = (entry["method"], entry["reference_panel"])
        score_path, summary, result, gate = _load_score(
            entry, dataset_id, training_rows, manifest, manifest_path,
            manifest_sha, ids_path, sha(ids_path))
        score_file = f"{entry['method']}-{entry['reference_panel']}.json"
        report_binding = completion["scores"][score_file]
        report_path = Path(report_binding["path"]).resolve()
        if sha(report_path) != report_binding["sha256"]:
            raise ValueError("base per-method test report file SHA mismatch")
        base_entry_report = json.loads(report_path.read_text())
        if (base_entry_report.get("binding", {}).get("summary_path") != str(score_path)
                or base_entry_report.get("binding", {}).get("summary_sha256") != sha(score_path)):
            raise ValueError("base method report does not bind expected score summary")
        if list(result["budget_labels"]) != expected_labels:
            raise ValueError("test score columns differ from frozen budget labels")
        if budget_labels is None:
            budget_labels = np.asarray(result["budget_labels"])
        elif not np.array_equal(budget_labels, np.asarray(result["budget_labels"])):
            raise ValueError("test score columns differ across methods or panels")
        per_method[key] = result
        loaded[key] = (score_path, result)
        report = make_report(result, cohort_labels=labels, cohort_min_queries=minimum)
        # Absolute intervals resample complete identity components and preserve
        # the query-weighted mean when components contain different counts.
        rows = {row["cohort"]: row for row in report.get("cohorts", [])}
        for label, row in rows.items():
            if row.get("status") != "scored":
                continue
            mask = np.asarray(labels) == label
            zero = np.zeros(int(mask.sum()), dtype=np.float64)
            intervals = {}
            for col, budget in enumerate(budget_labels):
                vals = np.asarray(result["recall"])[mask, col]
                boot = paired_query_bootstrap(vals, zero, n_boot=2000,
                                              seed=20261019, groups=np.asarray(groups)[mask])
                intervals[str(budget)] = boot["ci95_percentile"]
            row["absolute_recall_ci95_family_bootstrap"] = intervals
            row["uncertainty"] = {"replicates": 2000, "seed": 20261019,
                                  "resampling_unit": "identity component",
                                  "query_count": int(mask.sum()),
                                  "family_count": int(len(np.unique(np.asarray(groups)[mask])))}
        report.update({"dataset_id": dataset_id, "training_rows": training_rows,
                       "claim_scope": expected_claim_scope,
                       "method": entry["method"], "query_role": "test_queries",
                       "reference_panel": entry["reference_panel"],
                       "cohort_axis": axis, "cohort_dimension": dimension,
                       "cohort_binding": binding(binding_path),
                       "identity_group_ids": binding(groups_path),
                       "test_score_grant": gate,
                       "base_report": binding(report_path),
                       "score_summary": binding(score_path)})
        out_path = output_dir / score_file
        out_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
        report_files[score_file] = binding(out_path)

    paired = []
    for relation in registration.get("comparisons", []):
        left, right = relation["candidate"], relation["control"]
        for panel in sorted({key[1] for key in loaded}):
            akey, bkey = (left, panel), (right, panel)
            if akey not in loaded or bkey not in loaded:
                continue
            a, b = loaded[akey][1], loaded[bkey][1]
            for budget in registration["primary_budgets"]:
                paired.append({"candidate": left, "control": right,
                               "reference_panel": panel,
                               "claim_scope": expected_claim_scope,
                               "query_role": "test_queries",
                               "training_rows": training_rows,
                               **compare_methods(a, b, budget=int(budget),
                                                 seed=20261019, n_boot=2000,
                                                 groups=groups, cohort_labels=labels,
                                                 cohort_min_queries=minimum)})
    paired_path = output_dir / "paired-cohort-comparisons.json"
    paired_path.write_text(json.dumps(paired, indent=2, sort_keys=True) + "\n")
    completion_out = {
        "schema": "benchmark-test-cohort-report-completion-v1", "status": "complete",
        "dataset_id": dataset_id, "training_rows": training_rows,
        "cohort_axis": axis, "cohort_dimension": dimension,
        "claim_scope": expected_claim_scope,
        "claim_scope_provenance": "inherited from the base report registration and verified against all available base comparisons",
        "base_comparison_count": len(base_comparisons),
        "base_test_report": binding(completion_path), "base_test_report_spec": binding(base_spec_path),
        "evaluation_freeze": binding(freeze_path), "role_manifest": binding(manifest_path),
        "role_audit": binding(audit_path), "cohort_binding": binding(binding_path),
        "source_metadata_binding": source_metadata_binding,
        "query_count": int(len(ids)), "family_count": int(len(np.unique(groups))),
        "largest_family_query_count": int(np.unique(groups, return_counts=True)[1].max()),
        "reports": report_files, "paired_cohort_comparisons": binding(paired_path),
        "spec": binding(spec_path), "reporter_code_sha256": code_paths,
        "bootstrap": {"replicates": 2000, "seed": 20261019,
                      "unit": "identity component; query-weighted component contribution"},
    }
    completion_out_path = output_dir / "completion-manifest.json"
    completion_out_path.write_text(json.dumps(completion_out, indent=2, sort_keys=True) + "\n")
    return completion_out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spec", required=True)
    args = parser.parse_args()
    print(json.dumps(run(args.spec), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
