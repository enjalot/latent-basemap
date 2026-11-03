"""Build hash-bound aggregate reports from already gated test score outputs.

This adapter reads saved score summaries/arrays, role IDs, and audited identity
components. It never opens source vectors or test coordinates. Cohort labels are
reported as explicitly pending until a separately authorized metadata receipt
is supplied.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from .report import compare_methods, make_report
from .metrics import array_sha256, paired_query_bootstrap


def _sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _expected_reference_roles(panel):
    return {
        "ref-train-512k": ["train_512k"],
        "ref_heldout_1000000": ["ref_heldout"],
        "train_union_proj_3x": ["train_512k", "proj_1m"],
        "ref_train_2m": ["train_2m"],
        "train_union_proj_3x_2m": ["train_2m", "proj_4m"],
    }.get(panel)


def _load_score(entry, dataset_id, training_rows, manifest, manifest_path,
                manifest_sha, test_ids, test_ids_sha):
    path = Path(entry["summary_path"]).resolve()
    if _sha(path) != entry.get("summary_sha256"):
        raise ValueError("score summary expected SHA mismatch")
    summary = json.loads(path.read_text())
    expected_arrays = entry.get("arrays_sha256")
    if not isinstance(expected_arrays, dict) or set(expected_arrays) != set(summary.get("arrays", {})):
        raise ValueError("every score array needs one expected SHA")
    arrays = {}
    for key, filename in summary["arrays"].items():
        array_path = (path.parent / filename).resolve()
        if _sha(array_path) != expected_arrays[key]:
            raise ValueError(f"score array SHA mismatch: {key}")
        arrays[key] = np.load(array_path, mmap_mode="r", allow_pickle=False)
    user = summary.get("identity", {}).get("config", {}).get("user", {})
    ident = summary.get("identity", {}).get("comparison_identity") or summary.get("comparison_identity", {})
    source = summary.get("source_role_identity", {})
    if (user.get("dataset_id") != dataset_id
            or user.get("role_manifest_id") != manifest.get("manifest_id")
            or int(user.get("training_rows", -1)) != int(training_rows)
            or user.get("query_role") != "test_queries"
            or user.get("method") != entry["method"]
            or user.get("reference_panel") != entry["reference_panel"]
            or source.get("manifest_id") != manifest.get("manifest_id")
            or Path(source.get("manifest_path", "")).resolve() != manifest_path
            or source.get("manifest_sha256") != manifest_sha
            or summary.get("identity", {}).get("input_sha256", {}).get(str(manifest_path)) != manifest_sha):
        raise ValueError("score summary is not bound to this dataset/method/panel/role manifest")
    gate = summary.get("test_gate") or summary.get("identity", {}).get("sealed_test_gate")
    expected_gate_training_size = (0 if entry["reference_panel"] == "ref_heldout_1000000"
                                   else int(training_rows))
    if (not isinstance(gate, dict) or gate.get("purpose") != "score"
            or gate.get("stage") != "frozen_evaluation"
            or gate.get("dataset") != dataset_id
            or gate.get("role_manifest_sha256") != manifest_sha
            or gate.get("context", {}).get("method") != entry["method"]
            or gate.get("context", {}).get("reference_panel") != entry["reference_panel"]
            or int(gate.get("context", {}).get("training_size", -1)) != expected_gate_training_size):
        raise ValueError("test score lacks the expected method/panel/training-size score grant")
    gate_path = Path(gate.get("path", "")).resolve()
    if (not gate_path.is_file() or _sha(gate_path) != gate.get("sha256")):
        raise ValueError("score grant file is missing or its SHA differs from the summary")
    inference = summary.get("test_inference_receipt")
    if not isinstance(inference, dict):
        inference = summary.get("identity", {}).get("sealed_test_inference_receipt")
    if not isinstance(inference, dict):
        raise ValueError("test score lacks its gated inference receipt binding")
    inference_path = Path(inference.get("path", "")).resolve()
    if not inference_path.is_file() or _sha(inference_path) != inference.get("sha256"):
        raise ValueError("gated inference receipt is missing or its SHA differs from the summary")
    truth_path_value = user.get("truth_pair_receipt")
    truth_sha = user.get("truth_pair_receipt_sha256")
    if (not truth_path_value or not truth_sha or not Path(truth_path_value).is_file()
            or _sha(truth_path_value) != truth_sha):
        raise ValueError("test score lacks its bound exact-source truth receipt")
    query = source.get("query", {})
    expected_query_selector = manifest.get("role_arrays", {}).get("test_queries")
    if expected_query_selector and not Path(expected_query_selector).is_absolute():
        expected_query_selector = str((manifest_path.parent / expected_query_selector).resolve())
    if (query.get("role") != "test_queries" or Path(query.get("ids_path", "")).resolve() != test_ids
            or query.get("ids_sha256") != test_ids_sha
            or query.get("rows_sha256") != manifest.get("role_array_sha256", {}).get("test_queries")
            or (expected_query_selector and Path(query.get("rows_path", "")).resolve()
                != Path(expected_query_selector).resolve())
            or not np.array_equal(np.load(test_ids, mmap_mode="r", allow_pickle=False),
                                  np.load(query["ids_path"], mmap_mode="r", allow_pickle=False))):
        raise ValueError("test score query IDs do not match the manifest's exact ordered test IDs")
    expected_refs = _expected_reference_roles(entry["reference_panel"])
    refs = source.get("reference_roles", [])
    if expected_refs is None or [item.get("role") for item in refs] != expected_refs:
        raise ValueError("test score source reference roles differ from the registered panel")
    for item in refs:
        role = item["role"]
        ids_path = Path(manifest["role_id_arrays"][role])
        if not ids_path.is_absolute():
            ids_path = manifest_path.parent / ids_path
        if (Path(item.get("ids_path", "")).resolve() != ids_path.resolve()
                or item.get("ids_sha256") != manifest.get("role_id_sha256", {}).get(role)
                or _sha(ids_path) != manifest.get("role_id_sha256", {}).get(role)):
            raise ValueError("score source reference IDs are not bound to the registered role")
    normalized_ids = np.asarray(np.load(test_ids, mmap_mode="r", allow_pickle=False), dtype=np.int64)
    qorder_sha = array_sha256(normalized_ids)
    if ident.get("query_ids_sha256") != qorder_sha:
        raise ValueError("test score comparison identity query order differs from registered IDs")
    result = {**arrays, "budgets": np.asarray(summary["budgets"]),
              "comparison_identity": summary["comparison_identity"],
              "identity": summary.get("identity", {})}
    return path, summary, result, gate


def run_test_report(spec_path):
    spec_path = Path(spec_path).resolve()
    spec = json.loads(spec_path.read_text())
    code_expected = spec.get("reporter_code_sha256")
    code_paths = {
        str(Path(__file__).resolve()): _sha(__file__),
        str(Path(__file__).with_name("report.py").resolve()): _sha(Path(__file__).with_name("report.py")),
        str(Path(__file__).with_name("metrics.py").resolve()): _sha(Path(__file__).with_name("metrics.py")),
    }
    if code_expected != code_paths:
        raise ValueError("test report source code paths/hashes differ from its spec")
    freeze_path = Path(spec["evaluation_freeze_path"]).resolve()
    if _sha(freeze_path) != spec.get("evaluation_freeze_sha256"):
        raise ValueError("evaluation freeze hash mismatch")
    freeze = json.loads(freeze_path.read_text())
    if (freeze.get("schema") != "benchmark-frozen-evaluation-recipes-v1"
            or freeze.get("test_outcomes_accessed_before_freeze") is not False):
        raise ValueError("unsupported or post-outcome evaluation freeze")
    reporting_path = Path(spec["reporting_registration_path"]).resolve()
    if _sha(reporting_path) != spec.get("reporting_registration_sha256"):
        raise ValueError("development reporting registration hash mismatch")
    registration = json.loads(reporting_path.read_text())
    uncertainty = freeze["core_metrics"]["uncertainty"]
    if (registration.get("schema") != "benchmark-development-reporting-v1"
            or registration.get("uncertainty", {}).get("bootstrap_replicates") != 2000
            or registration.get("uncertainty", {}).get("seed") != 20261019):
        raise ValueError("paired comparison policy differs from the frozen registration")
    budgets = freeze["core_metrics"]["budgets"]
    dataset_id, training_rows = spec["dataset_id"], int(spec["training_rows"])
    if training_rows not in (524288, 2000000):
        raise ValueError("test report v2 supports only the frozen 512K and 2M report cells")
    manifest_path = Path(spec["role_manifest_path"]).resolve()
    manifest_sha = _sha(manifest_path)
    if manifest_sha != spec.get("role_manifest_sha256"):
        raise ValueError("role manifest hash mismatch")
    manifest = json.loads(manifest_path.read_text())
    if (manifest.get("dataset_id") != dataset_id
            or manifest.get("manifest_id") != spec.get("role_manifest_id")):
        raise ValueError("role manifest ID or dataset mismatch")
    audit_path = Path(spec["role_audit_path"]).resolve()
    if _sha(audit_path) != spec.get("role_audit_sha256"):
        raise ValueError("role audit SHA mismatch")
    audit = json.loads(audit_path.read_text())
    if (audit.get("status") != "passed" or audit.get("failures")
            or audit.get("manifest_id") != manifest.get("manifest_id")
            or audit.get("manifest_sha256") != manifest_sha
            or Path(audit.get("manifest_path", "")).resolve() != manifest_path):
        raise ValueError("test query groups require a passed audit for this exact manifest")
    test_ids_path = Path(manifest["role_id_arrays"]["test_queries"])
    if not test_ids_path.is_absolute():
        test_ids_path = manifest_path.parent / test_ids_path
    test_ids_path = test_ids_path.resolve()
    test_ids_sha = manifest.get("role_id_sha256", {}).get("test_queries")
    if _sha(test_ids_path) != test_ids_sha:
        raise ValueError("test IDs differ from the manifest's ordered role binding")
    group = audit.get("query_identity_groups", {}).get("test_queries")
    if not group:
        raise ValueError("role audit lacks test identity component IDs")
    groups_path = Path(group["path"]).resolve()
    if _sha(groups_path) != group.get("sha256"):
        raise ValueError("test identity component sidecar SHA mismatch")
    groups = np.load(groups_path, mmap_mode="r", allow_pickle=False)
    ids = np.load(test_ids_path, mmap_mode="r", allow_pickle=False)
    if groups.shape != ids.shape:
        raise ValueError("test component IDs do not align with ordered test IDs")
    unique_groups, group_counts = np.unique(groups, return_counts=True)

    output_dir = Path(spec["output_dir"]).resolve()
    if output_dir.exists():
        raise FileExistsError(f"report output already exists: {output_dir}")
    output_dir.mkdir(parents=True)
    loaded, reports = {}, {}
    cohort_axes = freeze.get("cohorts", {}).get("fields", {}).get(dataset_id, [])
    min_queries = int(freeze["cohorts"]["support_min_queries"])
    for entry in spec["scores"]:
        key = (training_rows, entry["method"], "test_queries", entry["reference_panel"])
        if key in loaded:
            raise ValueError(f"duplicate test score entry {key}")
        path, summary, result, gate = _load_score(
            entry, dataset_id, training_rows, manifest, manifest_path,
            manifest_sha, test_ids_path, test_ids_sha)
        if result["budgets"].tolist() != budgets:
            raise ValueError("test score budgets differ from frozen core budgets")
        if result["comparison_identity"].get("reference_count") != entry.get("reference_count"):
            raise ValueError("test score reference count differs from report spec")
        report = make_report(result)
        report.update({
            "dataset_id": dataset_id, "training_rows": training_rows,
            "method": entry["method"], "query_role": "test_queries",
            "reference_panel": entry["reference_panel"],
            "uncertainty": {
                "bootstrap_replicates": 2000, "seed": 20261019,
                "resampling_unit": "family",
                "query_count": int(len(ids)), "family_count": int(len(unique_groups)),
                "largest_family_query_count": int(group_counts.max()) if len(group_counts) else 0,
                "group_ids_path": str(groups_path), "group_ids_sha256": _sha(groups_path),
                "interval": uncertainty,
            },
            "cohorts": {
                axis: {"status": "pending_metadata_labels", "query_count": int(len(ids)),
                       "minimum_queries": min_queries, "label_path": None,
                       "reason": "No authorized test metadata-label receipt was supplied to this report spec."}
                for axis in cohort_axes
            },
            "score_grant": gate,
            "binding": {"summary_path": str(path), "summary_sha256": _sha(path),
                        "query_ids_path": str(test_ids_path), "query_ids_sha256": test_ids_sha,
                        "group_ids_path": str(groups_path), "group_ids_sha256": _sha(groups_path)},
        })
        budget_labels = np.asarray(result.get("budget_labels", budgets))
        if len(budget_labels) != np.asarray(result["recall"]).shape[1]:
            raise ValueError("test score budget labels do not cover all recall columns")
        for i, budget in enumerate(budget_labels):
            vals = np.asarray(result["recall"])[:, i]
            zeros = np.zeros_like(vals)
            budget_key = str(budget)
            report["budgets"][budget_key]["absolute_recall_ci95_family_bootstrap"] = \
                paired_query_bootstrap(vals, zeros, n_boot=2000, seed=20261019,
                                       groups=groups)["ci95_percentile"]
        name = f"{entry['method']}-{entry['reference_panel']}.json"
        report_path = output_dir / name
        report_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
        loaded[key] = (result, path)
        reports[name] = {"path": str(report_path), "sha256": _sha(report_path)}

    comparisons = []
    for relation in registration.get("comparisons", []):
        candidate, control = relation["candidate"], relation["control"]
        for panel in {key[3] for key in loaded}:
            akey, bkey = (training_rows, candidate, "test_queries", panel), (training_rows, control, "test_queries", panel)
            if akey not in loaded or bkey not in loaded:
                continue
            a, _ = loaded[akey]; b, _ = loaded[bkey]
            for budget in registration["primary_budgets"]:
                comparisons.append({"training_rows": training_rows, "query_role": "test_queries",
                    "reference_panel": panel,
                    "claim_scope": ("pipeline/pilot diagnostic only; below registered comparative-claim training-size threshold"
                                    if training_rows < registration.get("comparative_claim_min_training_rows", 0)
                                    else "registered comparison"),
                    **compare_methods(a, b, budget=int(budget), seed=20261019,
                                     n_boot=2000, groups=groups)})
    comparisons_path = output_dir / "paired-comparisons.json"
    comparisons_path.write_text(json.dumps(comparisons, indent=2, sort_keys=True) + "\n")
    completion = {
        "schema": "benchmark-test-report-completion-v1", "status": "complete",
        "dataset_id": dataset_id, "training_rows": training_rows,
        "evaluation_freeze_path": str(freeze_path), "evaluation_freeze_sha256": _sha(freeze_path),
        "role_manifest_path": str(manifest_path), "role_manifest_sha256": manifest_sha,
        "role_audit_path": str(audit_path), "role_audit_sha256": _sha(audit_path),
        "query_count": int(len(ids)), "family_count": int(len(unique_groups)),
        "largest_family_query_count": int(group_counts.max()) if len(group_counts) else 0,
        "scores": reports, "paired_comparisons_path": str(comparisons_path),
        "paired_comparisons_sha256": _sha(comparisons_path),
        "cohort_axes": {axis: "pending_metadata_labels" for axis in cohort_axes},
        "spec_path": str(spec_path), "spec_sha256": _sha(spec_path),
    }
    completion_path = output_dir / "completion-manifest.json"
    completion_path.write_text(json.dumps(completion, indent=2, sort_keys=True) + "\n")
    return completion


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spec", required=True)
    args = parser.parse_args()
    print(json.dumps(run_test_report(args.spec), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
