import hashlib
import json
from pathlib import Path

import numpy as np

from experiments.benchmark_20261019.test_report import run_test_report
from experiments.benchmark_20261019.truth import array_sha256


def _sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1 << 16), b""):
            h.update(block)
    return h.hexdigest()


def test_test_report_binds_gate_and_marks_missing_test_cohorts_explicit(tmp_path):
    n, refs = 8, 12
    ids_path, rows_path, ref_ids_path, ref_rows_path = [tmp_path / name for name in (
        "test.ids.npy", "test.rows.npy", "train.ids.npy", "train.rows.npy")]
    ids, rids = np.arange(100, 100 + n, dtype=np.uint32), np.arange(500, 500 + refs, dtype=np.uint32)
    np.save(ids_path, ids); np.save(rows_path, np.arange(n, dtype=np.int64))
    np.save(ref_ids_path, rids); np.save(ref_rows_path, np.arange(refs, dtype=np.int64))
    manifest_path = tmp_path / "manifest.json"
    manifest = {"dataset_id": "synthetic", "manifest_id": "roles-v1",
        "role_id_arrays": {"test_queries": str(ids_path), "train_512k": str(ref_ids_path)},
        "role_id_sha256": {"test_queries": _sha(ids_path), "train_512k": _sha(ref_ids_path)},
        "role_arrays": {"test_queries": str(rows_path), "train_512k": str(ref_rows_path)},
        "role_array_sha256": {"test_queries": _sha(rows_path), "train_512k": _sha(ref_rows_path)},
        "role_sizes": {"test_queries": n, "train_512k": refs}}
    manifest_path.write_text(json.dumps(manifest))
    manifest_sha = _sha(manifest_path)
    groups_path = tmp_path / "groups.npy"
    groups = np.array([0, 0, 1, 1, 2, 2, 3, 3], dtype=np.uint64)
    np.save(groups_path, groups)
    audit_path = tmp_path / "audit.json"
    audit_path.write_text(json.dumps({"status": "passed", "failures": [],
        "manifest_id": "roles-v1", "manifest_path": str(manifest_path),
        "manifest_sha256": manifest_sha,
        "query_identity_groups": {"test_queries": {"path": str(groups_path), "sha256": _sha(groups_path)}}}))

    freeze_path = tmp_path / "freeze.json"
    freeze_path.write_text(json.dumps({"schema": "benchmark-frozen-evaluation-recipes-v1",
        "test_outcomes_accessed_before_freeze": False,
        "core_metrics": {"budgets": [15, 250, 2000], "uncertainty": "family bootstrap"},
        "cohorts": {"fields": {"synthetic": ["raw field"]}, "support_min_queries": 30}}))
    registration_path = tmp_path / "reporting.json"
    registration_path.write_text(json.dumps({"schema": "benchmark-development-reporting-v1",
        "uncertainty": {"bootstrap_replicates": 2000, "seed": 20261019},
        "comparisons": [{"candidate": "N2", "control": "U2-d"}],
        "primary_budgets": [15, 250, 2000], "comparative_claim_min_training_rows": 2_000_000}))

    score_entries = []
    for method, base in (("N2", .2), ("U2-d", .1)):
        gate_path = tmp_path / f"{method}.gate.json"
        gate = {"purpose": "score", "stage": "frozen_evaluation", "dataset": "synthetic",
            "role_manifest_sha256": manifest_sha,
            "context": {"method": method, "reference_panel": "ref-train-512k", "training_size": 524288}}
        gate_path.write_text(json.dumps(gate)); gate_sha = _sha(gate_path)
        gate["path"], gate["sha256"] = str(gate_path), gate_sha
        inference_path = tmp_path / f"{method}.inference.json"
        inference_path.write_text(json.dumps({"method": method})); inference_sha = _sha(inference_path)
        truth_path = tmp_path / "truth.json"
        if not truth_path.exists(): truth_path.write_text(json.dumps({"truth": "synthetic"}))
        score_dir = tmp_path / method; score_dir.mkdir()
        arrays = {
            "recall": np.full((n, 3), base), "conditional_recall": np.full((n, 3), base),
            "coverage": np.ones(n), "categories_15_250_2000_beyond_excluded": np.tile([1, 0, 0, 0, 0], (n, 1)),
            "requested_budget_over_full_reference_count": np.ones((n, 3)),
            "actual_budget_over_eligible_reference_count": np.ones((n, 3)),
            "top15_source_distance_excess": np.zeros((n, 15)),
            "budget_labels": np.array(["B15", "B250", "B2000"]),
        }
        array_refs = {}
        for name, values in arrays.items():
            p = score_dir / f"{name}.npy"; np.save(p, values); array_refs[name] = p.name
        summary = {"arrays": array_refs, "budgets": [15, 250, 2000],
            "comparison_identity": {"method": method, "training_rows": 524288,
                "query_role": "test_queries", "reference_panel": "ref-train-512k",
                "reference_count": refs, "query_ids_sha256": array_sha256(ids.astype(np.int64)),
                "reference_ids_set_sha256": "ref-set", "truth_identity_sha256": "truth-id", "map_dimensions": 2},
            "identity": {"config": {"user": {"dataset_id": "synthetic", "role_manifest_id": "roles-v1",
                "training_rows": 524288, "query_role": "test_queries", "method": method,
                "reference_panel": "ref-train-512k", "truth_pair_receipt": str(truth_path),
                "truth_pair_receipt_sha256": _sha(truth_path)}},
                "input_sha256": {str(manifest_path): manifest_sha}},
            "source_role_identity": {"manifest_id": "roles-v1", "manifest_path": str(manifest_path),
                "manifest_sha256": manifest_sha,
                "query": {"role": "test_queries", "ids_path": str(ids_path), "ids_sha256": _sha(ids_path),
                    "rows_path": str(rows_path), "rows_sha256": _sha(rows_path)},
                "reference_roles": [{"role": "train_512k", "ids_path": str(ref_ids_path),
                    "ids_sha256": _sha(ref_ids_path)}]},
            "test_gate": gate,
            "test_inference_receipt": {"path": str(inference_path), "sha256": inference_sha}}
        summary_path = score_dir / "summary.json"; summary_path.write_text(json.dumps(summary))
        score_entries.append({"method": method, "reference_panel": "ref-train-512k",
            "summary_path": str(summary_path), "summary_sha256": _sha(summary_path),
            "arrays_sha256": {name: _sha(score_dir / filename) for name, filename in array_refs.items()},
            "reference_count": refs})

    source_files = [Path(__file__).parents[1] / "experiments/benchmark_20261019" / name
                    for name in ("test_report.py", "report.py", "metrics.py")]
    spec = {"reporter_code_sha256": {str(p.resolve()): _sha(p) for p in source_files},
        "evaluation_freeze_path": str(freeze_path), "evaluation_freeze_sha256": _sha(freeze_path),
        "reporting_registration_path": str(registration_path), "reporting_registration_sha256": _sha(registration_path),
        "dataset_id": "synthetic", "training_rows": 524288,
        "role_manifest_path": str(manifest_path), "role_manifest_sha256": manifest_sha,
        "role_manifest_id": "roles-v1", "role_audit_path": str(audit_path), "role_audit_sha256": _sha(audit_path),
        "scores": score_entries, "output_dir": str(tmp_path / "report")}
    spec_path = tmp_path / "test-report-spec.json"; spec_path.write_text(json.dumps(spec))
    result = run_test_report(spec_path)
    assert result["query_count"] == 8
    assert result["family_count"] == 4
    assert result["cohort_axes"] == {"raw field": "pending_metadata_labels"}
    report = json.loads(Path(result["scores"]["N2-ref-train-512k.json"]["path"]).read_text())
    assert report["cohorts"]["raw field"]["status"] == "pending_metadata_labels"
    comparisons = json.loads(Path(result["paired_comparisons_path"]).read_text())
    assert len(comparisons) == 3
    assert comparisons[0]["uncertainty"]["resampling_unit"] == "family"
