import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from experiments.benchmark_20261019.batch_report import (
    _canonical_report_panel, _fitted_descriptive_gaps, _ordered_ids_digest,
    _prefix_ids_binding, _role_path, run_report_batch,
)
from experiments.benchmark_20261019.truth import array_sha256


def _sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 16), b""):
            h.update(block)
    return h.hexdigest()


def test_batch_report_binds_raw_cohorts_family_bootstrap_and_completion(tmp_path):
    n = 32
    rows_path, ids_path = tmp_path / "dev.rows.npy", tmp_path / "dev.ids.npy"
    groups_path, labels_path = tmp_path / "groups.npy", tmp_path / "field_raw.npy"
    np.save(rows_path, np.arange(n, dtype=np.int64))
    query_ids = np.arange(1000, 1000 + n, dtype=np.uint32)
    np.save(ids_path, query_ids)
    query_order_sha = array_sha256(np.asarray(query_ids, dtype=np.int64))
    groups = np.arange(n, dtype=np.int64)
    groups[1] = groups[0]
    np.save(groups_path, groups)
    labels = np.array(["field-a"] * 31 + ["unknown"], dtype="U32")
    np.save(labels_path, labels)

    manifest_path = tmp_path / "manifest.json"
    ref_rows_path = tmp_path / "train.rows.npy"
    ref_ids_path = tmp_path / "train.ids.npy"
    np.save(ref_rows_path, np.arange(16, dtype=np.int64))
    np.save(ref_ids_path, np.arange(16, dtype=np.uint32))
    manifest_path.write_text(json.dumps({"manifest_id": "roles-v1", "dataset_id": "synthetic",
                                        "source": {"source_store_identity": {"verification_receipt_sha256": "src-sha"}},
                                        "role_id_arrays": {"dev_queries": str(ids_path), "train_512k": str(ref_ids_path)},
                                        "role_id_sha256": {"dev_queries": _sha(ids_path), "train_512k": _sha(ref_ids_path)},
                                        "role_arrays": {"dev_queries": str(rows_path), "train_512k": str(ref_rows_path)},
                                        "role_sizes": {"train_512k": 16},
                                        "role_array_sha256": {"dev_queries": _sha(rows_path), "train_512k": _sha(ref_rows_path)}}))
    manifest_sha = _sha(manifest_path)
    audit_path = tmp_path / "role-audit.json"
    audit_path.write_text(json.dumps({"manifest_id": "roles-v1", "manifest_path": str(manifest_path),
        "manifest_sha256": manifest_sha,
        "status": "passed", "failures": [],
        "query_identity_groups": {"dev_queries": {"path": str(groups_path), "sha256": _sha(groups_path)}}}))
    labels_receipt_path = tmp_path / "labels-receipt.json"
    labels_receipt_path.write_text(json.dumps({
        "dataset_id": "synthetic",
        "role_manifest_id": "roles-v1", "role_manifest_sha256": _sha(manifest_path),
        "source_candidate_pool_complete_sha256": "src-sha",
        "dev_role_path": str(rows_path), "dev_role_sha256": _sha(rows_path),
        "checks": {"test_role_or_test_labels_opened": False},
        "outputs": {labels_path.name: {"path": str(labels_path), "sha256": _sha(labels_path)}},
    }))
    registration_path = tmp_path / "reporting.json"
    registration_path.write_text(json.dumps({
        "schema": "benchmark-development-reporting-v1",
        "query_role": "dev_queries",
        "primary_budgets": [15, 250, 2000],
        "comparisons": [{"candidate": "N2", "control": "U2-d"}],
        "cohorts": {"minimum_queries": 30},
        "uncertainty": {"bootstrap_replicates": 2000, "seed": 20261019},
        "selection": "report all completed cells",
    }))
    registration_sha = _sha(registration_path)

    summaries = []
    identity_base = {
        "training_rows": 512000, "query_role": "dev_queries",
        "reference_panel": "ref-train-512k", "map_dimensions": 2,
        "reference_count": 16, "query_ids_sha256": query_order_sha,
        "reference_ids_set_sha256": "reference-id-set-sha", "truth_identity_sha256": "truth-sha",
    }
    for method, offset in (("N2", 0.1), ("U2-d", 0.0)):
        score_dir = tmp_path / method
        score_dir.mkdir()
        arrays = {
            "recall": np.full((n, 3), 0.5 + offset),
            "conditional_recall": np.full((n, 3), 0.6 + offset),
            "coverage": np.full(n, 0.8),
            "categories_15_250_2000_beyond_excluded": np.full((n, 5), 0.2),
            "requested_budget_over_full_reference_count": np.full((n, 3), 0.01),
            "actual_budget_over_eligible_reference_count": np.full((n, 3), 0.02),
            "top15_source_distance_excess": np.full((n, 15), offset),
            "budget_labels": np.array(["B15", "B250", "B2000"]),
        }
        array_refs = {}
        for name, array in arrays.items():
            path = score_dir / f"{name}.npy"
            np.save(path, array)
            array_refs[name] = path.name
        summary = {
            "arrays": array_refs, "budgets": [15, 250, 2000],
            "comparison_identity": {**identity_base, "method": method,
                                     "dataset_id": "synthetic", "role_manifest_id": "roles-v1"},
                "identity": {"config": {"user": {"dataset_id": "synthetic",
                    "role_manifest_id": "roles-v1"}},
                    "input_sha256": {str(manifest_path): manifest_sha}},
                "source_role_identity": {"manifest_id": "roles-v1",
                    "manifest_path": str(manifest_path), "manifest_sha256": manifest_sha,
                    "reference_roles": [{"role": "train_512k", "rows_path": str(ref_rows_path),
                        "rows_sha256": _sha(ref_rows_path), "ids_path": str(ref_ids_path),
                        "ids_sha256": _sha(ref_ids_path), "rows": 16}]},
        }
        summary_path = score_dir / "summary.json"
        summary_path.write_text(json.dumps(summary))
        summaries.append({"method": method, "summary_path": str(summary_path),
                          "summary_sha256": _sha(summary_path),
                          "arrays_sha256": {name: _sha(score_dir / filename)
                                            for name, filename in array_refs.items()},
                          "training_rows": 512000, "query_role": "dev_queries",
                          "reference_panel": "ref-train-512k", "query_ids_path": str(ids_path),
                          "query_groups_path": str(groups_path),
                          "query_groups_sha256": _sha(groups_path)})

    spec = {
        "reporting_registration_path": str(registration_path),
        "reporting_registration_sha256": registration_sha,
        "role_manifest_path": str(manifest_path), "role_manifest_sha256": manifest_sha,
        "role_manifest_id": "roles-v1", "dataset_id": "synthetic",
        "role_audit_receipt_path": str(audit_path), "role_audit_receipt_sha256": _sha(audit_path),
        "source_identity": {"id": "source-v1"},
        "reporter_code_sha256": {
            str(path.resolve()): _sha(path)
            for path in (
                Path(__import__("experiments.benchmark_20261019.batch_report", fromlist=["__file__"]).__file__),
                Path(__import__("experiments.benchmark_20261019.report", fromlist=["__file__"]).__file__),
                Path(__import__("experiments.benchmark_20261019.metrics", fromlist=["__file__"]).__file__),
            )
        },
        "cohort_labels_path": str(labels_path), "cohort_receipt_path": str(labels_receipt_path),
        "cohort_receipt_sha256": _sha(labels_receipt_path), "cohort_labels_sha256": _sha(labels_path),
        "query_role_rows_path": str(rows_path), "output_dir": str(tmp_path / "reports"),
        "scores": summaries,
        "planned_cells": [{"training_rows": 512000, "method": method,
                           "query_role": "dev_queries", "reference_panel": "ref-train-512k"}
                          for method in ("N2", "U2-d")],
    }
    spec_path = tmp_path / "batch-spec.json"
    spec_path.write_text(json.dumps(spec))
    result = run_report_batch(spec_path)
    assert result["status"] == "complete"
    assert result["all_planned_executed"] is True
    assert len(result["planned_cells"]) == 2
    comparisons = json.loads(Path(result["paired_comparisons_path"]).read_text())
    assert len(comparisons) == 3
    assert comparisons[0]["uncertainty"]["resampling_unit"] == "family"
    assert comparisons[0]["uncertainty"]["query_count"] == n
    assert comparisons[0]["uncertainty"]["family_count"] == n - 1
    cohort_rows = comparisons[0]["cohort_comparisons"]
    assert {row["cohort"]: row["status"] for row in cohort_rows} == {
        "field-a": "scored", "unknown": "unsupported_unknown"}
    with pytest.raises(FileExistsError, match="already exists"):
        run_report_batch(spec_path)


@pytest.mark.parametrize("path_key,sha_key", [
    ("ids_path", "ids_sha256"),
    ("query_ids", "query_ids_sha256"),
    ("query_ids_path", "query_ids_sha256"),
])
def test_fitted_prefix_receipt_schema_variants_still_require_exact_binding(tmp_path, path_key, sha_key):
    ids_path = tmp_path / "prefix.ids.npy"
    np.save(ids_path, np.arange(4096, dtype=np.uint32))
    ids_sha = _sha(ids_path)
    receipt = {path_key: str(ids_path), sha_key: ids_sha, "prefix_rows": 4096,
               "role_manifest_sha256": "manifest-sha"}
    assert _prefix_ids_binding(receipt, ids_path.resolve(), ids_sha, "manifest-sha")
    assert not _prefix_ids_binding(receipt, ids_path.resolve(), "wrong-sha", "manifest-sha")
    assert not _prefix_ids_binding(receipt, ids_path.resolve(), ids_sha, "other-manifest")
    receipt["prefix_rows"] = 4095
    assert not _prefix_ids_binding(receipt, ids_path.resolve(), ids_sha, "manifest-sha")


def test_real_score_shape_fitted_gaps_keep_all_six_labels_once_per_cell(tmp_path):
    labels = np.array(["B15", "B250", "B2000", "fraction_0.01pct",
                       "fraction_0.1pct", "fraction_1pct"])
    budgets = np.array([15, 250, 2000])
    loaded = {}
    for method in ("N2", "U2-d"):
        for panel in ("ref-train-512k", "ref_heldout_1000000", "train_union_proj_3x"):
            for role, offset in (("dev_queries", 0.0), ("fitted_train_prefix4096", 0.1)):
                summary = tmp_path / f"{method}-{panel}-{role}.json"
                summary.write_text("{}\n")
                recall = np.full((4096, 6), 0.2 + offset)
                result = {"budgets": budgets, "budget_labels": labels,
                          "recall": recall}
                key = (524288, method, role, panel)
                loaded[key] = (result, None, None, summary)
    gaps = _fitted_descriptive_gaps(loaded)
    assert len(gaps) == 6
    assert len({(row["training_rows"], row["method"], row["reference_panel"])
                for row in gaps}) == 6
    for gap in gaps:
        assert set(gap["budgets"]) == set(labels.tolist())
        assert all(np.isclose(value["fitted_minus_dev_percentage_points"], 10.0)
                   for value in gap["budgets"].values())


def test_relative_query_role_rows_resolve_from_manifest_parent(tmp_path):
    roles = tmp_path / "roles-rowwise-v2"
    roles.mkdir()
    manifest = roles / "manifest.json"
    manifest.write_text("{}\n")
    expected = roles / "dev_queries.source_rows.i64.npy"
    np.save(expected, np.arange(4, dtype=np.int64))
    assert _role_path("dev_queries.source_rows.i64.npy", manifest) == expected.resolve()


def test_legacy_panel_aliases_require_exact_manifest_role_order_and_hashes(tmp_path):
    manifest_path = tmp_path / "manifest.json"
    roles = {}
    for role, count in (("ref_heldout", 5), ("train_512k", 7), ("proj_1m", 11)):
        rows_path, ids_path = tmp_path / f"{role}.rows.npy", tmp_path / f"{role}.ids.npy"
        np.save(rows_path, np.arange(count, dtype=np.int64))
        np.save(ids_path, np.arange(count, dtype=np.uint32))
        roles[role] = {"role": role, "rows_path": str(rows_path.resolve()), "rows_sha256": _sha(rows_path),
                       "ids_path": str(ids_path.resolve()), "ids_sha256": _sha(ids_path),
                       "rows": count}
    manifest = {
        "role_arrays": {role: info["rows_path"] for role, info in roles.items()},
        "role_id_arrays": {role: info["ids_path"] for role, info in roles.items()},
        "role_array_sha256": {role: info["rows_sha256"] for role, info in roles.items()},
        "role_id_sha256": {role: info["ids_sha256"] for role, info in roles.items()},
        "role_sizes": {role: info["rows"] for role, info in roles.items()},
    }
    manifest_path.write_text(json.dumps(manifest))
    assert _canonical_report_panel("ref-heldout", {"reference_roles": [roles["ref_heldout"]]},
                                   manifest, manifest_path) == "ref_heldout_1000000"
    assert _canonical_report_panel("3x-train-512k", {"reference_roles": [roles["train_512k"],
                                                                          roles["proj_1m"]]},
                                   manifest, manifest_path) == "train_union_proj_3x"
    with pytest.raises(ValueError, match="registered ordered source-role set"):
        _canonical_report_panel("3x-train-512k", {"reference_roles": [roles["proj_1m"],
                                                                        roles["train_512k"]]},
                                manifest, manifest_path)
    substituted = dict(roles["ref_heldout"], ids_sha256="0" * 64)
    with pytest.raises(ValueError, match="differs from its audited manifest binding"):
        _canonical_report_panel("ref-heldout", {"reference_roles": [substituted]},
                                manifest, manifest_path)


@pytest.mark.parametrize("dtype", [np.uint32, np.uint64])
def test_ordered_id_digest_matches_scorer_int64_for_wide_role_files(dtype):
    values = np.array([0, 17, 2**32 - 1] if dtype is np.uint32
                      else [0, 2**32 + 17, 2**40 + 123], dtype=dtype)
    assert _ordered_ids_digest(values) == array_sha256(values.astype(np.int64))
    # The artifact byte digest is distinct and continues to bind the exact
    # uint32/uint64 file representation independently of ordered-value identity.
    assert _sha_from_array(values) != _sha_from_array(values.astype(np.int64))


def _sha_from_array(values):
    import hashlib
    import json
    contiguous = np.ascontiguousarray(values)
    digest = hashlib.sha256()
    digest.update(str(contiguous.dtype).encode())
    digest.update(json.dumps(contiguous.shape).encode())
    digest.update(memoryview(contiguous).cast("B"))
    return digest.hexdigest()
