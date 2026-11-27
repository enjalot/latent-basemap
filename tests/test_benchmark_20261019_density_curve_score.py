import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from experiments.benchmark_20261019 import density_curve_score as density_score
from experiments.benchmark_20261019 import map_rank_tree, metrics
from experiments.benchmark_20261019.truth import build_truth


def _json(path: Path, value: dict) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, sort_keys=True) + "\n")
    return path


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_review_bundle_binds_fit_coordinates_and_projection_reviews(tmp_path):
    manifest_id = "a" * 64
    method_id = "U2-d"
    manifest_data = {"dataset_id": "synthetic", "manifest_id": manifest_id,
                     "role_sizes": {"train_2m": 2_000_000, "dev_queries": 4, "proj_4m": 4},
                     "role_arrays": {}, "role_array_sha256": {},
                     "role_id_arrays": {}, "role_id_sha256": {}}
    for role in ("dev_queries", "proj_4m"):
        rows_path = tmp_path / f"{role}.rows.npy"
        np.save(rows_path, np.arange(4, dtype=np.int64), allow_pickle=False)
        manifest_data["role_arrays"][role] = str(rows_path)
        manifest_data["role_array_sha256"][role] = _sha(rows_path)
        ids_path = tmp_path / f"{role}.ids.npy"
        np.save(ids_path, np.arange(4, dtype=np.int64), allow_pickle=False)
        manifest_data["role_id_arrays"][role] = str(ids_path)
        manifest_data["role_id_sha256"][role] = _sha(ids_path)
    manifest_path = _json(tmp_path / "manifest.json", manifest_data)
    manifest_data["role_id_arrays"] = {k: str(Path(v).resolve())
                                       for k, v in manifest_data["role_id_arrays"].items()}
    manifest = json.loads(manifest_path.read_text())
    audit_path = _json(tmp_path / "audit.json", {"status": "passed"})
    audit = json.loads(audit_path.read_text())
    fit_path = _json(tmp_path / "fit.json", {
        "status": "complete", "training_size": 2_000_000, "dimension": 2,
        "method": method_id, "role_manifest_id": manifest_id,
        "role_manifest_sha256": _sha(manifest_path),
        "dataset": "synthetic-run", "config_path": str(tmp_path / "fit-spec.json"),
        "umap_source_identity": {"version": "0.6.0"},
        "graph_receipt_path": str(tmp_path / "graph.json"),
        "graph_receipt_sha256": "e" * 64, "coordinates": {"train": {"path": "unused"}},
    })
    fit_sha = _sha(fit_path)
    fit_spec_path = _json(tmp_path / "fit-spec.json", {
        "dataset": "synthetic-run", "method": method_id, "dimension": 2,
        "role_manifest_path": str(manifest_path), "role_manifest_id": manifest_id,
        "role_manifest_sha256": _sha(manifest_path),
        "roles": {
            "dev_queries": {"manifest_role": "dev_queries", "rows": 4,
                            "ids": manifest_data["role_id_arrays"]["dev_queries"],
                            "store_rows": manifest_data["role_arrays"]["dev_queries"]},
            "projection": {"manifest_role": "proj_4m", "rows": 4,
                           "ids": manifest_data["role_id_arrays"]["proj_4m"],
                           "store_rows": manifest_data["role_arrays"]["proj_4m"]},
        },
    })
    fit_review_path = _json(tmp_path / "fit-review.json", {
        "schema": "benchmark-manager-umap-fit-review-v1", "status": "passed",
        "failures": [], "sealed_test_values_read": False,
        "dataset": "synthetic", "method": method_id, "training_size": 2_000_000,
        "dimension": 2,
        "fit_spec": {"path": str(fit_spec_path), "sha256": _sha(fit_spec_path)},
        "fit_receipt": {"path": str(fit_path), "sha256": fit_sha},
        "role_audit": {"path": str(audit_path), "sha256": _sha(audit_path)},
        "checked_files": {str(manifest_path): _sha(manifest_path)},
    })
    projection_coords = {}
    projection_path = tmp_path / "projection.json"
    for role in ("dev_queries", "proj_4m"):
        coord_path = tmp_path / f"{role}.coords.npy"
        np.save(coord_path, np.zeros((4, 2), dtype=np.float32), allow_pickle=False)
        projection_coords[role] = {"path": str(coord_path), "sha256": _sha(coord_path)}
    projection_path = _json(tmp_path / "projection.json", {
        "status": "complete", "projection_only": True, "dataset": "synthetic-run",
        "fit_receipt_path": str(fit_path), "fit_receipt_sha256": fit_sha,
        "role_manifest_id": manifest_id, "role_manifest_sha256": _sha(manifest_path),
        "training_size": 2_000_000, "dimension": 2, "method": method_id,
        "projection_roles": {"dev_queries": projection_coords["dev_queries"],
                             "projection": projection_coords["proj_4m"]},
    })
    id_entries = {role: {"path": manifest["role_id_arrays"][role],
                         "sha256": manifest["role_id_sha256"][role]}
                  for role in ("dev_queries", "proj_4m")}
    coordinate_review_path = _json(tmp_path / "coordinate-review.json", {
        "schema": "benchmark-manager-density-coordinate-review-v1", "status": "passed",
        "failures": [], "source_vectors_read": False,
        "dataset_id": "synthetic", "method_id": method_id,
        "training_rows": 2_000_000,
        "manifest": {"path": str(manifest_path), "sha256": _sha(manifest_path)},
        "role_audit": {"path": str(audit_path), "sha256": _sha(audit_path)},
        "fit_receipt": {"path": str(fit_path), "sha256": fit_sha},
        "projection_receipt": {"path": str(projection_path), "sha256": _sha(projection_path)},
        "query_role": "dev_queries", "query_ids": id_entries["dev_queries"],
        "projection_ids": id_entries["proj_4m"],
        "coordinates": projection_coords,
    })
    bundle_data = {
        "schema": "benchmark-density-score-input-bundle-v1", "status": "passed",
        "failures": [], "dataset_id": "synthetic", "manifest_id": manifest_id,
        "manifest": {"path": str(manifest_path), "sha256": _sha(manifest_path)},
        "training_rows": 2_000_000, "method_id": method_id, "dimension": 2,
        "fit_receipt": {"path": str(fit_path), "sha256": fit_sha},
        "fit_review": {"path": str(fit_review_path), "sha256": _sha(fit_review_path)},
        "projection_receipt": {"path": str(projection_path), "sha256": _sha(projection_path)},
        "coordinate_review": {"path": str(coordinate_review_path),
                              "sha256": _sha(coordinate_review_path)},
        "query_ids": id_entries["dev_queries"], "projection_ids": id_entries["proj_4m"],
    }
    bundle = _json(tmp_path / "review-bundle.json", bundle_data)
    result = density_score._validate_review_bundle(
        bundle, manifest_path=manifest_path, manifest=manifest,
        audit_path=audit_path, audit=audit, training_rows=2_000_000,
        method_id=method_id, query_role="dev_queries")
    assert result["sha256"] == _sha(bundle)
    assert result["fit_receipt"]["sha256"] == fit_sha
    assert result["coordinates"]["projection"]["path"] == projection_coords["proj_4m"]["path"]

    with pytest.raises(ValueError, match="does not match"):
        density_score._validate_review_bundle(
            bundle, manifest_path=manifest_path, manifest=manifest,
            audit_path=audit_path, audit=audit, training_rows=524_288,
            method_id=method_id, query_role="dev_queries")

    # Missing model metadata is rejected; no caller-value defaults may make an
    # unrelated review pass.
    bad_fit = json.loads(fit_path.read_text())
    del bad_fit["role_manifest_sha256"]
    Path(fit_path).write_text(json.dumps(bad_fit, sort_keys=True) + "\n")
    bundle_data["fit_receipt"]["sha256"] = _sha(fit_path)
    bad_bundle = _json(tmp_path / "bad-review-bundle.json", bundle_data)
    # Update the paired fit review too, proving failure comes from missing
    # canonical fit metadata rather than merely a stale path binding.
    fit_review = json.loads(fit_review_path.read_text())
    fit_review["fit_receipt"]["sha256"] = _sha(fit_path)
    Path(fit_review_path).write_text(json.dumps(fit_review, sort_keys=True) + "\n")
    bundle_data["fit_review"]["sha256"] = _sha(fit_review_path)
    bad_bundle = _json(tmp_path / "bad-review-bundle.json", bundle_data)
    with pytest.raises(ValueError, match="lacks canonical"):
        density_score._validate_review_bundle(
            bad_bundle, manifest_path=manifest_path, manifest=manifest,
            audit_path=audit_path, audit=audit, training_rows=2_000_000,
            method_id=method_id, query_role="dev_queries")


def test_sealed_review_bundle_requires_matching_authorized_inference_gate(tmp_path):
    manifest_id = "c" * 64
    method_id = "U2-d"
    roles = ("dev_queries", "test_queries", "proj_4m")
    manifest = {"dataset_id": "synthetic", "manifest_id": manifest_id,
                "role_sizes": {"dev_queries": 2, "test_queries": 2, "proj_4m": 4},
                "role_arrays": {}, "role_array_sha256": {},
                "role_id_arrays": {}, "role_id_sha256": {}}
    for index, role in enumerate(roles):
        rows = np.arange(index * 4, index * 4 + (4 if role == "proj_4m" else 2), dtype=np.int64)
        ids = rows + 100
        for suffix, values, section, hashes in (
                ("rows", rows, "role_arrays", "role_array_sha256"),
                ("ids", ids, "role_id_arrays", "role_id_sha256")):
            path = tmp_path / f"{role}.{suffix}.npy"
            np.save(path, values, allow_pickle=False)
            manifest[section][role] = str(path)
            manifest[hashes][role] = _sha(path)
    manifest_path = _json(tmp_path / "manifest.json", manifest)
    audit_path = _json(tmp_path / "audit.json", {"status": "passed"})
    run_label = "synthetic-rowwise-2m-U2-d"
    fit_path = _json(tmp_path / "fit.json", {
        "status": "complete", "training_size": 2_000_000, "dimension": 2,
        "method": method_id, "role_manifest_id": manifest_id,
        "role_manifest_sha256": _sha(manifest_path), "dataset": run_label,
        "config_path": str(tmp_path / "fit-spec.json"),
        "umap_source_identity": {"version": "0.6.0"},
        "graph_receipt_path": str(tmp_path / "graph.json"),
        "graph_receipt_sha256": "d" * 64, "coordinates": {"train": {"path": "unused"}},
    })
    fit_sha = _sha(fit_path)
    fit_spec_path = _json(tmp_path / "fit-spec.json", {
        "dataset": run_label, "method": method_id, "dimension": 2,
        "role_manifest_path": str(manifest_path), "role_manifest_id": manifest_id,
        "role_manifest_sha256": _sha(manifest_path),
        "roles": {
            "dev_queries": {"manifest_role": "dev_queries", "rows": 2,
                            "ids": manifest["role_id_arrays"]["dev_queries"],
                            "store_rows": manifest["role_arrays"]["dev_queries"]},
            "test_queries": {"manifest_role": "test_queries", "rows": 2,
                              "ids": manifest["role_id_arrays"]["test_queries"],
                              "store_rows": manifest["role_arrays"]["test_queries"]},
            "projection": {"manifest_role": "proj_4m", "rows": 4,
                           "ids": manifest["role_id_arrays"]["proj_4m"],
                           "store_rows": manifest["role_arrays"]["proj_4m"]},
        },
    })
    fit_review_path = _json(tmp_path / "fit-review.json", {
        "schema": "benchmark-manager-umap-fit-review-v1", "status": "passed",
        "failures": [], "sealed_test_values_read": False,
        "dataset": "synthetic", "method": method_id, "training_size": 2_000_000,
        "dimension": 2, "fit_spec": {"path": str(fit_spec_path), "sha256": _sha(fit_spec_path)},
        "fit_receipt": {"path": str(fit_path), "sha256": fit_sha},
        "role_audit": {"path": str(audit_path), "sha256": _sha(audit_path)},
        "checked_files": {str(manifest_path): _sha(manifest_path)},
    })
    coords = {}
    for key, rows in (("dev", 2), ("test", 2), ("proj", 4)):
        path = tmp_path / f"{key}.coords.npy"
        np.save(path, np.zeros((rows, 2), dtype=np.float32), allow_pickle=False)
        coords[key] = {"path": str(path), "sha256": _sha(path)}
    projection_path = _json(tmp_path / "projection.json", {
        "status": "complete", "projection_only": True, "dataset": run_label,
        "fit_receipt_path": str(fit_path), "fit_receipt_sha256": fit_sha,
        "role_manifest_id": manifest_id, "role_manifest_sha256": _sha(manifest_path),
        "training_size": 2_000_000, "dimension": 2, "method": method_id,
        "projection_roles": {"dev_queries": coords["dev"], "projection": coords["proj"]},
    })
    fit_review_binding = {"path": str(fit_review_path), "sha256": _sha(fit_review_path)}
    manager_review_path = _json(tmp_path / "inference-input-review.json", {
        "status": "passed", "failures": [], "test_values_opened": False,
        "fit_review": fit_review_binding,
    })
    gate_path = _json(tmp_path / "inference-gate.json", {
        "schema": "benchmark-sealed-test-gate-v1", "status": "authorized",
        "issued_by": "/root", "stage": "frozen_evaluation",
        "manager_input_review": {"path": str(manager_review_path), "sha256": _sha(manager_review_path)},
        "grants": [{
            "id": "synthetic-inference", "purpose": "inference", "dataset": "synthetic",
            "context": {"method": method_id, "training_size": 2_000_000},
            "role_manifest": {"path": str(manifest_path), "sha256": _sha(manifest_path)},
            "role_audit": {"path": str(audit_path), "sha256": _sha(audit_path)},
            "query_selector": {"path": manifest["role_arrays"]["test_queries"],
                               "sha256": manifest["role_array_sha256"]["test_queries"]},
            "query_ids": {"path": manifest["role_id_arrays"]["test_queries"],
                          "sha256": manifest["role_id_sha256"]["test_queries"]},
            "artifacts": {}, "code": [],
        }],
    })
    inference_gate = {"path": str(gate_path), "sha256": _sha(gate_path),
                      "grant_id": "synthetic-inference", "purpose": "inference",
                      "dataset": "synthetic", "context": {"method": method_id,
                                                              "training_size": 2_000_000},
                      "role_manifest_sha256": _sha(manifest_path),
                      "test_query_selector_sha256": manifest["role_array_sha256"]["test_queries"],
                      "test_query_ids_sha256": manifest["role_id_sha256"]["test_queries"]}
    inference_path = _json(tmp_path / "test-inference.json", {
        "schema": "benchmark-umap-test-insertion-v2", "status": "complete",
        "purpose": "inference", "dataset": "synthetic", "fit_dataset": run_label,
        "method": method_id, "method_id": method_id, "dimension": 2,
        "training_size": 2_000_000, "training_rows": 2_000_000,
        "fit_receipt_path": str(fit_path), "fit_receipt_sha256": fit_sha,
        "fit_spec_path": str(fit_spec_path), "fit_spec_sha256": _sha(fit_spec_path),
        "projection_qualification_receipt_path": str(projection_path),
        "projection_qualification_receipt_sha256": _sha(projection_path),
        "test_gate": inference_gate,
        "test_selector_path": manifest["role_arrays"]["test_queries"],
        "test_selector_sha256": manifest["role_array_sha256"]["test_queries"],
        "test_ids_path": manifest["role_id_arrays"]["test_queries"],
        "test_ids_sha256": manifest["role_id_sha256"]["test_queries"],
        "inference_roles": {"test_queries": {
            "coordinates": {**coords["test"], "shape": [2, 2], "dtype": "float32"},
            "ids_path": manifest["role_id_arrays"]["test_queries"],
            "ids_sha256": manifest["role_id_sha256"]["test_queries"], "rows": 2}},
    })
    id_bindings = {
        "query_ids": {"path": manifest["role_id_arrays"]["test_queries"],
                      "sha256": manifest["role_id_sha256"]["test_queries"]},
        "projection_ids": {"path": manifest["role_id_arrays"]["proj_4m"],
                            "sha256": manifest["role_id_sha256"]["proj_4m"]},
    }
    coordinate_review_path = _json(tmp_path / "coordinate-review.json", {
        "schema": "benchmark-manager-density-coordinate-review-v1", "status": "passed",
        "failures": [], "source_vectors_read": False, "dataset_id": "synthetic",
        "method_id": method_id, "training_rows": 2_000_000,
        "manifest": {"path": str(manifest_path), "sha256": _sha(manifest_path)},
        "role_audit": {"path": str(audit_path), "sha256": _sha(audit_path)},
        "fit_receipt": {"path": str(fit_path), "sha256": fit_sha},
        "projection_receipt": {"path": str(projection_path), "sha256": _sha(projection_path)},
        "test_inference_receipt": {"path": str(inference_path), "sha256": _sha(inference_path)},
        "query_role": "test_queries", "query_ids": id_bindings["query_ids"],
        "projection_ids": id_bindings["projection_ids"],
        "coordinates": {"test_queries": coords["test"], "proj_4m": coords["proj"]},
    })
    bundle_path = _json(tmp_path / "bundle.json", {
        "schema": "benchmark-density-score-input-bundle-v1", "status": "passed",
        "failures": [], "dataset_id": "synthetic", "manifest_id": manifest_id,
        "manifest": {"path": str(manifest_path), "sha256": _sha(manifest_path)},
        "training_rows": 2_000_000, "method_id": method_id, "dimension": 2,
        "fit_receipt": {"path": str(fit_path), "sha256": fit_sha},
        "fit_review": fit_review_binding,
        "projection_receipt": {"path": str(projection_path), "sha256": _sha(projection_path)},
        "test_inference_receipt": {"path": str(inference_path), "sha256": _sha(inference_path)},
        "coordinate_review": {"path": str(coordinate_review_path),
                              "sha256": _sha(coordinate_review_path)},
        "query_ids": id_bindings["query_ids"], "projection_ids": id_bindings["projection_ids"],
    })
    result = density_score._validate_review_bundle(
        bundle_path, manifest_path=manifest_path, manifest=manifest,
        audit_path=audit_path, audit={"status": "passed"}, training_rows=2_000_000,
        method_id=method_id, query_role="test_queries")
    assert result["test_inference_receipt"]["sha256"] == _sha(inference_path)
    assert result["coordinates"]["query"]["path"] == coords["test"]["path"]

    changed_gate = json.loads(gate_path.read_text())
    changed_gate["grants"][0]["query_ids"]["sha256"] = "f" * 64
    Path(gate_path).write_text(json.dumps(changed_gate, sort_keys=True) + "\n")
    with pytest.raises(ValueError, match="inference gate file binding changed"):
        density_score._validate_review_bundle(
            bundle_path, manifest_path=manifest_path, manifest=manifest,
            audit_path=audit_path, audit={"status": "passed"}, training_rows=2_000_000,
            method_id=method_id, query_role="test_queries")


def test_test_score_preflights_all_three_gates_and_actual_panel_truth(tmp_path, monkeypatch):
    manifest_path = tmp_path / "manifest.json"
    role_rows = tmp_path / "test.rows.npy"
    role_ids = tmp_path / "test.ids.npy"
    np.save(role_rows, np.arange(4, dtype=np.int64), allow_pickle=False)
    np.save(role_ids, np.arange(100, 104, dtype=np.int64), allow_pickle=False)
    manifest_data = {"manifest_id": "a" * 64, "dataset_id": "synthetic",
                     "role_arrays": {"test_queries": str(role_rows)},
                     "role_array_sha256": {"test_queries": _sha(role_rows)},
                     "role_id_arrays": {"test_queries": str(role_ids)},
                     "role_id_sha256": {"test_queries": _sha(role_ids)}}
    manifest_path.write_text(json.dumps(manifest_data, sort_keys=True) + "\n")
    role_audit_path = _json(tmp_path / "role-audit.json", {
        "status": "passed", "manifest_sha256": _sha(manifest_path)})
    freeze_path = _json(tmp_path / "freeze.json", {"status": "frozen"})
    common_paths = {}
    for name in ("query_coordinates", "query_ids", "projection_coordinates",
                 "projection_ids", "coordinate_receipt", "review_bundle", "role_audit",
                 "test_inference_receipt", "test_inference_gate", "truth_metadata"):
        path = tmp_path / f"{name}.bin"
        path.write_bytes(name.encode())
        common_paths[name] = path
    common_paths["role_audit"] = role_audit_path
    called = []

    def fake_require(spec, **kwargs):
        called.append((spec["test_gate_grant"], kwargs["context"], kwargs["artifacts"]))
        return {"grant_id": spec["test_gate_grant"]}

    monkeypatch.setattr(density_score, "require_test_gate", fake_require)
    gates = {}
    for count in density_score.density_curve_truth.REFERENCE_PREFIX_COUNTS:
        panel = f"proj_4m_prefix_{count}"
        truth_dir = tmp_path / f"truth-{count}"
        truth_dir.mkdir()
        _json(truth_dir / "truth.json", {
            "schema": "benchmark-density-curve-truth-v1", "dataset_id": "synthetic",
            "manifest_id": "a" * 64, "query_role": "test_queries",
            "reference_panel": panel, "reference_count": count,
            "truth_is_shared_across_methods": True,
        })
        gate = _json(tmp_path / f"gate-{count}.json", {
            "schema": "benchmark-sealed-test-gate-v1", "status": "authorized",
            "issued_by": "/root", "stage": "frozen_evaluation",
            "policy": {"prior_sealed_roles_remain_excluded": True,
                       "no_recipe_selection_from_test": True,
                       "report_all_registered_completed": True},
            "freeze": {"path": str(freeze_path), "sha256": _sha(freeze_path)},
            "grants": [{"id": panel, "purpose": "score", "dataset": "synthetic",
                        "context": {"method": "U2-d", "training_size": 2_000_000,
                                    "reference_panel": panel},
                        "role_manifest": {"path": str(manifest_path),
                                          "sha256": _sha(manifest_path)},
                        "role_audit": {"path": str(role_audit_path),
                                       "sha256": _sha(role_audit_path)},
                        "query_selector": {"path": str(role_rows), "sha256": _sha(role_rows)},
                        "query_ids": {"path": str(role_ids), "sha256": _sha(role_ids)},
                        "artifacts": {name: {} for name in (set(common_paths) | {
                            "truth_offsets", "truth_ids_array", "truth_weights",
                            "truth_eligible_counts", "truth_cutoff"})},
                        "code": [{"path": str(freeze_path), "sha256": _sha(freeze_path)}]}],
        })
        gates[panel] = {"test_gate_path": str(gate), "test_gate_sha256": _sha(gate),
                        "test_gate_grant": panel, "truth_dir": str(truth_dir)}
    receipts = density_score._test_gate_preflight(
        gates, dataset_id="synthetic", method_id="U2-d",
        manifest_path=manifest_path, manifest_id="a" * 64,
        artifact_paths=common_paths)
    assert len(called) == 3
    assert set(receipts) == set(gates)
    for panel, context, artifacts in called:
        assert context["reference_panel"] == panel
        assert artifacts["truth_metadata"] == str(Path(gates[panel]["truth_dir"]) / "truth.json")

    called.clear()
    final_panel = f"proj_4m_prefix_{density_score.density_curve_truth.REFERENCE_PREFIX_COUNTS[-1]}"
    bad = json.loads(Path(gates[final_panel]["test_gate_path"]).read_text())
    bad["grants"][0]["context"]["training_size"] = 524_288
    bad_path = _json(tmp_path / "bad-last-gate.json", bad)
    gates[final_panel]["test_gate_path"] = str(bad_path)
    gates[final_panel]["test_gate_sha256"] = _sha(bad_path)
    with pytest.raises(ValueError, match="wrong purpose, context, or artifacts"):
        density_score._test_gate_preflight(
            gates, dataset_id="synthetic", method_id="U2-d",
            manifest_path=manifest_path, manifest_id="a" * 64,
            artifact_paths=common_paths)
    assert called == []

    target = f"proj_4m_prefix_{density_score.density_curve_truth.REFERENCE_PREFIX_COUNTS[0]}"
    with pytest.raises(ValueError, match="differs from the current panel grant"):
        density_score._check_current_panel_truth_dir(
            tmp_path / "some-other-truth", gates, target)


def test_tree_rank_adapter_matches_exhaustive_witnesses_and_metric_arrays():
    rng = np.random.default_rng(90)
    query_map = rng.normal(size=(4, 2)).astype(np.float32)
    reference_map = rng.normal(size=(24, 2)).astype(np.float32)
    query_ids = np.arange(100, 104, dtype=np.int64)
    reference_ids = np.arange(1000, 1024, dtype=np.int64)
    source_query = rng.normal(size=(4, 3)).astype(np.float32)
    source_reference = rng.normal(size=(24, 3)).astype(np.float32)
    truth = build_truth(source_query, source_reference, query_ids, reference_ids,
                        "squared_l2", k=15)
    rank = map_rank_tree.exact_map_rank_tree(
        query_map, reference_map, query_ids, reference_ids, truth,
        dense_chunk_rows=8)
    witnesses = density_score._exhaustive_scalar_witnesses(
        query_map, reference_map, query_ids, reference_ids, truth, rank,
        witness_count=4)
    assert witnesses["passed"] is True and witnesses["query_count"] == 4
    scored = metrics.score_exact(
        query_map, reference_map, query_ids, reference_ids, truth,
        budgets=metrics.PRIMARY_BUDGETS, scaled_fractions=metrics.SCALED_FRACTIONS,
        rank_result=rank, comparison_identity={"method_id": "synthetic"})
    assert scored["recall"].shape == (4, len(metrics.PRIMARY_BUDGETS) + len(metrics.SCALED_FRACTIONS))
    assert np.all(scored["recall"] <= scored["coverage"][:, None] + 1e-12)
    assert scored["comparison_identity"]["method_id"] == "synthetic"

    corrupted = dict(rank)
    corrupted["rank_strictly_closer"] = np.array(rank["rank_strictly_closer"], copy=True)
    corrupted["rank_strictly_closer"][0] += 1
    with pytest.raises(AssertionError, match="exhaustive FP64 witness"):
        density_score._exhaustive_scalar_witnesses(
            query_map, reference_map, query_ids, reference_ids, truth, corrupted,
            witness_count=4)


def test_tiny_public_score_adapter_plumbs_receipts_truth_source_and_arrays(tmp_path, monkeypatch):
    from experiments.benchmark_20261019 import density_curve_truth
    from experiments.benchmark_20261019.truth import build_truth, save_truth

    monkeypatch.setattr(density_curve_truth, "REFERENCE_PREFIX_COUNTS", (4, 8, 16))
    monkeypatch.setattr(density_curve_truth, "_registration", lambda: {"synthetic": True})
    manifest_id = "b" * 64
    method_id = "U2-d"
    query_role = "dev_queries"
    query_ids = np.arange(10, 14, dtype=np.int64)
    reference_ids = np.arange(100, 116, dtype=np.int64)
    query_rows = np.arange(4, dtype=np.int64)
    reference_rows = np.arange(4, 20, dtype=np.int64)
    paths = {}
    arrays = {}
    for role, rows, ids in (("dev_queries", query_rows, query_ids),
                            ("test_queries", query_rows + 20, query_ids + 1000),
                            ("proj_4m", reference_rows, reference_ids)):
        arrays[role] = (rows, ids)
        for suffix, values in (("rows", rows), ("ids", ids)):
            path = tmp_path / f"{role}.{suffix}.npy"
            np.save(path, values, allow_pickle=False)
            paths[(role, suffix)] = path
    manifest_data = {
        "dataset_id": "synthetic-density-score", "manifest_id": manifest_id,
        "source": {"metric": "squared_l2", "shape": [20, 3], "dtype": "<f4"},
        "role_sizes": {"train_2m": 2_000_000, "dev_queries": 4,
                       "test_queries": 4, "proj_4m": 16},
        "role_arrays": {role: str(paths[(role, "rows")]) for role in arrays},
        "role_id_arrays": {role: str(paths[(role, "ids")]) for role in arrays},
        "role_array_sha256": {role: _sha(paths[(role, "rows")]) for role in arrays},
        "role_id_sha256": {role: _sha(paths[(role, "ids")]) for role in arrays},
    }
    manifest_path = _json(tmp_path / "score-manifest.json", manifest_data)
    manifest = json.loads(manifest_path.read_text())
    audit_path = _json(tmp_path / "score-audit.json", {"status": "passed"})
    audit_sha = _sha(audit_path)
    monkeypatch.setattr(density_curve_truth, "_validate_role_audit", lambda *a, **k: {
        "path": str(audit_path), "sha256": audit_sha,
        "manifest_id": manifest_id, "manifest_sha256": _sha(manifest_path)})
    monkeypatch.setattr(density_score.truth_roles, "validate_manifest", lambda *a, **k: None)

    rng = np.random.default_rng(123)
    query_source = rng.normal(size=(4, 3)).astype(np.float32)
    ref_source = rng.normal(size=(16, 3)).astype(np.float32)
    query_map = rng.normal(size=(4, 2)).astype(np.float32)
    projection_map = rng.normal(size=(16, 2)).astype(np.float32)
    coordinate_paths = {}
    for name, values in (("dev_coords", query_map), ("proj_coords", projection_map)):
        path = tmp_path / f"{name}.npy"
        np.save(path, values, allow_pickle=False)
        coordinate_paths[name] = path

    class Store:
        shape = (20, 3)
        dtype = np.dtype("float32")

        def __init__(self):
            self.values = np.vstack((query_source, ref_source)).astype(np.float32)

        def read_rows(self, rows, dtype=None):
            result = self.values[np.asarray(rows, dtype=np.int64)]
            return result.astype(dtype or self.dtype, copy=False)

        def release(self):
            pass

        def close(self):
            pass

    store = Store()
    monkeypatch.setattr(density_score.truth_roles, "_open_verified_source_store",
                        lambda *a, **k: (store, {"path": "synthetic-store", "sha256": "d" * 64}, None))

    def role_arrays(_path, _manifest, role):
        return (*arrays[role], paths[(role, "rows")], paths[(role, "ids")])

    monkeypatch.setattr(density_score.truth_roles, "_role_arrays", role_arrays)

    truth_dir = tmp_path / "dev-truth"
    truth = build_truth(query_source, ref_source, query_ids, reference_ids,
                        "squared_l2", k=15)
    saved = save_truth(truth, truth_dir)
    truth_meta = {
        **{key: value for key, value in truth.items()
           if key not in {"offsets", "ids", "weights", "eligible_counts", "cutoff"}},
        "schema": "benchmark-density-curve-truth-v1",
        "dataset_id": manifest["dataset_id"], "manifest_id": manifest_id,
        "manifest_file_sha256": _sha(manifest_path), "query_role": query_role,
        "query_role_rows_sha256": _sha(paths[("dev_queries", "rows")]),
        "query_role_ids_sha256": _sha(paths[("dev_queries", "ids")]),
        "query_order_sha256": density_curve_truth._hash_array(query_ids),
        "reference_role": "proj_4m", "reference_panel": "proj_4m_prefix_16",
        "reference_prefix_rows": 16,
        "reference_prefix_selection": {
            "selector_sha256": density_curve_truth._hash_array(reference_rows),
            "stable_ids_sha256": density_curve_truth._hash_array(reference_ids),
            "parent_selector_file_sha256": _sha(paths[("proj_4m", "rows")]),
            "parent_stable_ids_file_sha256": _sha(paths[("proj_4m", "ids")]),
        },
        "truth_is_shared_across_methods": True, "reference_count": 16,
        "source_metric": "squared_l2", "source_embedding_dtype": "float32",
        "cuda_receipt": {"global_scalar_witnesses": {"passed": True}},
    }
    truth_meta["files_sha256"] = saved["files_sha256"]
    _json(truth_dir / "truth.json", truth_meta)

    fit_path = _json(tmp_path / "fit.json", {
        "status": "complete", "training_size": 2_000_000, "dimension": 2,
        "method": method_id, "role_manifest_id": manifest_id,
        "role_manifest_sha256": _sha(manifest_path),
        "dataset": f"{manifest['dataset_id']}-rowwise-2m-U2-d",
        "config_path": str(tmp_path / "fit-spec.json"),
        "umap_source_identity": {"version": "0.6.0"},
        "graph_receipt_path": str(tmp_path / "graph.json"),
        "graph_receipt_sha256": "e" * 64, "coordinates": {"train": {"path": "unused"}},
    })
    fit_sha = _sha(fit_path)
    fit_spec_path = _json(tmp_path / "fit-spec.json", {
        "dataset": f"{manifest['dataset_id']}-rowwise-2m-U2-d",
        "method": method_id, "dimension": 2,
        "role_manifest_path": str(manifest_path), "role_manifest_id": manifest_id,
        "role_manifest_sha256": _sha(manifest_path),
        "roles": {
            "dev_queries": {"manifest_role": "dev_queries", "rows": 4,
                            "ids": manifest["role_id_arrays"]["dev_queries"],
                            "store_rows": manifest["role_arrays"]["dev_queries"]},
            "projection": {"manifest_role": "proj_4m", "rows": 16,
                           "ids": manifest["role_id_arrays"]["proj_4m"],
                           "store_rows": manifest["role_arrays"]["proj_4m"]},
        },
    })
    fit_review_path = _json(tmp_path / "fit-review.json", {
        "schema": "benchmark-manager-umap-fit-review-v1", "status": "passed",
        "failures": [], "sealed_test_values_read": False,
        "dataset": manifest["dataset_id"], "method": method_id,
        "training_size": 2_000_000, "dimension": 2,
        "fit_spec": {"path": str(fit_spec_path), "sha256": _sha(fit_spec_path)},
        "fit_receipt": {"path": str(fit_path), "sha256": fit_sha},
        "role_audit": {"path": str(audit_path), "sha256": audit_sha},
        "checked_files": {str(manifest_path): _sha(manifest_path)},
    })
    coord_binding = {
        "dev_queries": {"path": str(coordinate_paths["dev_coords"]),
                         "sha256": _sha(coordinate_paths["dev_coords"])},
        "proj_4m": {"path": str(coordinate_paths["proj_coords"]),
                    "sha256": _sha(coordinate_paths["proj_coords"])},
    }
    projection_path = _json(tmp_path / "projection.json", {
        "status": "complete", "projection_only": True,
        "dataset": f"{manifest['dataset_id']}-rowwise-2m-U2-d",
        "fit_receipt_path": str(fit_path), "fit_receipt_sha256": fit_sha,
        "role_manifest_id": manifest_id, "role_manifest_sha256": _sha(manifest_path),
        "training_size": 2_000_000, "dimension": 2, "method": method_id,
        "projection_roles": {"dev_queries": coord_binding["dev_queries"],
                             "projection": coord_binding["proj_4m"]},
    })
    id_binding = {
        "query_ids": {"path": str(paths[("dev_queries", "ids")]),
                       "sha256": _sha(paths[("dev_queries", "ids")])},
        "projection_ids": {"path": str(paths[("proj_4m", "ids")]),
                           "sha256": _sha(paths[("proj_4m", "ids")])},
    }
    coordinate_review_path = _json(tmp_path / "coordinate-review.json", {
        "schema": "benchmark-manager-density-coordinate-review-v1", "status": "passed",
        "failures": [], "source_vectors_read": False,
        "dataset_id": manifest["dataset_id"], "method_id": method_id,
        "training_rows": 2_000_000,
        "manifest": {"path": str(manifest_path), "sha256": _sha(manifest_path)},
        "role_audit": {"path": str(audit_path), "sha256": audit_sha},
        "fit_receipt": {"path": str(fit_path), "sha256": fit_sha},
        "projection_receipt": {"path": str(projection_path), "sha256": _sha(projection_path)},
        "query_role": query_role, "query_ids": id_binding["query_ids"],
        "projection_ids": id_binding["projection_ids"], "coordinates": coord_binding,
    })
    review_bundle = _json(tmp_path / "review-bundle.json", {
        "schema": "benchmark-density-score-input-bundle-v1", "status": "passed",
        "failures": [], "dataset_id": manifest["dataset_id"], "manifest_id": manifest_id,
        "manifest": {"path": str(manifest_path), "sha256": _sha(manifest_path)},
        "training_rows": 2_000_000, "method_id": method_id, "dimension": 2,
        "fit_receipt": {"path": str(fit_path), "sha256": fit_sha},
        "fit_review": {"path": str(fit_review_path), "sha256": _sha(fit_review_path)},
        "projection_receipt": {"path": str(projection_path), "sha256": _sha(projection_path)},
        "coordinate_review": {"path": str(coordinate_review_path),
                              "sha256": _sha(coordinate_review_path)},
        "query_ids": id_binding["query_ids"], "projection_ids": id_binding["projection_ids"],
    })
    cohort_labels = np.asarray(["a", "a", "b", "b"], dtype="<U32")
    labels_path = tmp_path / "labels.npy"
    np.save(labels_path, cohort_labels, allow_pickle=False)
    cohort_receipt_path = _json(tmp_path / "cohort.json", {
        "schema": "benchmark-source-reporting-cohorts-v1", "status": "complete",
        "dataset_id": manifest["dataset_id"],
        "role_manifest": {"manifest_id": manifest_id, "sha256": _sha(manifest_path)},
        "roles": {"dev_queries": {"dimensions": {"register": {"labels": {
            "path": str(labels_path), "sha256": _sha(labels_path)}}}}},
    })
    result = density_score.score_density_curve_panel(
        manifest_path=manifest_path, role_audit_path=audit_path,
        review_bundle_path=review_bundle, method_id=method_id,
        training_rows=2_000_000, query_role=query_role, prefix_count=16,
        truth_dir=truth_dir, cohort_receipt_path=cohort_receipt_path,
        cohort_labels_path=labels_path, output_dir=tmp_path / "score-output",
        tree_dense_chunk_rows=4)
    assert result["status"] == "complete"
    assert result["all_query_arithmetic_compatibility"]["status"] == "passed"
    assert result["scalar_witnesses"]["query_count"] == 4
    assert result["arrays"]["recall"] == "recall.npy"
    assert (tmp_path / "score-output" / "recall.npy").is_file()
    assert (tmp_path / "score-output" / "map_rank_rank_strictly_closer.npy").is_file()
