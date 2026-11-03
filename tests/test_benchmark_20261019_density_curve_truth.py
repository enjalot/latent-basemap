import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from experiments.benchmark_20261019 import density_curve_truth as density


def _write_json(path: Path, value: dict) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, sort_keys=True) + "\n")
    return path


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_registration_pins_exact_density_curve_contract():
    registration = density._registration()
    panel = registration["additional_density_panel"]
    assert panel == {
        "model_training_rows": 2_000_000,
        "fixed_model": True,
        "reference_role": "proj_4m",
        "nested_reference_counts": [1_000_000, 2_000_000, 4_000_000],
        "source_truth": "recompute exactly for each reference population",
    }


def test_ordered_prefix_keeps_role_order_and_aligned_ids():
    rows = np.array([91, 5, 71, 8, 31, 12], dtype=np.int64)
    ids = np.array([901, 902, 903, 904, 905, 906], dtype=np.uint64)
    selected_rows, selected_ids = density._prefix_arrays(rows, ids, 4)
    np.testing.assert_array_equal(selected_rows, [91, 5, 71, 8])
    np.testing.assert_array_equal(selected_ids, [901, 902, 903, 904])
    assert density._hash_array(selected_rows) == density._hash_array(rows[:4])
    assert density._hash_array(selected_ids) == density._hash_array(ids[:4])


def test_ordered_prefix_rejects_unaligned_or_duplicate_identity():
    with pytest.raises(ValueError, match="aligned"):
        density._prefix_arrays(np.arange(4), np.arange(3), 2)
    with pytest.raises(ValueError, match="unique"):
        density._prefix_arrays(np.array([1, 2, 1]), np.array([11, 12, 13]), 3)
    with pytest.raises(ValueError, match="unique"):
        density._prefix_arrays(np.array([1, 2, 3]), np.array([11, 12, 11]), 3)


def test_missing_density_test_grant_fails_before_role_artifact_access(tmp_path, monkeypatch):
    manifest_path = tmp_path / "manifest.json"
    manifest = {"dataset_id": "synthetic"}
    monkeypatch.setattr(density, "_role_artifact_paths",
                        lambda *args: pytest.fail("role paths must not be touched before all grants exist"))
    monkeypatch.setattr(density, "_source_gate_artifact_paths",
                        lambda *args: pytest.fail("source paths must not be touched before all grants exist"))
    with pytest.raises(ValueError, match="exactly the three panel gates"):
        density._preflight_test_grants(manifest_path, manifest, {})


def test_all_panel_contexts_are_checked_before_any_gate_consumes_test_ids(tmp_path, monkeypatch):
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text("{}\n")
    projection_rows = tmp_path / "proj.rows.npy"
    projection_ids = tmp_path / "proj.ids.npy"
    receipt = tmp_path / "source-receipt.json"
    np.save(projection_rows, np.arange(32, dtype=np.int64))
    np.save(projection_ids, np.arange(100, 132, dtype=np.int64))
    receipt.write_text("{}\n")
    monkeypatch.setattr(density, "_role_artifact_paths",
                        lambda *args: (projection_rows, projection_ids))
    monkeypatch.setattr(density, "_source_gate_artifact_paths",
                        lambda *args: {"source_verification_receipt": receipt})
    require_calls = []

    def fake_require(spec, **kwargs):
        require_calls.append((spec["test_gate_grant"], kwargs["context"]))
        return {"grant_id": spec["test_gate_grant"]}

    monkeypatch.setattr(density, "require_test_gate", fake_require)
    gates = {}
    for count in density.REFERENCE_PREFIX_COUNTS:
        panel = f"proj_4m_prefix_{count}"
        gate_path = _write_json(tmp_path / f"{count}.json", {
            "grants": [{"id": panel, "purpose": "truth", "dataset": "synthetic",
                        "context": {"reference_panel": panel, "training_size": 2_000_000},
                        "artifacts": {"projection_selector": {}, "projection_ids": {},
                                      "source_verification_receipt": {}}}]})
        gates[panel] = {"test_gate_path": str(gate_path),
                        "test_gate_sha256": _sha(gate_path),
                        "test_gate_grant": panel}
    receipts = density._preflight_test_grants(
        manifest_path,
        {"dataset_id": "synthetic", "source": {"vector_receipt_path": "x"}},
        gates)
    assert len(require_calls) == 3
    assert list(receipts) == [f"proj_4m_prefix_{n}" for n in density.REFERENCE_PREFIX_COUNTS]

    # A bad final grant is discovered in the metadata-only first pass, before
    # require_test_gate is called for the first panel and hashes its test IDs.
    require_calls.clear()
    last_panel = f"proj_4m_prefix_{density.REFERENCE_PREFIX_COUNTS[-1]}"
    gate = json.loads(Path(gates[last_panel]["test_gate_path"]).read_text())
    gate["grants"][0]["context"]["training_size"] = 524_288
    gate_path = _write_json(tmp_path / "bad-final.json", gate)
    gates[last_panel]["test_gate_path"] = str(gate_path)
    gates[last_panel]["test_gate_sha256"] = _sha(gate_path)
    with pytest.raises(ValueError, match="wrong panel context"):
        density._preflight_test_grants(
            manifest_path,
            {"dataset_id": "synthetic", "source": {"vector_receipt_path": "x"}},
            gates)
    assert require_calls == []


def test_adapter_recomputes_each_exact_prefix_with_fractional_truth_and_bound_ids(
        tmp_path, monkeypatch):
    # Exercise the full adapter flow with a tiny registered fixture. CUDA is
    # replaced by the existing CPU truth oracle; the adapter's job is to pass
    # the exact ordered IDs/vectors and preserve the primitive's tie weights.
    monkeypatch.setattr(density, "REFERENCE_PREFIX_COUNTS", (16, 24, 32))
    monkeypatch.setattr(density, "_registration", lambda: {})
    monkeypatch.setattr(density, "validate_manifest", lambda *a, **k: None)
    monkeypatch.setattr(density, "_validate_role_audit",
                        lambda *a, **k: {"path": "audit.json", "sha256": "audit-sha",
                                         "manifest_id": "a" * 64, "manifest_sha256": "manifest-sha"})
    source_path = tmp_path / "source.receipt.json"
    source_path.write_text("{}\n")
    manifest = {
        "dataset_id": "synthetic-density", "manifest_id": "a" * 64,
        "source": {"shape": [4128, 2], "dtype": "<f4", "metric": "squared_l2",
                   "preprocessing": "synthetic", "row_id_path": "rows.npy",
                   "row_id_dtype": "<i8"},
        "role_sizes": {"train_2m": 2_000_000, "proj_4m": 32},
    }
    manifest_path = _write_json(tmp_path / "manifest.json", manifest)
    query_rows_path = tmp_path / "query.rows.npy"
    query_ids_path = tmp_path / "query.ids.npy"
    reference_rows_path = tmp_path / "reference.rows.npy"
    reference_ids_path = tmp_path / "reference.ids.npy"
    query_rows = np.arange(4096, dtype=np.int64)
    query_ids = np.arange(10_000, 14_096, dtype=np.int64)
    # Deliberately scramble role order so the test checks that source reads
    # follow physical rows while the original nested prefix identity remains
    # bound in the receipt.
    ref_order = np.array([7, 2, 19, 0, 23, 4, 15, 9, 1, 27, 5, 17, 3, 20,
                          8, 11, 6, 25, 12, 29, 10, 14, 22, 13, 31, 16, 18,
                          21, 24, 26, 28, 30], dtype=np.int64)
    ref_rows = 4096 + ref_order
    ref_ids = np.arange(20_000, 20_032, dtype=np.int64)
    for path, values in ((query_rows_path, query_rows), (query_ids_path, query_ids),
                         (reference_rows_path, ref_rows), (reference_ids_path, ref_ids)):
        np.save(path, values)

    class Store:
        shape = (4128, 2)
        ndim = 2
        dtype = np.dtype("float32")

        def __init__(self):
            rng = np.random.default_rng(44)
            self.values = rng.normal(size=self.shape).astype(np.float32)
            self.values[0] = 0.0
            self.values[4096:4128] = np.array([1.0, 0.0], dtype=np.float32)

        def __getitem__(self, rows):
            return self.values[rows]

        def __len__(self):
            return self.shape[0]

        def close(self):
            pass

    store = Store()
    monkeypatch.setattr(density.truth_roles, "_open_verified_source_store",
                        lambda *a: (store, {"synthetic": True}, None))
    monkeypatch.setattr(density.truth_roles, "_role_arrays", lambda _mp, _m, role: (
        query_rows, query_ids, query_rows_path, query_ids_path) if role == "dev_queries" else
        (ref_rows, ref_ids, reference_rows_path, reference_ids_path))
    from experiments.benchmark_20261019.truth import build_truth

    seen = []

    def fake_truth_gpu(q, refs, qids, rids, metric, **kwargs):
        materialized = refs[:] if hasattr(refs, "__getitem__") else refs
        truth = build_truth(q, materialized, qids, rids, metric, k=15)
        truth["cuda_receipt"] = {"global_scalar_witnesses": {"passed": True,
                                                               "scope": "synthetic oracle"}}
        seen.append((np.asarray(rids).copy(), np.asarray(materialized).copy(),
                     kwargs.copy(), truth))
        return truth

    monkeypatch.setattr(density, "build_truth_gpu", fake_truth_gpu)
    out = tmp_path / "curve-output"
    receipt = density.build_density_curve_truth(
        manifest_path, tmp_path / "role-audit.json", out, query_role="dev_queries",
        query_batch=2, reference_chunk_rows=8, max_staged_reference_bytes=1024,
        staging_chunk_rows=7)
    assert receipt["fixed_model_training_rows"] == 2_000_000
    assert receipt["method_independent_truth"] is True
    assert [panel["reference_count"] for panel in receipt["panels"]] == [16, 24, 32]
    assert len(seen) == 3
    assert [panel["reference_staging"]["enabled"] for panel in receipt["panels"]] == [True] * 3
    physical_ids_by_count = []
    for (seen_ids, seen_vectors, kwargs, truth), count in zip(seen, (16, 24, 32)):
        order = np.argsort(ref_rows[:count], kind="stable")
        expected_ids = ref_ids[:count][order]
        physical_ids_by_count.append(expected_ids)
        np.testing.assert_array_equal(seen_ids, expected_ids)
        np.testing.assert_array_equal(seen_vectors, store.values[np.sort(ref_rows[:count])])
        assert seen_vectors.dtype == np.dtype("float32")
        assert kwargs["k"] == 15
        assert kwargs["reference_chunk_rows"] == 8
        first_query_weights = truth["weights"][truth["offsets"][0]:truth["offsets"][1]]
        assert len(first_query_weights) == count
        np.testing.assert_allclose(first_query_weights,
                                   np.full(count, 15.0 / count), rtol=0, atol=1e-12)
        assert first_query_weights.sum() == pytest.approx(15.0, abs=1e-12)
    saved = json.loads((out / "synthetic-density/dev_queries__proj_4m_prefix_16/truth.json").read_text())
    assert saved["truth_is_shared_across_methods"] is True
    assert saved["reference_prefix_selection"]["stable_ids_sha256"] == density._hash_array(ref_ids[:16])
    assert saved["reference_prefix_selection"]["selector_sha256"] == density._hash_array(ref_rows[:16])
    assert saved["reference_physical_traversal"]["selector_sha256"] == density._hash_array(
        np.sort(ref_rows[:16]))
    assert saved["reference_staging"]["dtype"] == "float32"
    assert saved["cuda_receipt"]["global_scalar_witnesses"]["passed"] is True

    # The zero-cap path performs indexed reads but has the same physical order,
    # population, and exact fractional tie mass as the staged path.
    unstaged_seen = []

    def fake_truth_gpu_unstaged(q, refs, qids, rids, metric, **kwargs):
        materialized = refs[:] if hasattr(refs, "__getitem__") else refs
        truth = build_truth(q, materialized, qids, rids, metric, k=15)
        truth["cuda_receipt"] = {"global_scalar_witnesses": {"passed": True,
                                                               "scope": "synthetic oracle"}}
        unstaged_seen.append((np.asarray(rids).copy(), np.asarray(materialized).copy(), truth))
        return truth

    monkeypatch.setattr(density, "build_truth_gpu", fake_truth_gpu_unstaged)
    out_unstaged = tmp_path / "curve-output-unstaged"
    receipt_unstaged = density.build_density_curve_truth(
        manifest_path, tmp_path / "role-audit.json", out_unstaged, query_role="dev_queries",
        query_batch=2, reference_chunk_rows=8, max_staged_reference_bytes=0,
        staging_chunk_rows=7)
    assert [panel["reference_staging"]["enabled"] for panel in receipt_unstaged["panels"]] == [False] * 3
    for (staged_ids, staged_vectors, _, staged_truth), (indexed_ids, indexed_vectors, indexed_truth) in zip(
            seen, unstaged_seen):
        np.testing.assert_array_equal(indexed_ids, staged_ids)
        np.testing.assert_array_equal(indexed_vectors, staged_vectors)
        np.testing.assert_array_equal(indexed_truth["ids"], staged_truth["ids"])
        np.testing.assert_array_equal(indexed_truth["weights"], staged_truth["weights"])
        assert indexed_vectors.dtype == np.dtype("float32")
    with pytest.raises(FileExistsError):
        density.build_density_curve_truth(
            manifest_path, tmp_path / "role-audit.json", out, query_role="dev_queries")
