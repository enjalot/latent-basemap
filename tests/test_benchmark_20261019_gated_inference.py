import hashlib
import json
import copy
from pathlib import Path

import numpy as np
import pytest

from experiments.benchmark_20261019.gated_test_inference import (
    _canonical_sha, _validate_native_fit_links, authorize_and_load_test_role,
)
from experiments.benchmark_20261019.gated_parametric_test_inference import _project_sorted_batches
from experiments.benchmark_20261019.gated_umap_test_insertion import _validate_frozen_umap_links
from experiments.openalex import native


def _sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _binding(path):
    return {"path": str(path), "sha256": _sha(path)}


def _fixture(tmp_path):
    selector_path = tmp_path / "test_selector.npy"
    ids_path = tmp_path / "test_ids.npy"
    np.save(selector_path, np.asarray([2, 7, 11], dtype=np.int64))
    np.save(ids_path, np.asarray([102, 107, 111], dtype=np.uint64))
    manifest_path = tmp_path / "roles.json"
    manifest_path.write_text(json.dumps({
        "role_arrays": {"test_queries": str(selector_path)},
        "role_array_sha256": {"test_queries": _sha(selector_path)},
        "role_id_arrays": {"test_queries": str(ids_path)},
        "role_id_sha256": {"test_queries": _sha(ids_path)},
    }))
    audit_path = tmp_path / "audit.json"
    audit_path.write_text(json.dumps({"status": "passed",
                                     "manifest_sha256": _sha(manifest_path)}))
    freeze_path = tmp_path / "freeze.json"
    freeze_path.write_text(json.dumps({"status": "frozen"}))
    code_path = tmp_path / "adapter.py"
    code_path.write_text("frozen adapter\n")
    model_path = tmp_path / "model.pt"
    model_path.write_bytes(b"frozen model")
    grant = {
        "id": "fixture-inference", "purpose": "inference", "dataset": "fixture",
        "context": {"method": "N2", "training_size": 8},
        "role_manifest": _binding(manifest_path), "role_audit": _binding(audit_path),
        "query_selector": _binding(selector_path), "query_ids": _binding(ids_path),
        "code": [_binding(code_path)], "artifacts": {"model": _binding(model_path)},
    }
    gate = {
        "schema": "benchmark-sealed-test-gate-v1", "status": "authorized",
        "issued_by": "/root", "issued_utc": "2026-01-01T00:00:00+00:00",
        "stage": "frozen_evaluation",
        "policy": {"prior_sealed_roles_remain_excluded": True,
                   "no_recipe_selection_from_test": True,
                   "report_all_registered_completed": True},
        "freeze": _binding(freeze_path), "grants": [grant],
    }
    gate_path = tmp_path / "gate.json"
    gate_path.write_text(json.dumps(gate))
    spec = {"dataset": "fixture", "role_manifest_path": str(manifest_path),
            "role_manifest_sha256": _sha(manifest_path),
            "test_gate_path": str(gate_path), "test_gate_sha256": _sha(gate_path),
            "test_gate_grant": grant["id"],
            "test_gate_context": {"method": "N2", "training_size": 8}}
    return spec, {"model": str(model_path)}, selector_path, ids_path


def test_sealed_arrays_load_only_after_gate_binds_exact_role_files(tmp_path):
    spec, artifacts, selector_path, ids_path = _fixture(tmp_path)
    authorized = authorize_and_load_test_role(spec, purpose="inference", artifacts=artifacts)
    np.testing.assert_array_equal(authorized["selector"], [2, 7, 11])
    np.testing.assert_array_equal(authorized["ids"], [102, 107, 111])
    assert authorized["selector_path"] == selector_path
    assert authorized["ids_path"] == ids_path
    assert authorized["gate"]["grant_id"] == "fixture-inference"


def test_missing_or_tampered_gate_fails_before_loading_sealed_arrays(tmp_path, monkeypatch):
    spec, artifacts, selector_path, _ = _fixture(tmp_path)

    def forbidden_load(*args, **kwargs):
        raise AssertionError("sealed array read before gate authorization")

    monkeypatch.setattr(np, "load", forbidden_load)
    missing = {key: value for key, value in spec.items()
               if not key.startswith("test_gate_")}
    with pytest.raises(ValueError, match="manager grant"):
        authorize_and_load_test_role(missing, purpose="inference", artifacts=artifacts)
    selector_path.write_bytes(b"changed")
    with pytest.raises(ValueError, match="query_selector binding mismatch"):
        authorize_and_load_test_role(spec, purpose="inference", artifacts=artifacts)


def test_parametric_test_inference_sorted_reads_scatter_bitwise_like_role_order():
    torch = pytest.importorskip("torch")

    class Role:
        selector = np.asarray([8, 1, 6, 3, 10], dtype=np.int64)

        def __len__(self):
            return len(self.selector)

        def __getitem__(self, indices):
            rows = self.selector[indices]
            raw = np.stack([rows + 1.0, rows * 0.25 + 2.0], axis=1).astype(np.float32)
            return raw / np.linalg.norm(raw, axis=1, keepdims=True)

    torch.manual_seed(8)
    model = torch.nn.Sequential(torch.nn.Linear(2, 5), torch.nn.Tanh(), torch.nn.Linear(5, 2))
    role = Role()
    expected_input = role[np.arange(len(role))]
    with torch.inference_mode():
        expected = model(torch.from_numpy(expected_input)).numpy()
    actual, order = _project_sorted_batches(role, model, output_dim=2, batch_size=2,
                                             device="cpu")
    np.testing.assert_array_equal(order, np.argsort(role.selector, kind="stable"))
    np.testing.assert_array_equal(actual, expected)


def test_native_gate_adapter_binds_full_dose_fit_config_model_source_and_graph(tmp_path):
    manifest_path = tmp_path / "roles.json"
    manifest_path.write_text("{}")
    train_ids = tmp_path / "train_ids.npy"
    np.save(train_ids, np.arange(8, dtype=np.int64))
    graph_path = tmp_path / "graph_receipt.json"
    graph = {"status": "complete", "role_identity": {"ordered_ids_sha256": "ids"}}
    graph_path.write_text(json.dumps(graph))
    source_identity = {"path": "/verified/source.npy", "bytes": 16, "mtime_ns": 1,
                       "sha256": "source-sha", "verification_receipt_path": "/verified/receipt.json",
                       "verification_receipt_sha256": "receipt-sha"}
    train_identity = {"name": "train", "ids_path": str(train_ids), "ids_sha256": _sha(train_ids),
                      "ordered_ids_sha256": hashlib.sha256(np.arange(8, dtype=np.int64).tobytes()).hexdigest(),
                      "rows": 8, "id_dtype": "int64", "identity": None, "role_manifest_id": "m1"}
    role_contract = {
        "role_manifest_id": "m1", "role_manifest_path": str(manifest_path),
        "role_manifest_sha256": "manifest-sha", "source_vector_store_identity": source_identity,
        "source_vector_store_path": source_identity["path"], "source_vector_store_bytes": 16,
        "source_vector_store_mtime_ns": 1, "source_vector_store_upstream_sha256": "source-sha",
        "source_vector_store_verification_receipt_sha256": "receipt-sha",
        "role_id_file_sha256": {"train": train_identity["ids_sha256"]},
        "role_id_content_sha256": {"train": train_identity["ordered_ids_sha256"]},
        "role_id_manifest_sha256": {"train": train_identity["ids_sha256"]},
        "role_store_rows_file_sha256": {}, "role_store_rows_content_sha256": {},
        "role_store_rows_manifest_sha256": {},
    }
    fit_binding = {
        "dataset": "fixture", "dimension": 2, "rows": 8, "updates": 5,
        "role_manifest_id": "m1", "role_manifest_path": str(manifest_path),
        "role_manifest_sha256": "manifest-sha", "source_vector_store_identity": role_contract,
        "graph_receipt_sha256": _sha(graph_path), "graph_identity": graph["role_identity"],
        "audited_role_contract": role_contract, "train_role": train_identity,
        "model_seed": 3, "sampler_seed": 4, "recipe": native.CONFIG,
        "batch_size": native.BATCH, "positive_pairs": native.POSITIVES,
    }
    model_payload = {"binding": fit_binding, "binding_sha256": _canonical_sha(fit_binding),
                     "successful_updates": 5, "dimension": 2}
    fit_spec = {"dataset": "fixture", "dimension": 2, "role_manifest_id": "m1",
                "role_manifest_path": str(manifest_path), "role_manifest_sha256": "manifest-sha",
                    "roles": {"train": {"rows": 8, "ids": str(train_ids)}}, "updates": 5,
                    "model_seed": 3, "sampler_seed": 4,
                    "source_vector_store_identity": source_identity,
                    "inputs": {"source_vector_store": "/verified/source.npy"},
                "graph": {"directory": str(tmp_path)}}
    fit_receipt = {**fit_binding, "status": "complete", "binding_sha256": model_payload["binding_sha256"],
                   "successful_updates": 5, "target_updates": 5}
    spec_path = tmp_path / "fit.json"
    spec_path.write_text(json.dumps(fit_spec))
    spec = {"role_manifest_id": "m1", "role_manifest_sha256": "manifest-sha", "method": "N2",
            "fit_spec_sha256": _sha(spec_path)}
    _validate_native_fit_links(spec=spec, fit_receipt=fit_receipt, fit_spec=fit_spec,
                               fit_spec_path=spec_path, fit_binding=fit_binding,
                               model_payload=model_payload, graph_receipt=graph,
                               graph_receipt_path=graph_path, role_contract=role_contract)
    fit_receipt["target_updates"] = 4
    with pytest.raises(ValueError, match="update horizon"):
        _validate_native_fit_links(spec=spec, fit_receipt=fit_receipt, fit_spec=fit_spec,
                                   fit_spec_path=spec_path, fit_binding=fit_binding,
                                   model_payload=model_payload, graph_receipt=graph,
                                   graph_receipt_path=graph_path, role_contract=role_contract)
    fit_receipt["target_updates"] = 5
    bad_payload = copy.deepcopy(model_payload)
    bad_payload["binding"]["source_vector_store_identity"]["source_vector_store_upstream_sha256"] = "tampered"
    with pytest.raises(ValueError, match="binding content hash"):
        _validate_native_fit_links(spec=spec, fit_receipt=fit_receipt, fit_spec=fit_spec,
                                   fit_spec_path=spec_path, fit_binding=fit_binding,
                                   model_payload=bad_payload, graph_receipt=graph,
                                   graph_receipt_path=graph_path, role_contract=role_contract)


def test_umap_gate_adapter_binds_fit_graph_search_support_and_registered_insertion(tmp_path):
    train_ids = tmp_path / "train_ids.npy"
    train_rows = tmp_path / "train_rows.npy"
    np.save(train_ids, np.arange(8, dtype=np.int64))
    np.save(train_rows, np.arange(8, dtype=np.int64))
    graph_path = tmp_path / "graph_receipt.json"
    graph_identity = {"ordered_ids_sha256": "trainids", "store_rows_sha256": "trainrows"}
    graph_receipt = {"status": "complete", "role_identity": graph_identity,
                     "exact_sample_audit": {"gate": {"passed": True}}}
    graph_path.write_text(json.dumps(graph_receipt))
    search_path = tmp_path / "search.json"
    test_ids = tmp_path / "test_ids.npy"
    test_selector = tmp_path / "test_rows.npy"
    np.save(test_ids, np.arange(3, dtype=np.int64))
    np.save(test_selector, np.arange(10, 13, dtype=np.int64))
    search_receipt = {
        "status": "complete", "role_manifest_id": "m1", "role_manifest_sha256": "manifest-sha",
        "reference_identity": {"name": "train", "ids_path": str(train_ids),
                               "ids_sha256": _sha(train_ids), "rows": 8,
                               "store_rows_sha256": _sha(train_rows)},
        "query_results": {"test_queries": {"query_identity": {
            "ids_path": str(test_ids), "ids_sha256": _sha(test_ids)},
            "exact_sample_audit": {"gate": {"passed": True}}}},
        "test_gate": {"purpose": "source_search", "test_query_selector_sha256": _sha(test_selector),
                      "test_query_ids_sha256": _sha(test_ids)},
    }
    search_path.write_text(json.dumps(search_receipt))
    fit_spec = {"role_manifest_id": "m1", "role_manifest_sha256": "manifest-sha",
                "roles": {"train": {"rows": 8, "ids": str(train_ids), "store_rows": str(train_rows)}},
                "graph_identity": graph_identity}
    fit_receipt = {"status": "complete", "config_path": str(tmp_path / "fit.json"),
                   "config_sha256": __import__("hashlib").sha256(
                       json.dumps(fit_spec, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
                   ).hexdigest(), "role_manifest_id": "m1", "role_manifest_sha256": "manifest-sha",
                   "graph_receipt_path": str(graph_path), "graph_receipt_sha256": _sha(graph_path),
                   "graph_identity": graph_identity, "training_size": 8}
    fit_path = Path(fit_receipt["config_path"])
    fit_path.write_text(json.dumps(fit_spec))
    # Receipt config_path must point to the exact config whose canonical hash was stored.
    fit_receipt["config_path"] = str(fit_path)
    fit_receipt["config_sha256"] = __import__("hashlib").sha256(
        json.dumps(fit_spec, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()
    spec = {"fit_spec_path": str(fit_path), "role_manifest_id": "m1",
            "role_manifest_sha256": "manifest-sha", "search_receipt_sha256": _sha(search_path),
            "insertion_epochs": 100, "projection_batch_size": 128}
    gate = {"role_manifest_sha256": "manifest-sha",
            "test_query_selector_sha256": _sha(test_selector), "test_query_ids_sha256": _sha(test_ids)}
    _validate_frozen_umap_links(spec=spec, fit_receipt=fit_receipt, fit_spec=fit_spec,
                                gate_receipt=gate, graph_receipt=graph_receipt,
                                graph_receipt_path=graph_path, search_receipt=search_receipt,
                                search_receipt_path=search_path, selector_path=test_selector,
                                ids_path=test_ids)
    spec["projection_batch_size"] = 64
    with pytest.raises(ValueError, match="batch size 128"):
        _validate_frozen_umap_links(spec=spec, fit_receipt=fit_receipt, fit_spec=fit_spec,
                                    gate_receipt=gate, graph_receipt=graph_receipt,
                                    graph_receipt_path=graph_path, search_receipt=search_receipt,
                                    search_receipt_path=search_path, selector_path=test_selector,
                                    ids_path=test_ids)
    spec["projection_batch_size"] = 128
    bad_search = copy.deepcopy(search_receipt)
    bad_search["reference_identity"]["rows"] = 9
    with pytest.raises(ValueError, match="reference does not match"):
        _validate_frozen_umap_links(spec=spec, fit_receipt=fit_receipt, fit_spec=fit_spec,
                                    gate_receipt=gate, graph_receipt=graph_receipt,
                                    graph_receipt_path=graph_path, search_receipt=bad_search,
                                    search_receipt_path=search_path, selector_path=test_selector,
                                    ids_path=test_ids)
    bad_graph = copy.deepcopy(graph_receipt)
    bad_graph["role_identity"]["ordered_ids_sha256"] = "wrong"
    with pytest.raises(ValueError, match="graph identity"):
        _validate_frozen_umap_links(spec=spec, fit_receipt=fit_receipt, fit_spec=fit_spec,
                                    gate_receipt=gate, graph_receipt=bad_graph,
                                    graph_receipt_path=graph_path, search_receipt=search_receipt,
                                    search_receipt_path=search_path, selector_path=test_selector,
                                    ids_path=test_ids)

