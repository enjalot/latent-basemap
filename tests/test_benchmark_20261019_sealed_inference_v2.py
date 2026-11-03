import hashlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from experiments.benchmark_20261019.gated_parametric_test_inference_v2 import (
    _configure_torch_runtime, preflight as parametric_preflight,
)
from experiments.benchmark_20261019.gated_umap_test_insertion_v2 import preflight as umap_preflight


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _json(path, value):
    Path(path).write_text(json.dumps(value, sort_keys=True, separators=(",", ":")) + "\n")
    return Path(path)


def _parametric_fixture(root):
    train_ids = root / "train_ids.npy"
    train_rows = root / "train_rows.npy"
    np.save(train_ids, np.arange(8, dtype=np.int64))
    np.save(train_rows, np.arange(8, dtype=np.int64))
    manifest = _json(root / "roles.json", {
        "manifest_id": "manifest-1", "dataset_id": "fixture",
        "source": {"shape": [100, 3], "dtype": "<f4"},
        "role_sizes": {"train_512k": 8},
        "role_id_arrays": {"train_512k": str(train_ids)},
        "role_id_sha256": {"train_512k": _sha(train_ids)},
        "role_arrays": {"train_512k": str(train_rows)},
        "role_array_sha256": {"train_512k": _sha(train_rows)},
    })
    model = root / "model.pt"
    model.write_bytes(b"synthetic frozen weights")
    train_coords = root / "train_coords.npy"
    np.save(train_coords, np.zeros((8, 2), dtype=np.float32))
    graph = _json(root / "graph.json", {
        "status": "complete", "source_manifest_id": "manifest-1",
        "rows": 8, "role_identity": {"ordered_ids_sha256": _sha(train_ids),
                                       "store_rows_sha256": _sha(train_rows)},
        "exact_sample_audit": {"gate": {"passed": True}},
    })
    edges = root / "edges.npz"
    edges.write_bytes(b"synthetic fuzzy artifact")
    fuzzy = _json(root / "fuzzy.json", {
        "status": "complete", "source_manifest_id": "manifest-1",
        "graph_receipt_sha256": _sha(graph),
    })
    binding = {
        "dataset": "fixture", "dimension": 2, "train_rows": 8,
        "role_manifest_id": "manifest-1", "role_manifest_path": str(manifest),
        "role_manifest_sha256": _sha(manifest), "edges_path": str(edges),
        "edges_sha256": _sha(edges), "edges_receipt_sha256": _sha(fuzzy),
        "source_store_identity": {"source_vector_store_identity": {"source": "fixture"},
                                  "role_id_file_sha256": {"train": _sha(train_ids)},
                                  "role_store_rows_file_sha256": {"train": _sha(train_rows)}},
        "recipe": {"horizon_updates": 5},
    }
    binding_path = _json(root / "fit_binding.json", binding)
    cfg = {
        "dataset": "fixture", "dimension": 2,
        "role_manifest_id": "manifest-1", "role_manifest_path": str(manifest),
        "role_manifest_sha256": _sha(manifest), "expected_horizon_updates": 5,
        "inference_batch_size": 4, "roles": {"train": {"rows": 8,
                                                               "ids": str(train_ids),
                                                               "store_rows": str(train_rows)}},
        "source_vector_store_identity": {"source": "fixture"},
        "inputs": {"source_vector_store_manifest": {"shape": [100, 3], "dtype": "<f4"}},
        "edges_path": str(edges), "edges_receipt_path": str(fuzzy),
    }
    cfg_path = _json(root / "fit_spec.json", cfg)
    fit = {
        "status": "complete", "dataset": "fixture", "binding": binding,
        "binding_sha256": hashlib.sha256(json.dumps(binding, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest(),
        "model_path": str(model), "model_sha256": _sha(model),
        "target_updates": 5, "realized_positive_lr_updates": 5,
        "inference_roles": {"train": {"coordinates": {
            "path": str(train_coords), "sha256": _sha(train_coords),
            "shape": [8, 2], "dtype": "float32"}}},
    }
    fit_path = _json(root / "fit_receipt.json", fit)
    spec = {
        "dataset": "fixture", "fit_dataset": "fixture", "method": "N2", "dimension": 2,
        "training_size": 8, "role_manifest_id": "manifest-1",
        "role_manifest_path": str(manifest), "role_manifest_sha256": _sha(manifest),
        "fit_receipt_path": str(fit_path), "fit_receipt_sha256": _sha(fit_path),
        "fit_spec_path": str(cfg_path), "fit_spec_sha256": _sha(cfg_path),
        "fit_binding_path": str(binding_path), "fit_binding_sha256": _sha(binding_path),
        "model_path": str(model), "model_sha256": _sha(model),
        "graph_receipt_path": str(graph), "graph_receipt_sha256": _sha(graph),
        "inference_batch_size": 4,
        "test_gate_context": {"method": "N2", "training_size": 8},
        "output_dir": str(root / "out"),
    }
    return spec


def test_parametric_dataset_mismatch_is_rejected(tmp_path):
    spec = _parametric_fixture(tmp_path)
    spec["dataset"] = "substituted-dataset"
    with pytest.raises(ValueError, match="same role manifest|dataset|configuration"):
        parametric_preflight(spec)


def test_parametric_runtime_matches_frozen_deterministic_cuda_settings():
    events = []

    class Backend:
        allow_tf32 = True

    class Cuda:
        matmul = Backend()
        cudnn = Backend()

        @staticmethod
        def set_per_process_memory_fraction(value):
            events.append(("memory_fraction", value))

        @staticmethod
        def reset_peak_memory_stats():
            events.append(("reset_peak",))

        @staticmethod
        def manual_seed_all(value):
            events.append(("cuda_seed", value))

    class Torch:
        cuda = Cuda()
        backends = type("Backends", (), {"cuda": Cuda(), "cudnn": Backend()})

        @staticmethod
        def set_num_threads(value):
            events.append(("threads", value))

        @staticmethod
        def use_deterministic_algorithms(value):
            events.append(("deterministic", value))

        @staticmethod
        def manual_seed(value):
            events.append(("seed", value))

    _configure_torch_runtime(Torch, {"torch_threads": 3, "memory_fraction": .7},
                             {}, {"seed": 19})
    assert events == [("threads", 3), ("deterministic", True), ("memory_fraction", .7),
                      ("reset_peak",), ("seed", 19), ("cuda_seed", 19)]
    assert Torch.backends.cuda.matmul.allow_tf32 is False
    assert Torch.backends.cudnn.allow_tf32 is False


def _umap_fixture(root):
    manifest = _json(root / "roles.json", {"manifest_id": "manifest-2", "dataset_id": "fixture"})
    train_ids = root / "train_ids.npy"
    train_rows = root / "train_rows.npy"
    np.save(train_ids, np.arange(8, dtype=np.int64))
    np.save(train_rows, np.arange(8, dtype=np.int64))
    train_coords = root / "train_coords.npy"
    np.save(train_coords, np.zeros((8, 2), dtype=np.float32))
    graph_identity = {"ordered_ids_sha256": _sha(train_ids), "store_rows_sha256": _sha(train_rows)}
    graph = _json(root / "graph.json", {
        "status": "complete", "source_manifest_id": "manifest-2",
        "role_identity": graph_identity, "exact_sample_audit": {"gate": {"passed": True}},
    })
    nearest = root / "nearest.npy"
    cosine = root / "cosine.npy"
    np.save(nearest, np.zeros((3, 15), dtype=np.int32))
    np.save(cosine, np.ones((3, 15), dtype=np.float32))
    cfg = {
        "dataset": "fixture", "role_manifest_id": "manifest-2", "role_manifest_sha256": _sha(manifest),
        "role_manifest_path": str(manifest), "graph_identity": graph_identity,
        "roles": {"train": {"rows": 8, "ids": str(train_ids), "store_rows": str(train_rows)}},
    }
    cfg_path = _json(root / "fit_spec.json", cfg)
    search = _json(root / "search.json", {
        "status": "complete", "role_manifest_id": "manifest-2",
        "reference_identity": {"name": "train", "ids_path": str(train_ids),
                               "ids_sha256": _sha(train_ids), "rows": 8,
                               "store_rows_sha256": _sha(train_rows)},
        "search_config": {"index_params": {"graph_degree": 64, "intermediate_graph_degree": 128},
                          "rerank": "FP32 cosine; candidate local-row stable tie-break"},
        "query_results": {"test_queries": {
            "artifacts": {"nearest_indices": {"path": str(nearest), "sha256": _sha(nearest)},
                          "cosine_similarities": {"path": str(cosine), "sha256": _sha(cosine)}},
            "exact_sample_audit": {"gate": {"passed": True}},
        }},
    })
    fit = {
        "status": "complete", "method": "U2-d", "dataset": "fixture", "training_size": 8,
        "role_manifest_id": "manifest-2", "role_manifest_sha256": _sha(manifest),
        "source_manifest_id": "manifest-2", "config_path": str(cfg_path),
        "config_sha256": hashlib.sha256(json.dumps(cfg, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest(),
        "graph_receipt_path": str(graph), "graph_receipt_sha256": _sha(graph),
        "graph_identity": graph_identity,
        "parameters": {"dimension": 2, "negative_sample_rate": 5, "n_neighbors": 16,
                       "source_nonself_neighbors": 15, "random_state": 42, "transform_seed": 42},
        "coordinates": {"train": {"path": str(train_coords), "sha256": _sha(train_coords),
                                   "shape": [8, 2], "dtype": "float32"}},
    }
    import sys
    methods_dir = str(Path(__file__).resolve().parents[1] / "experiments" / "benchmark_20261019")
    if methods_dir not in sys.path:
        sys.path.insert(0, methods_dir)
    from methods import umap_source_identity
    fit["umap_source_identity"] = umap_source_identity()
    fit_path = _json(root / "fit_receipt.json", fit)
    qualification = _json(root / "qualification.json", {
        "status": "complete", "projection_only": True,
        "fit_receipt_path": str(fit_path), "fit_receipt_sha256": _sha(fit_path),
        "role_manifest_id": "manifest-2", "role_manifest_sha256": _sha(manifest),
        "method": "U2-d", "training_size": 8,
        "insertion_batch_permutation_qualification": {
            "passed": True, "whole_vs_chunked_bit_exact": True,
            "whole_vs_reversed_order_bit_exact": True,
            "epochs": 100, "negative_sample_rate": 5,
        },
    })
    spec = {
        "dataset": "fixture", "fit_dataset": "fixture", "method": "U2-d", "dimension": 2,
        "role_manifest_id": "manifest-2", "role_manifest_path": str(manifest),
        "role_manifest_sha256": _sha(manifest),
        "fit_receipt_path": str(fit_path), "fit_receipt_sha256": _sha(fit_path),
        "fit_spec_path": str(cfg_path), "fit_spec_sha256": _sha(cfg_path),
        "train_coordinates_path": str(train_coords), "train_coordinates_sha256": _sha(train_coords),
        "graph_receipt_path": str(graph), "graph_receipt_sha256": _sha(graph),
        "search_receipt_path": str(search), "search_receipt_sha256": _sha(search),
        "nearest_indices_path": str(nearest), "nearest_indices_sha256": _sha(nearest),
        "cosine_similarities_path": str(cosine), "cosine_similarities_sha256": _sha(cosine),
        "projection_qualification_receipt_path": str(qualification),
        "projection_qualification_receipt_sha256": _sha(qualification),
        "insertion_epochs": 100, "projection_batch_size": 128,
        "test_gate_context": {"method": "U2-d", "training_size": 8},
        "output_dir": str(root / "out"),
    }
    return spec, nearest


def test_parametric_adapter_cli_preflight_accepts_synthetic_full_dose_fit(tmp_path):
    spec = _parametric_fixture(tmp_path)
    path = _json(tmp_path / "spec.json", spec)
    result = subprocess.run([sys.executable, "-m",
                             "experiments.benchmark_20261019.gated_parametric_test_inference_v2",
                             str(path), "--preflight-only"], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout)["status"] == "preflight_passed"


def test_parametric_substituted_fit_config_fails_without_loading_role_arrays(tmp_path, monkeypatch):
    spec = _parametric_fixture(tmp_path)
    substitute = tmp_path / "substitute.json"
    substitute.write_text("{}")
    spec["fit_spec_path"] = str(substitute)
    monkeypatch.setattr(np, "load", lambda *a, **k: pytest.fail("array read before link rejection"))
    with pytest.raises(ValueError, match="fit_spec_path path or digest mismatch"):
        parametric_preflight(spec)


def test_umap_adapter_cli_preflight_accepts_synthetic_fixed_insertion(tmp_path):
    spec, _ = _umap_fixture(tmp_path)
    path = _json(tmp_path / "spec.json", spec)
    result = subprocess.run([sys.executable, "-m",
                             "experiments.benchmark_20261019.gated_umap_test_insertion_v2",
                             str(path), "--preflight-only"], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout)["status"] == "preflight_passed"


def test_umap_substituted_search_array_fails_before_test_role_load(tmp_path, monkeypatch):
    spec, _ = _umap_fixture(tmp_path)
    substitute = tmp_path / "substitute.npy"
    np.save(substitute, np.zeros((3, 15), dtype=np.int32))
    spec["nearest_indices_path"] = str(substitute)
    spec["nearest_indices_sha256"] = _sha(substitute)
    monkeypatch.setattr(np, "load", lambda *a, **k: pytest.fail("array read before link rejection"))
    with pytest.raises(ValueError, match="test query source search has not passed"):
        umap_preflight(spec)
