import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments" / "benchmark_20261019"))
from methods import adapt_graph, recipe  # noqa: E402
from graph import audit_exact_sample_numpy, rerank_candidates_numpy  # noqa: E402
from neural import champion_recipe  # noqa: E402
from native_fit import (array_content_sha, audit_spec_contract, sha_file,
                        validate_graph_role_binding, _physical_read_order,
                        _ordered_selector_rows, _load_matrix)  # noqa: E402
from parametric_fit import _safe_roles, champion_config  # noqa: E402
from parametric_fit import content_sha  # noqa: E402
from projection_search import _read_block  # noqa: E402
from source_store import open_verified_store  # noqa: E402
from gather_role import run as gather_role_run  # noqa: E402
import json
import hashlib
import math


def test_matched_graph_recipe_preserves_fifteen_nonself_neighbors():
    config = recipe("U2-d")
    assert config["n_neighbors"] == 16
    assert config["source_nonself_neighbors"] == 15
    assert config["negative_sample_rate"] == 5
    assert recipe("U2-n60")["negative_sample_rate"] == 60
    assert recipe("U3-d")["dimension"] == 3


def test_adapter_prepends_self_and_converts_unit_squared_distances():
    vectors = np.eye(16, dtype=np.float32)
    indices = np.array([[j for j in range(16) if j != i] for i in range(16)], dtype=np.int32)
    source_distances = np.full((16, 15), 2.0, dtype=np.float32)

    knn, distances, identity = adapt_graph(
        vectors, indices, source_distances, distance_kind="squared_euclidean_unit",
        unit_norm_verified=True)

    np.testing.assert_array_equal(knn[:, 0], np.arange(16))
    np.testing.assert_array_equal(distances[:, 0], 0)
    np.testing.assert_array_equal(distances[:, 1:], 1)
    assert identity["distance_conversion"] == "squared_euclidean_on_unit_vectors_divided_by_2"


def test_adapter_recomputes_cosine_distance_for_index_only_graph():
    vectors = np.eye(17, dtype=np.float32)
    indices = np.empty((17, 15), dtype=np.int32)
    for row in range(17):
        indices[row] = [index for index in range(17) if index != row][:15]
    knn, distances, identity = adapt_graph(vectors, indices, distance_kind="cosine")
    assert knn.shape == distances.shape == (17, 16)
    np.testing.assert_allclose(distances[:, 1:], 1.0)
    assert identity["distance_conversion"] == "recomputed_cosine_from_source_vectors"


def test_adapter_rejects_self_in_input_graph():
    vectors = np.eye(16, dtype=np.float32)
    indices = np.tile(np.arange(1, 16, dtype=np.int32), (16, 1))
    indices[4, 0] = 4
    with pytest.raises(ValueError, match="exclude self"):
        adapt_graph(vectors, indices, distance_kind="cosine")




def test_graph_candidate_rerank_and_exact_sample_audit():
    rng = np.random.default_rng(1019)
    vectors = rng.normal(size=(48, 9)).astype(np.float32)
    candidates = np.tile(np.arange(48, dtype=np.int32), (48, 1))
    ids, distances = rerank_candidates_numpy(vectors, candidates, k=15)
    assert ids.shape == distances.shape == (48, 15)
    assert not np.any(ids == np.arange(48)[:, None])
    assert np.all(np.diff(distances, axis=1) >= -1e-7)
    audit = audit_exact_sample_numpy(vectors, ids, np.array([0, 7, 19, 47]), k=15)
    assert audit["mean_recall_at_k"] == pytest.approx(1.0)


def test_neural_recipe_is_identical_across_datasets_at_matched_size_and_edges():
    image = champion_recipe("minilm-mix", 524288, 2, 768, graph_edge_count=1_000_000)
    assert image["config"]["optimizer"]["name"] == "AdamW"
    assert image["config"]["n_epochs"] is not None
    assert image["config"]["horizon_updates"] == round(4 * .6782 * 1_000_000 / 410)
    assert image["config"]["kwargs"]["correlation_weight"] == 0.0
    assert image["config"]["kwargs"]["rankneg_window"] == round(524288 * .25)

    openalex = champion_recipe("openalex-denseon", 524288, 2, 768, graph_edge_count=1_000_000)
    assert openalex["config"] == image["config"]
    assert openalex["recipe_sha256"] == image["recipe_sha256"]
    assert "updates" not in openalex["config"]
    assert openalex["config"]["optimizer"]["name"] == "AdamW"
    assert openalex["source_code_sha256"]


def test_parametric_champion_horizon_uses_registered_base_positive_budget():
    # The established trainer divides its 0.6782 draws/edge horizon by
    # round(8192 * .05), even for arms whose runtime batch/positive ratio is
    # overridden to 16384 * .10. This is a historical 4x exposure distinction.
    cfg = champion_config(2_000_000, 48_344_648, 2, 768)
    assert cfg["horizon_budget_positive_rows_per_update"] == 410
    assert cfg["runtime_positive_rows_per_update"] == 1638
    assert cfg["kwargs"]["batch_size"] == 16384
    assert cfg["kwargs"]["pos_ratio"] == .10
    assert cfg["kwargs"]["correlation_weight"] == 0.0
    assert cfg["kwargs"]["weighted_edge_sampling"] is False
    assert cfg["kwargs"]["rankneg_window"] == 500_000
    assert cfg["kwargs"]["neg_tanh_gamma"] == 4.0
    assert cfg["horizon_updates"] == round(4 * .6782 * 48_344_648 / 410)
    assert cfg["n_epochs"] == math.ceil(
        cfg["horizon_updates"] * 1638 / 48_344_648)
    sandbox = Path(__file__).resolve().parents[1] / "experiments" / "sandbox"
    sys.path.insert(0, str(sandbox))
    from image_map_pipeline import _CHAMPION_500K
    from knobs_2m import BASE_KWARGS, MD
    expected = dict(BASE_KWARGS)
    expected.update(MD[_CHAMPION_500K["md"]])
    expected.update(_CHAMPION_500K["extra"])
    expected.update({
        "low_dim_kernel": "umap", "n_components": 2,
        "rankneg_window": 500_000, "total_steps_estimate": cfg["horizon_updates"],
        "n_epochs": cfg["n_epochs"], "require_full_budget": True,
        "weighted_edge_sampling": False,
    })
    assert cfg["kwargs"] == expected


def _write_npy(path, value):
    np.save(path, np.asarray(value), allow_pickle=False)
    return str(path)


def _fit_contract_fixture(tmp_path):
    store = tmp_path / "store.npy"
    _write_npy(store, np.arange(24, dtype=np.float16).reshape(6, 4) + 1)
    train_ids = tmp_path / "train_ids.npy"
    dev_ids = tmp_path / "dev_ids.npy"
    train_rows = tmp_path / "train_rows.npy"
    dev_rows = tmp_path / "dev_rows.npy"
    _write_npy(train_ids, np.array([10, 11, 12], dtype=np.int64))
    _write_npy(dev_ids, np.array([13, 14], dtype=np.int64))
    _write_npy(train_rows, np.array([0, 1, 2], dtype=np.int64))
    _write_npy(dev_rows, np.array([3, 4], dtype=np.int64))
    witness_path = tmp_path / "store_verification.json"
    witness = {"artifacts": [{"path": str(store.resolve()), "bytes": store.stat().st_size,
                              "sha256": sha_file(store)}]}
    witness_path.write_text(json.dumps(witness))
    manifest = {
        "manifest_id": "roles-v1",
        "role_id_arrays": {"train": train_ids.name, "dev_queries": dev_ids.name},
        "role_id_sha256": {"train": sha_file(train_ids), "dev_queries": sha_file(dev_ids)},
        "role_arrays": {"train": train_rows.name, "dev_queries": dev_rows.name},
        "role_array_sha256": {"train": sha_file(train_rows), "dev_queries": sha_file(dev_rows)},
    }
    manifest_path = tmp_path / "roles.json"
    manifest_path.write_text(json.dumps(manifest))
    stat = store.stat()
    spec = {
        "role_manifest_id": "roles-v1", "role_manifest_path": str(manifest_path),
        "role_manifest_sha256": sha_file(manifest_path),
        "inputs": {"source_vector_store": str(store)},
        "source_vector_store_identity": {
            "path": str(store.resolve()), "bytes": stat.st_size, "mtime_ns": stat.st_mtime_ns,
            "sha256": sha_file(store), "verification_receipt_path": str(witness_path),
            "verification_receipt_sha256": sha_file(witness_path)},
        "roles": {"train": {"rows": 3, "ids": str(train_ids), "store_rows": str(train_rows)},
                  "dev_queries": {"rows": 2, "ids": str(dev_ids), "store_rows": str(dev_rows)}},
    }
    return spec


def test_native_fit_contract_binds_manifest_store_and_role_artifacts(tmp_path):
    spec = _fit_contract_fixture(tmp_path)
    result = audit_spec_contract(spec)
    assert result["role_manifest_id"] == "roles-v1"
    assert result["role_store_rows_manifest_sha256"]["train"] == sha_file(
        Path(spec["roles"]["train"]["store_rows"]))
    assert result["role_store_rows_content_sha256"]["train"] == array_content_sha(
        np.load(spec["roles"]["train"]["store_rows"], allow_pickle=False))
    assert result["role_id_manifest_sha256"]["train"] == sha_file(Path(spec["roles"]["train"]["ids"]))


def test_native_fit_contract_rejects_sealed_roles_and_manifest_tampering(tmp_path):
    spec = _fit_contract_fixture(tmp_path)
    spec["roles"]["test_queries_sealed"] = {"rows": 0, "ids": "unused"}
    with pytest.raises(ValueError, match="sealed role"):
        audit_spec_contract(spec)

    tamper_dir = tmp_path / "tamper"
    tamper_dir.mkdir()
    tampered = _fit_contract_fixture(tamper_dir)
    manifest_path = Path(tampered["role_manifest_path"])
    manifest_path.write_text(manifest_path.read_text() + " ")
    with pytest.raises(ValueError, match="manifest SHA256"):
        audit_spec_contract(tampered)

    mismatch_dir = tmp_path / "mismatch"
    mismatch_dir.mkdir()
    mismatch = _fit_contract_fixture(mismatch_dir)
    path = Path(mismatch["role_manifest_path"])
    value = json.loads(path.read_text())
    value["role_id_sha256"]["train"] = "0" * 64
    path.write_text(json.dumps(value))
    mismatch["role_manifest_sha256"] = sha_file(path)
    with pytest.raises(ValueError, match="role manifest does not bind"):
        audit_spec_contract(mismatch)


def test_native_fit_graph_binding_requires_ids_and_selector_match():
    graph = {"source_manifest_id": "roles-v1",
             "role_identity": {"ordered_ids_sha256": "train-ids", "store_rows_sha256": "rows"}}
    validate_graph_role_binding(graph, role_manifest_id="roles-v1",
                                train_ids_manifest_sha256="train-ids",
                                train_store_rows_manifest_sha256="rows")
    with pytest.raises(ValueError, match="ordered stable training IDs"):
        validate_graph_role_binding(graph, role_manifest_id="roles-v1",
                                    train_ids_manifest_sha256="wrong",
                                    train_store_rows_manifest_sha256="rows")
    graph["role_identity"].pop("store_rows_sha256")
    with pytest.raises(ValueError, match="source-store selector"):
        validate_graph_role_binding(graph, role_manifest_id="roles-v1",
                                    train_ids_manifest_sha256="train-ids",
                                    train_store_rows_manifest_sha256="rows")


def test_parametric_roles_accept_canonical_u32_ids_and_normalize_inputs(tmp_path):
    vectors = np.array([[3, 4], [5, 12]], dtype=np.float16)
    vec_path = tmp_path / "vectors.npy"
    ids_path = tmp_path / "ids.npy"
    np.save(vec_path, vectors, allow_pickle=False)
    np.save(ids_path, np.array([101, 202], dtype=np.uint32), allow_pickle=False)
    roles = _safe_roles({"inputs": {}, "roles": {
        "train": {"rows": 2, "ids": str(ids_path), "vectors": str(vec_path)}}})
    np.testing.assert_allclose(roles["train"][:], [[.6, .8], [5/13, 12/13]])


def test_parametric_direct_role_vectors_are_not_reindexed_by_provenance_selector(tmp_path):
    vectors = np.array([[3, 4], [5, 12]], dtype=np.float16)
    vec_path = tmp_path / "vectors.npy"
    ids_path = tmp_path / "ids.npy"
    selector_path = tmp_path / "global-store-rows.npy"
    np.save(vec_path, vectors, allow_pickle=False)
    np.save(ids_path, np.array([101, 202], dtype=np.uint32), allow_pickle=False)
    # The selector names physical rows in the upstream store.  It is
    # provenance for these already-gathered role vectors, not a second index.
    np.save(selector_path, np.array([100, 200], dtype=np.int64), allow_pickle=False)
    roles = _safe_roles({"inputs": {}, "roles": {
        "train": {"rows": 2, "ids": str(ids_path), "vectors": str(vec_path),
                  "store_rows": str(selector_path)}}})
    np.testing.assert_allclose(roles["train"][:], [[.6, .8], [5/13, 12/13]])


def test_projection_source_rows_read_in_physical_order_but_scatter_to_role_order(tmp_path):
    vectors = np.arange(1, 25, dtype=np.float16).reshape(12, 2)
    source = tmp_path / "source.npy"
    np.save(source, vectors, allow_pickle=False)
    store = np.load(source, mmap_mode="r", allow_pickle=False)
    role_rows = np.array([9, 2, 7, 4], dtype=np.int64)
    order = np.argsort(role_rows, kind="stable")
    read = _read_block(store, role_rows, 0, len(role_rows), order=order)
    np.testing.assert_allclose(read, vectors[role_rows[order]].astype(np.float32) /
                               np.linalg.norm(vectors[role_rows[order]].astype(np.float32),
                                              axis=1, keepdims=True))
    # Search result arrays can use `order` to restore the role-manifest order.
    role_order_result = np.empty_like(order)
    role_order_result[order] = np.arange(len(order))
    np.testing.assert_array_equal(np.argsort(role_order_result), order)


def test_native_physical_read_order_scatter_preserves_role_order():
    source_rows = np.array([90, 11, 64, 22], dtype=np.int64)
    order = _physical_read_order(source_rows, len(source_rows))
    np.testing.assert_array_equal(order, [1, 3, 2, 0])
    coords_in_read_order = np.stack([source_rows[order], source_rows[order] + 100], axis=1)
    coords_role_order = np.empty_like(coords_in_read_order)
    coords_role_order[order] = coords_in_read_order
    np.testing.assert_array_equal(coords_role_order[:, 0], source_rows)
    np.testing.assert_array_equal(coords_role_order[:, 1], source_rows + 100)
    np.testing.assert_array_equal(_physical_read_order(None, 3), [0, 1, 2])
    with pytest.raises(ValueError):
        _physical_read_order(np.array([1, -1], dtype=np.int64), 2)


def test_native_sorted_selector_batches_keep_global_offsets_on_final_partial_chunk(tmp_path):
    source = np.arange(40, dtype=np.float16).reshape(20, 2)
    source_path = tmp_path / "source.npy"
    np.save(source_path, source, allow_pickle=False)
    spec = {"inputs": {"source_vector_store": str(source_path)}}
    role_rows = np.array([17, 3, 14, 5, 11, 1, 19], dtype=np.int64)
    order = _physical_read_order(role_rows, len(role_rows))
    sorted_rows = _ordered_selector_rows(role_rows, order)
    # Exercise a nonzero batch offset and the final one-row partial batch.
    middle = _load_matrix(spec, "projection", sorted_rows, 3, 6)
    final = _load_matrix(spec, "projection", sorted_rows, 6, 7)
    np.testing.assert_array_equal(middle, source[sorted_rows[3:6]])
    np.testing.assert_array_equal(final, source[sorted_rows[6:7]])
    role_coords = np.empty((len(role_rows), 2), dtype=np.float32)
    read_indices = order[3:7]
    role_coords[read_indices] = np.concatenate([middle, final], axis=0)
    np.testing.assert_array_equal(role_coords[read_indices, 0], 2 * role_rows[read_indices])


def test_parametric_direct_vectors_must_match_manifest_content_witness(tmp_path):
    vectors = np.array([[3, 4], [5, 12]], dtype=np.float16)
    vec_path = tmp_path / "vectors.npy"
    ids_path = tmp_path / "ids.npy"
    np.save(vec_path, vectors, allow_pickle=False)
    np.save(ids_path, np.array([101, 202], dtype=np.uint32), allow_pickle=False)
    spec = {"inputs": {}, "roles": {
        "train": {"rows": 2, "ids": str(ids_path), "vectors": str(vec_path),
                  "manifest_role": "train"}}}
    manifest = {"roles": {"train": {"vectors_sha256": content_sha(vectors),
                                      "vectors_shape": [2, 2]}}}
    _safe_roles(spec, manifest)
    np.save(vec_path, vectors + 1, allow_pickle=False)
    with pytest.raises(ValueError, match="direct vectors differ"):
        _safe_roles(spec, manifest)


def _write_sharded_role_fixture(tmp_path):
    source = np.array([[3, 4], [0, 2], [5, 12], [8, 15]], dtype=np.float16)
    shard = tmp_path / "shard.npy"
    np.save(shard, source, allow_pickle=False)
    shard_arr = np.load(shard, mmap_mode="r", allow_pickle=False)
    record = {"path": str(shard), "format": "npy", "shape": list(source.shape),
              "dtype": source.dtype.str, "ignored_trailing_bytes": 0,
              "sha256": sha_file(shard), "bytes": shard.stat().st_size,
              "mtime_ns": shard.stat().st_mtime_ns}
    vector_manifest = tmp_path / "vector-sources.json"
    vector_manifest.write_text(json.dumps({"expected_rows": 4, "dimension": 2,
                                           "dtype": source.dtype.str,
                                           "source_records": [{k: record[k] for k in
                                                               ("path", "format", "shape", "dtype",
                                                                "ignored_trailing_bytes")}]}, sort_keys=True))
    receipt = tmp_path / "vector-digest-receipt.json"
    receipt.write_text(json.dumps({"status": "complete",
                                   "source_manifest": {"path": str(vector_manifest),
                                                       "sha256": sha_file(vector_manifest)},
                                   "rows": 4, "dimension": 2,
                                   "source_dtype": source.dtype.str,
                                   "sources": [record]}, sort_keys=True))
    source_binding = {"shape": [4, 2], "dtype": source.dtype.str,
                      "vector_manifest_path": str(vector_manifest),
                      "vector_manifest_sha256": sha_file(vector_manifest),
                      "vector_receipt_path": str(receipt),
                      "vector_receipt_sha256": sha_file(receipt)}
    identity = {k: source_binding[k] for k in ("vector_manifest_path", "vector_manifest_sha256",
                                                "vector_receipt_path", "vector_receipt_sha256")}
    ids = np.array([1001, 1002], dtype=np.uint64)
    rows = np.array([2, 0], dtype=np.int64)
    ids_path, rows_path = tmp_path / "ids.npy", tmp_path / "rows.npy"
    np.save(ids_path, ids, allow_pickle=False)
    np.save(rows_path, rows, allow_pickle=False)
    role_manifest = {"schema": "latent-basemap-benchmark-roles-v1", "manifest_id": "sharded-fixture-v1",
                     "source": {"shape": [4, 2], "dtype": source.dtype.str},
                     "source_vector_identity": identity,
                     "roles": {"train": {"ids": ids_path.name, "ordered_ids_sha256": array_content_sha(ids),
                                             "store_rows": rows_path.name,
                                             "store_rows_sha256": array_content_sha(rows)}}}
    manifest_path = tmp_path / "roles.json"
    manifest_path.write_text(json.dumps(role_manifest, sort_keys=True))
    spec = {"dataset": "sharded-fixture-v1", "role_manifest_id": "sharded-fixture-v1",
            "role_manifest_path": str(manifest_path), "role_manifest_sha256": sha_file(manifest_path),
            "inputs": {"source_vector_store_manifest": source_binding},
            "roles": {"train": {"manifest_role": "train", "rows": 2,
                                 "ids": str(ids_path), "store_rows": str(rows_path)}}}
    return source, source_binding, spec


def test_verified_sharded_contract_and_parametric_role_gather(tmp_path):
    source, source_binding, spec = _write_sharded_role_fixture(tmp_path)
    contract = audit_spec_contract(spec)
    assert contract["source_vector_dtype"] == np.dtype("<f2").str
    assert contract["source_vector_shape"] == [4, 2]
    roles = _safe_roles(spec, json.loads(Path(spec["role_manifest_path"]).read_text()))
    np.testing.assert_allclose(roles["train"][:], [[5/13, 12/13], [.6, .8]])
    with open_verified_store(source_binding) as store:
        block = _read_block(store, np.array([2, 0], dtype=np.int64), 0, 2,
                            order=np.array([1, 0], dtype=np.int64))
    np.testing.assert_allclose(block, [[.6, .8], [5/13, 12/13]])


def test_sharded_gather_preserves_source_dtype_and_role_order(tmp_path):
    source, source_binding, spec = _write_sharded_role_fixture(tmp_path)
    spec["inputs"] = {"source_vector_store_manifest": source_binding}
    out = tmp_path / "gathered.npy"
    spec.update({"output_path": str(out), "dataset": "sharded-fixture-v1"})
    spec_path = tmp_path / "gather-spec.json"
    spec_path.write_text(json.dumps(spec))
    result = gather_role_run(str(spec_path))
    assert result["status"] == "complete", result
    got = np.load(out, allow_pickle=False)
    assert got.dtype == source.dtype
    np.testing.assert_array_equal(got, source[[2, 0]])
