from __future__ import annotations

import numpy as np
import pytest
import hashlib
import json
import sys
from pathlib import Path
from types import SimpleNamespace

from experiments.benchmark_20261019 import projection_search
from experiments.benchmark_20261019.verified_read_cache import (
    CacheBackedVerifiedStore, VerifiedRoleReadCache, run, run_frozen_producer,
)
from experiments.benchmark_20261019.projection_search import _read_block


def _cache(tmp_path, source, roles):
    bindings = {}
    for name, rows in roles.items():
        vectors_path = tmp_path / f"{name}.f16.npy"
        selector_path = tmp_path / f"{name}.rows.npy"
        np.save(vectors_path, source[rows])
        np.save(selector_path, np.asarray(rows, dtype=np.int64))
        bindings[name] = {"vectors_path": str(vectors_path), "selector_path": str(selector_path)}
    return VerifiedRoleReadCache(shape=source.shape, dtype=source.dtype.str,
                                 identity={"test": "identity"}, role_bindings=bindings)


def test_cache_preserves_global_ids_order_dtype_and_normalizer_bytes(tmp_path):
    source = np.asarray([[1, 2, 3], [4, 1, 2], [2, 8, 4], [3, 5, 7],
                         [9, 2, 1], [2, 3, 11], [7, 4, 5]], dtype=np.float16)
    # Each cache file is deliberately in manifest role order, and selectors
    # across roles are shuffled and interleaved in global source order.
    cache = _cache(tmp_path, source, {"dev_queries": [5, 0], "projection": [3, 6],
                                     "ref_heldout": [2, 1, 4]})
    try:
        requested = np.asarray([6, 0, 4, 5, 1, 3, 2], dtype=np.int64)
        got = cache.read_rows(requested)
        assert got.dtype == source.dtype
        assert got.tobytes() == source[requested].tobytes()

        original_store = _ArrayStore(source)
        physical_order = np.argsort(requested, kind="stable")
        original_normalized = _read_block(original_store, requested, 1, 6, order=physical_order)
        cached_normalized = _read_block(cache, requested, 1, 6, order=physical_order)
        assert original_normalized.dtype == cached_normalized.dtype == np.float32
        assert original_normalized.shape == cached_normalized.shape
        assert original_normalized.tobytes() == cached_normalized.tobytes()
    finally:
        cache.close()
    with pytest.raises(ValueError, match="closed"):
        cache.read_rows([0])


def test_cache_rejects_missing_rows_and_out_of_range_selectors(tmp_path):
    source = np.arange(30, dtype=np.float16).reshape(10, 3) + 1
    cache = _cache(tmp_path, source, {"dev_queries": [1, 8], "ref_heldout": [2, 6]})
    try:
        with pytest.raises(ValueError, match="absent"):
            cache.read_rows([1, 3])
        with pytest.raises(ValueError, match="outside"):
            cache.read_rows([-1])
    finally:
        cache.close()


def test_cache_rejects_ambiguous_global_rows(tmp_path):
    source = np.arange(30, dtype=np.float16).reshape(10, 3) + 1
    with pytest.raises(ValueError, match="ambiguous"):
        _cache(tmp_path, source, {"dev_queries": [1, 2], "ref_heldout": [2, 3]})


def test_cache_honors_requested_output_cast_without_changing_stored_dtype(tmp_path):
    source = np.asarray([[1, 2], [3, 4], [5, 6]], dtype=np.float16)
    cache = _cache(tmp_path, source, {"public": [2, 0, 1]})
    try:
        got = cache.read_rows([1, 2], dtype=np.float32)
        assert got.dtype == np.float32
        assert got.tobytes() == source[[1, 2]].astype(np.float32).tobytes()
        assert cache.dtype == np.dtype(np.float16)
    finally:
        cache.close()


def test_wrapper_refuses_to_overwrite_existing_receipt(tmp_path):
    receipt = tmp_path / "wrapper-receipt.json"
    receipt.write_text("keep\n")
    spec = tmp_path / "wrapper.json"
    spec.write_text(json.dumps({"schema": "benchmark-verified-read-cache-wrapper-v1",
                               "receipt_path": str(receipt)}))
    with pytest.raises(FileExistsError, match="overwrite"):
        run(spec)
    assert receipt.read_text() == "keep\n"


def test_real_projection_build_audits_source_metadata_then_reads_fresh_cache_view(tmp_path, monkeypatch):
    # Exercise projection_search.build -> audit_manifest -> native_fit's real
    # audit_spec_contract against a real two-shard source-store fixture. Stop
    # only at the first GPU allocation, after both verified-store opens.
    source = (np.arange(80 * 8, dtype=np.float16).reshape(80, 8) + 1)
    shards = [source[:40].copy(), source[40:].copy()]
    shard_records = []
    for index, shard in enumerate(shards):
        path = tmp_path / f"source-{index}.npy"
        np.save(path, shard)
        st = path.stat()
        shard_records.append({"path": str(path), "format": "npy", "shape": list(shard.shape),
                              "dtype": shard.dtype.str, "bytes": st.st_size,
                              "mtime_ns": st.st_mtime_ns,
                              "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                              "ignored_trailing_bytes": 0})
    vector_manifest = tmp_path / "vector-sources.json"
    vector_manifest.write_text(json.dumps({"schema": "synthetic-source-v1",
        "expected_rows": len(source), "dimension": source.shape[1], "dtype": source.dtype.str,
        "source_records": [{k: r[k] for k in ("path", "format", "shape", "dtype")}
                           for r in shard_records]}, sort_keys=True))
    manifest_sha = hashlib.sha256(vector_manifest.read_bytes()).hexdigest()
    vector_receipt = tmp_path / "vector-receipt.json"
    vector_receipt.write_text(json.dumps({"status": "complete", "rows": len(source),
        "dimension": source.shape[1], "source_dtype": source.dtype.str,
        "source_manifest": {"path": str(vector_manifest), "sha256": manifest_sha},
        "sources": shard_records}, sort_keys=True))
    receipt_sha = hashlib.sha256(vector_receipt.read_bytes()).hexdigest()
    source_spec = {"shape": list(source.shape), "dtype": source.dtype.str,
                   "vector_manifest_path": str(vector_manifest),
                   "vector_manifest_sha256": manifest_sha,
                   "vector_receipt_path": str(vector_receipt),
                   "vector_receipt_sha256": receipt_sha}
    source_identity = {key: source_spec[key] for key in (
        "vector_manifest_path", "vector_manifest_sha256", "vector_receipt_path", "vector_receipt_sha256")}

    role_rows = {"train": np.arange(0, 40, dtype=np.int64),
                 "dev_queries": np.arange(40, 48, dtype=np.int64),
                 "ref_heldout": np.arange(48, 56, dtype=np.int64),
                 "projection": np.arange(56, 64, dtype=np.int64)}
    role_arrays, role_id_arrays = {}, {}
    role_array_sha, role_id_sha, manifest_roles = {}, {}, {}
    producer_roles = {}
    for role_index, (role_name, selectors) in enumerate(role_rows.items()):
        selector_path = tmp_path / f"{role_name}.selectors.npy"
        ids_path = tmp_path / f"{role_name}.ids.npy"
        ids = np.arange(1000 + role_index * 100, 1000 + role_index * 100 + len(selectors), dtype=np.int64)
        np.save(selector_path, selectors)
        np.save(ids_path, ids)
        selector_sha = hashlib.sha256(selector_path.read_bytes()).hexdigest()
        ids_sha = hashlib.sha256(ids_path.read_bytes()).hexdigest()
        manifest_roles[role_name] = {"ordered_ids_sha256": ids_sha, "store_rows_sha256": selector_sha}
        role_arrays[role_name], role_id_arrays[role_name] = str(selector_path), str(ids_path)
        role_array_sha[role_name], role_id_sha[role_name] = selector_sha, ids_sha
        role_spec = {"name": role_name, "manifest_role": role_name, "rows": len(selectors),
                     "ids": str(ids_path), "store_rows": str(selector_path)}
        if role_name == "train":
            vectors_path = tmp_path / "train-vectors.npy"
            np.save(vectors_path, source[selectors])
            role_spec["vectors"] = str(vectors_path)
        producer_roles[role_name] = role_spec

    role_manifest = tmp_path / "roles.json"
    role_manifest.write_text(json.dumps({"schema": "latent-basemap-benchmark-roles-v1",
        "manifest_id": "synthetic-manifest", "source_vector_identity": source_identity,
        "source": {"shape": list(source.shape), "dtype": source.dtype.str},
        "roles": manifest_roles, "role_sizes": {k: len(v) for k, v in role_rows.items()},
        "role_arrays": role_arrays, "role_id_arrays": role_id_arrays,
        "role_array_sha256": role_array_sha, "role_id_sha256": role_id_sha}, sort_keys=True))
    role_manifest_sha = hashlib.sha256(role_manifest.read_bytes()).hexdigest()

    train_vectors = Path(producer_roles["train"]["vectors"])
    train_vectors_sha = hashlib.sha256(train_vectors.read_bytes()).hexdigest()
    gather_receipt = tmp_path / "gather.json"
    gather_receipt.write_text("{}")
    gather_sha = hashlib.sha256(gather_receipt.read_bytes()).hexdigest()
    graph_receipt = tmp_path / "graph.json"
    graph_receipt.write_text(json.dumps({"source_manifest_id": "synthetic-manifest",
        "role_identity": {"ordered_ids_sha256": role_id_sha["train"],
                          "store_rows_sha256": role_array_sha["train"]},
        "source_vectors": {"path": str(train_vectors), "sha256": train_vectors_sha},
        "gather_receipt": {"path": str(gather_receipt), "sha256": gather_sha}}, sort_keys=True))
    graph_sha = hashlib.sha256(graph_receipt.read_bytes()).hexdigest()
    spec = {"role_manifest_path": str(role_manifest), "role_manifest_sha256": role_manifest_sha,
            "role_manifest_id": "synthetic-manifest", "inputs": {"source_vector_store_manifest": source_spec},
            "roles": producer_roles, "query_roles": ["dev_queries", "ref_heldout", "projection"],
            "graph_receipt_path": str(graph_receipt), "graph_receipt_sha256": graph_sha,
            "gather_receipt_path": str(gather_receipt), "gather_receipt_sha256": gather_sha,
            "output_dir": str(tmp_path / "search-output"), "gpu_memory_cap_bytes": 1024}
    spec_path = tmp_path / "source-search.json"
    spec_path.write_text(json.dumps(spec, sort_keys=True))

    # The public cache contains exactly the query-role global rows. Its two
    # shard boundaries differ from role order; reads must remain selector exact.
    public_roles = {"dev_queries": role_rows["dev_queries"],
                    "ref_heldout": role_rows["ref_heldout"],
                    "projection": role_rows["projection"]}
    _cache(tmp_path, source, public_roles).close()
    cache_bindings = {name: {"vectors_path": str(tmp_path / f"{name}.f16.npy"),
                             "selector_path": str(tmp_path / f"{name}.rows.npy")}
                      for name in public_roles}
    views = []
    def make_view(requested, read_chunk_rows, original_factory, counters):
        original = original_factory(requested, read_chunk_rows=read_chunk_rows)
        row_cache = VerifiedRoleReadCache(shape=source_spec["shape"], dtype=source_spec["dtype"],
                                          identity=source_identity, role_bindings=cache_bindings)
        view = CacheBackedVerifiedStore(original, row_cache, counters)
        views.append(view)
        return view

    class StopAtFirstGPUAllocation(Exception):
        pass
    class DummyPool:
        def set_limit(self, *, size):
            assert size == 1024
    def stop_empty(shape, dtype=None):
        # The actual build has completed its native metadata audit and opened
        # the inference view. Exercise one actual proxy read before stopping.
        assert len(views) == 2
        got = views[-1].read_rows([63, 40], dtype=np.float32)
        assert got.dtype == np.float32
        assert got.tobytes() == source[[63, 40]].astype(np.float32).tobytes()
        raise StopAtFirstGPUAllocation("expected metadata-only interception")
    cupy = SimpleNamespace(get_default_memory_pool=lambda: DummyPool(), empty=stop_empty,
                           float32=np.float32)
    cuvs = SimpleNamespace()
    neighbors = SimpleNamespace(cagra=object())
    monkeypatch.setitem(sys.modules, "cupy", cupy)
    monkeypatch.setitem(sys.modules, "cuvs", cuvs)
    monkeypatch.setitem(sys.modules, "cuvs.neighbors", neighbors)
    from basemap import run_controller
    monkeypatch.setattr(run_controller, "require_active_lease", lambda: {"controller_id": "test"})

    result, counters = run_frozen_producer(projection_search, spec_path, source_spec, make_view)
    assert result["status"] == "failed"
    assert "expected metadata-only interception" in result["error"]
    assert counters == {"open_calls": 2, "read_calls": 1, "requested_rows": 2}
    assert all(view._closed for view in views)
    assert not (tmp_path / "source-0.npy").read_bytes() == b""


class _ArrayStore:
    def __init__(self, array):
        self.array = array
        self.dtype = array.dtype
        self.shape = array.shape
        self.identity = {"test": "original"}

    def read_rows(self, rows, dtype=None):
        result = self.array[rows]
        return result.astype(dtype) if dtype is not None else result.copy()

    def release(self):
        pass
