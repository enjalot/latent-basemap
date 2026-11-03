import hashlib
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace
import types

import numpy as np
import pytest

from experiments.benchmark_20261019 import verified_read_cache_v2 as wrapper


class _OriginalStore:
    def __init__(self, matrix):
        self.matrix = matrix
        self.shape = matrix.shape
        self.dtype = matrix.dtype
        self.identity = {"source": "fixture"}
        self.records = [{"path": "fixture-source.npy"}]
        self.offsets = np.array([0], dtype=np.int64)
        self.read_chunk_rows = 64
        self.closed = False

    def __len__(self):
        return self.shape[0]

    def read_rows(self, rows, dtype=None):
        out = self.matrix[np.asarray(rows, dtype=np.int64)]
        return out.astype(dtype, copy=False) if dtype is not None else out

    def release(self):
        pass

    def close(self):
        self.closed = True


def test_v2_build_facade_preserves_global_rows_dtype_order_and_fresh_opens(tmp_path):
    source = np.arange(60, dtype=np.float16).reshape(15, 4)
    selectors = np.array([11, 2, 8, 5], dtype=np.uint64)
    vectors_path = tmp_path / "role-vectors.npy"
    selector_path = tmp_path / "role-rows.npy"
    np.save(vectors_path, source[selectors])
    np.save(selector_path, selectors)
    role_bindings = {"selected": {
        "vectors_path": str(vectors_path), "selector_path": str(selector_path),
        "rows": len(selectors)}}
    source_spec = {"shape": [15, 4], "dtype": "<f2", "vector_manifest_path": "fixture"}
    opened = []

    def original_factory(requested_source, *, read_chunk_rows=8192):
        assert requested_source == source_spec
        store = _OriginalStore(source)
        opened.append(store)
        return store

    source_module = SimpleNamespace(open_verified_store=original_factory)
    calls = []

    class Producer:
        @staticmethod
        def build(_spec_path):
            # Native audit/build boundaries may open independently; each must
            # receive a fresh facade over the same original global row IDs.
            for request in ([5, 11, 2], np.array([8, 2], dtype=np.uint64)):
                store = source_module.open_verified_store(source_spec)
                values = store.read_rows(request, dtype=np.float16)
                calls.append((np.asarray(request).copy(), values.copy(), values.dtype))
                store.close()
            return {"status": "complete"}

    result, counters = wrapper._run_build(
        Producer, Path("fixture-spec.json"), source_module, source_spec, role_bindings)
    assert result["status"] == "complete"
    assert counters == {"open_calls": 2, "read_calls": 2, "requested_rows": 5}
    assert len(opened) == 2 and all(store.closed for store in opened)
    for requested, values, dtype in calls:
        assert dtype == np.dtype(np.float16)
        np.testing.assert_array_equal(values, source[requested])


def test_v2_build_failure_after_open_closes_source_and_restores_factory(tmp_path):
    source = np.arange(12, dtype=np.float32).reshape(3, 4)
    rows = np.array([2, 0], dtype=np.int64)
    vectors_path, selector_path = tmp_path / "v.npy", tmp_path / "r.npy"
    np.save(vectors_path, source[rows]); np.save(selector_path, rows)
    bindings = {"role": {"vectors_path": str(vectors_path),
                          "selector_path": str(selector_path), "rows": 2}}
    source_spec = {"shape": [3, 4], "dtype": "<f4"}
    opened = []

    def original_factory(_source, *, read_chunk_rows=8192):
        store = _OriginalStore(source)
        opened.append(store)
        return store

    source_module = SimpleNamespace(open_verified_store=original_factory)
    counters = {"open_calls": 0, "read_calls": 0, "requested_rows": 0}

    class FailingProducer:
        @staticmethod
        def build(_spec_path):
            view = source_module.open_verified_store(source_spec)
            np.testing.assert_array_equal(view.read_rows([0]), source[[0]])
            raise RuntimeError("fixture failure after open/read")

    with pytest.raises(RuntimeError, match="after open/read"):
        wrapper._run_build(FailingProducer, Path("fixture.json"), source_module,
                           source_spec, bindings, counters=counters)
    assert counters == {"open_calls": 1, "read_calls": 1, "requested_rows": 1}
    assert len(opened) == 1 and opened[0].closed
    assert source_module.open_verified_store is original_factory


def test_v2_completion_requires_two_opens_and_bound_search_receipt():
    counts = {"open_calls": 2, "read_calls": 3, "requested_rows": 5}
    assert wrapper._producer_status({"status": "complete"}, counts, "a" * 64) == "complete"
    assert wrapper._producer_status({"status": "complete"}, {**counts, "open_calls": 1}, "a" * 64) == "failed"
    assert wrapper._producer_status({"status": "complete"}, counts, None) == "failed"
    assert wrapper._producer_status({"status": "failed"}, counts, "a" * 64) == "failed"


def test_actual_minilm_projection_search_stops_at_first_gpu_allocation(tmp_path, monkeypatch):
    """Exercise the frozen build/audit path with a root-reviewed Mini cache.

    The test is enabled by setting LATENT_MINILM_PUBLIC_CACHE_REVIEW to the
    independent all-row review JSON. It uses the real 512K search spec and
    stops at the first CUDA allocation, after role/source audits but before
    any GPU work or source-vector reads.
    """
    review_value = os.environ.get("LATENT_MINILM_PUBLIC_CACHE_REVIEW")
    if not review_value:
        pytest.skip("requires the independent MiniLM public-cache review receipt")

    from experiments.benchmark_20261019 import projection_search, source_store
    from experiments.benchmark_20261019 import public_role_cache_verifier

    campaign = Path("/data2/latent-basemap-research/benchmark-20261019")
    stage_path = campaign / "datasets/minilm-mix/public-source-cache-rowwise-v5-2m-v3/stage_receipt.json"
    manifest_path = campaign / "datasets/minilm-mix/roles-v5/manifest.json"
    audit_path = campaign / "reports/minilm-mix-role-independent-audit-v5d.json"
    base_spec_path = campaign / "matrix-templates-v7/minilm-mix-matrix-59dbe0122f60/512k/specs/source_search_rowwise_v5_public_v1.json"
    assert stage_path.is_file() and manifest_path.is_file() and audit_path.is_file()
    stage_receipt = json.loads(stage_path.read_text())
    review_path = Path(review_value).resolve()

    producer_spec = json.loads(base_spec_path.read_text())
    producer_spec["output_dir"] = str(tmp_path / "production-output-never-computed")
    producer_spec_path = tmp_path / "derived-source-search.json"
    producer_spec_path.write_text(json.dumps(producer_spec, sort_keys=True, indent=2) + "\n")
    def sha(path):
        return hashlib.sha256(Path(path).read_bytes()).hexdigest()

    producer_path = Path(projection_search.__file__).resolve()
    facade_path = Path(wrapper._cache_facade.__file__).resolve()
    verifier_path = Path(public_role_cache_verifier.__file__).resolve()
    store_path = Path(source_store.__file__).resolve()
    wrapper_spec = {
        "schema": wrapper.SCHEMA,
        "implementation": {"path": str(Path(wrapper.__file__).resolve()),
                           "sha256": sha(wrapper.__file__)},
        "cache_facade": {"path": str(facade_path), "sha256": sha(facade_path)},
        "producer": {"module": "experiments.benchmark_20261019.projection_search",
                     "path": str(producer_path), "sha256": sha(producer_path)},
        "projection_search_implementation": {"path": str(producer_path),
                                              "sha256": sha(producer_path)},
        "producer_spec": {"path": str(producer_spec_path), "sha256": sha(producer_spec_path),
                          "derived_from_path": str(base_spec_path),
                          "derived_from_sha256": sha(base_spec_path)},
        "cache_verifier": {"module": "experiments.benchmark_20261019.public_role_cache_verifier",
                           "path": str(verifier_path), "sha256": sha(verifier_path)},
        "source_store_implementation": {"path": str(store_path), "sha256": sha(store_path)},
        "role_manifest": {"path": str(manifest_path), "sha256": sha(manifest_path)},
        "role_audit": {"path": str(audit_path), "sha256": sha(audit_path)},
        "cache_roles": list(stage_receipt["roles"]),
        "cache": {"stage_receipt_path": str(stage_path), "stage_receipt_sha256": sha(stage_path),
                  "manager_review_path": str(review_path), "manager_review_sha256": sha(review_path),
                  "stage_implementation_path": stage_receipt["implementation"]["path"],
                  "stage_implementation_sha256": stage_receipt["implementation"]["sha256"]},
        "receipt_path": str(tmp_path / "wrapper-receipt.json"),
    }
    wrapper_spec_path = tmp_path / "wrapper-v2.json"
    wrapper_spec_path.write_text(json.dumps(wrapper_spec, sort_keys=True, indent=2) + "\n")
    packet = wrapper.verify_packet(wrapper_spec_path, wrapper_spec)
    producer, producer_path_arg, producer_spec_arg, store_module, source_spec, verified, _ = packet
    assert verified["role_bindings"]["proj_1m"]["cache_role"] == "proj_4m"
    assert verified["role_bindings"]["proj_1m"]["requested_rows"] == 1048576

    class _ReachedFirstAllocation(Exception):
        pass

    active_views = []
    original_view_class = wrapper._cache_facade.CacheBackedVerifiedStore

    class CapturingView(original_view_class):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            active_views.append(self)

    monkeypatch.setattr(wrapper._cache_facade, "CacheBackedVerifiedStore", CapturingView)

    role_manifest = json.loads(manifest_path.read_text())
    raw_witnesses = []

    def inspect_public_rows_before_stop(*_args, **_kwargs):
        assert active_views, "projection_search did not open its verified cached source"
        view = active_views[-1]
        rng = np.random.default_rng(91024)
        for role in ("dev_queries", "ref_heldout", "proj_1m"):
            selector_path = manifest_path.parent / role_manifest["role_arrays"][role]
            selectors = np.load(selector_path, mmap_mode="r", allow_pickle=False)
            random_position = int(rng.integers(0, len(selectors)))
            # Includes both endpoints, a seeded random row, a repeated row,
            # and a reversed request sequence through the production facade.
            positions = np.array([len(selectors) - 1, random_position, 0,
                                  random_position], dtype=np.int64)
            global_rows = np.asarray(selectors[positions], dtype=np.int64)
            original_raw = view._original_store.read_rows(global_rows, dtype=np.float32)
            cached_raw = view.read_rows(global_rows, dtype=np.float32)
            assert original_raw.dtype == cached_raw.dtype == np.dtype("float32")
            assert original_raw.shape == cached_raw.shape == (4, 384)
            assert np.ascontiguousarray(original_raw).tobytes() == np.ascontiguousarray(cached_raw).tobytes()
            original_norm = projection_search._read_block(original_raw, None, 0, len(original_raw))
            cached_norm = projection_search._read_block(cached_raw, None, 0, len(cached_raw))
            assert original_norm.dtype == cached_norm.dtype == np.dtype("float32")
            assert original_norm.shape == cached_norm.shape
            assert np.ascontiguousarray(original_norm).tobytes() == np.ascontiguousarray(cached_norm).tobytes()
            raw_witnesses.append({"role": role, "rows": global_rows.tolist(),
                                 "raw_sha256": hashlib.sha256(original_raw.tobytes()).hexdigest(),
                                 "normalized_sha256": hashlib.sha256(original_norm.tobytes()).hexdigest()})
            selectors._mmap.close()
        raise _ReachedFirstAllocation("test intercepted first CUDA allocation")

    fake_cupy = types.ModuleType("cupy")
    fake_cupy.float32 = np.float32
    fake_cupy.get_default_memory_pool = lambda: SimpleNamespace(set_limit=lambda **_: None)
    fake_cupy.empty = inspect_public_rows_before_stop
    fake_neighbors = types.ModuleType("cuvs.neighbors")
    fake_neighbors.cagra = SimpleNamespace()
    fake_cuvs = types.ModuleType("cuvs")
    fake_cuvs.__path__ = []
    monkeypatch.setitem(sys.modules, "cupy", fake_cupy)
    monkeypatch.setitem(sys.modules, "cuvs", fake_cuvs)
    monkeypatch.setitem(sys.modules, "cuvs.neighbors", fake_neighbors)
    from basemap import run_controller
    monkeypatch.setattr(run_controller, "require_active_lease", lambda: {"controller_id": "test-only"})

    result, counters = wrapper._run_build(producer, producer_path_arg, store_module,
                                          source_spec, verified["role_bindings"])
    assert result["status"] == "failed"
    assert "_ReachedFirstAllocation" in result["error"]
    assert counters["open_calls"] >= 2
    assert counters["requested_rows"] == 12
    assert [item["role"] for item in raw_witnesses] == ["dev_queries", "ref_heldout", "proj_1m"]
    assert all(view._closed and view._cache_store._closed for view in active_views)
    assert all(all(array._mmap.closed for array in view._original_store.arrays)
               for view in active_views)


def test_v2_role_resolution_uses_manifest_alias_and_rejects_test():
    producer_spec = {"query_roles": ["dev", "projection"], "roles": {
        "dev": {"manifest_role": "dev_queries"},
        "projection": {"manifest_role": "proj_1m"},
    }}
    manifest = {"role_sizes": {"dev_queries": 4096, "proj_1m": 1048576}}
    requested, aliases = wrapper._resolve_role_contract(
        producer_spec, manifest, ("dev_queries", "proj_4m"))
    assert requested == ("dev_queries", "proj_1m")
    assert aliases == {"proj_1m": "proj_4m"}
    producer_spec["query_roles"].append("test_queries")
    producer_spec["roles"]["test_queries"] = {"manifest_role": "test_queries"}
    with pytest.raises(ValueError, match="test query roles"):
        wrapper._resolve_role_contract(producer_spec, manifest, ("dev_queries", "proj_4m"))


def test_v2_role_resolution_rejects_uncached_full_size_role():
    producer_spec = {"query_roles": ["projection"], "roles": {
        "projection": {"manifest_role": "proj_4m"}}}
    with pytest.raises(ValueError, match="absent from staged public cache"):
        wrapper._resolve_role_contract(producer_spec, {"role_sizes": {"proj_4m": 4000000}},
                                       ("dev_queries", "ref_heldout", "proj_1m"))
