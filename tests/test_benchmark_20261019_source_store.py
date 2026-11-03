import json

import numpy as np
import pytest

from experiments.benchmark_20261019.source_store import file_sha, open_verified_store


def fixture_source(tmp_path):
    left = np.arange(12, dtype=np.float32).reshape(4, 3)
    right = np.arange(12, 30, dtype=np.float32).reshape(6, 3)
    np.save(tmp_path / "left.npy", left)
    right.tofile(tmp_path / "right.raw")
    with (tmp_path / "right.raw").open("ab") as stream:
        stream.write(b"tail")
    records = []
    for name, fmt, value, tail in [("left.npy", "npy", left, 0), ("right.raw", "raw", right, 4)]:
        path = tmp_path / name
        records.append({"path": str(path), "format": fmt, "shape": list(value.shape),
                        "dtype": value.dtype.str, "ignored_trailing_bytes": tail,
                        "bytes": path.stat().st_size, "mtime_ns": path.stat().st_mtime_ns,
                        "sha256": file_sha(path)})
    manifest = {"source_records": records, "expected_rows": 10, "dimension": 3, "dtype": "<f4"}
    mp = tmp_path / "source.json"
    mp.write_text(json.dumps(manifest))
    receipt = {"status": "complete", "sources": records, "rows": 10, "dimension": 3,
               "source_dtype": "<f4", "source_manifest": {"path": str(mp), "sha256": file_sha(mp)}}
    rp = tmp_path / "receipt.json"
    rp.write_text(json.dumps(receipt))
    source = {"shape": [10, 3], "dtype": "float32", "vector_manifest_path": str(mp),
              "vector_manifest_sha256": file_sha(mp), "vector_receipt_path": str(rp),
              "vector_receipt_sha256": file_sha(rp)}
    return source, np.concatenate([left, right])


def test_verified_shards_preserve_arbitrary_order_and_raw_tail(tmp_path):
    source, expected = fixture_source(tmp_path)
    with open_verified_store(source, read_chunk_rows=2) as store:
        indices = np.array([9, 0, 4, 3, 4, 1])
        np.testing.assert_array_equal(store[indices], expected[indices])
        np.testing.assert_array_equal(store[2:8], expected[2:8])
        np.testing.assert_array_equal(store[7], expected[7])
        assert store.read_rows(indices, dtype=np.float64).dtype == np.float64
        assert store[np.empty(0, dtype=np.int64)].shape == (0, 3)
        with pytest.raises(ValueError, match="bounds"):
            store[np.array([-1])]
        with pytest.raises(ValueError, match="bounds"):
            store[np.array([10])]
    assert all(array._mmap.closed for array in store.arrays)


def test_source_rejects_changed_manifest_receipt_and_payload_stat(tmp_path):
    source, _ = fixture_source(tmp_path)
    mp = tmp_path / "source.json"
    original = mp.read_text()
    mp.write_text(original + " ")
    with pytest.raises(ValueError, match="SHA mismatch"):
        open_verified_store(source)
    mp.write_text(original)
    with (tmp_path / "right.raw").open("ab") as stream:
        stream.write(b"changed")
    with pytest.raises(ValueError, match="source changed"):
        open_verified_store(source)


def test_source_rejects_different_order_even_if_manifest_rehashed(tmp_path):
    source, _ = fixture_source(tmp_path)
    mp = tmp_path / "source.json"
    manifest = json.loads(mp.read_text())
    manifest["source_records"].reverse()
    mp.write_text(json.dumps(manifest))
    source["vector_manifest_sha256"] = file_sha(mp)
    with pytest.raises(ValueError, match="does not bind"):
        open_verified_store(source)


def indexed_source(tmp_path, global_rows=(1, 4, 8)):
    vectors = np.arange(9, dtype=np.float16).reshape(3, 3)
    rows = np.array(global_rows, dtype=np.uint32)
    np.save(tmp_path / "cache.npy", vectors)
    np.save(tmp_path / "rows.npy", rows)
    def record(name, value):
        path = tmp_path / name
        return {"path": str(path), "shape": list(value.shape), "dtype": value.dtype.str,
                "bytes": path.stat().st_size, "mtime_ns": path.stat().st_mtime_ns,
                "sha256": file_sha(path)}
    manifest = {"schema": "monet-dino-pca768-selected-source-cache-v1",
                "expected_rows": 10, "dimension": 3, "dtype": "<f2", "cached_rows": 3,
                "vectors": record("cache.npy", vectors), "ordered_source_rows": record("rows.npy", rows)}
    mp = tmp_path / "manifest.json"; mp.write_text(json.dumps(manifest))
    receipt = {"status": "complete", "match_count": 3, "mismatch_count": 0,
               "source_manifest": {"path": str(mp), "sha256": file_sha(mp)},
               "vectors": manifest["vectors"], "ordered_source_rows": manifest["ordered_source_rows"]}
    rp = tmp_path / "receipt.json"; rp.write_text(json.dumps(receipt))
    source = {"shape": [10, 3], "dtype": "<f2", "vector_manifest_path": str(mp),
              "vector_manifest_sha256": file_sha(mp), "vector_receipt_path": str(rp),
              "vector_receipt_sha256": file_sha(rp)}
    return source, vectors


def test_indexed_cache_uses_global_ids_and_rejects_missing_rows(tmp_path):
    source, vectors = indexed_source(tmp_path)
    with open_verified_store(source, read_chunk_rows=2) as store:
        assert len(store) == 10 and store.cached_rows == 3
        np.testing.assert_array_equal(store[[8, 1, 4, 8]], vectors[[2, 0, 1, 2]])
        np.testing.assert_array_equal(store[4], vectors[1])
        assert store[np.empty(0, dtype=np.int64)].shape == (0, 3)
        with pytest.raises(ValueError, match="absent"):
            store[[0]]  # A valid cache-local row must never alias global source row zero.
        with pytest.raises(ValueError, match="absent"):
            store[[9]]  # searchsorted at the end must fail before indexing.
    assert all(a._mmap.closed for a in store.arrays)


def test_indexed_cache_rejects_unsorted_and_duplicate_mapping(tmp_path):
    source, _ = indexed_source(tmp_path, (1, 8, 4))
    with pytest.raises(ValueError, match="unique, sorted"):
        open_verified_store(source)
    source, _ = indexed_source(tmp_path, (1, 4, 4))
    with pytest.raises(ValueError, match="unique, sorted"):
        open_verified_store(source)
