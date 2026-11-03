"""Verified, bounded reads from ordered NPY/raw benchmark vector shards.

Source payload hashes come from the independently executed digest scanner.
Every opening rechecks its receipt and manifest hashes, file stat, array header,
and concatenation order. Reading a role never copies an entire corpus and never
retains all touched source pages in this process's resident set.
"""
from __future__ import annotations

import hashlib
import json
import mmap
from pathlib import Path

import numpy as np


def file_sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _read_bound_json(path, digest):
    path = Path(path).resolve()
    if not isinstance(digest, str) or len(digest) != 64 or file_sha(path) != digest:
        raise ValueError(f"JSON artifact SHA mismatch: {path}")
    return path, json.loads(path.read_text())


def _store_witness(value, path, digest, size):
    if isinstance(value, dict):
        got_path = value.get("path") or value.get("file")
        got_sha = value.get("sha256") or value.get("file_sha256")
        got_size = value.get("bytes") or value.get("size_bytes")
        if got_sha == digest and got_size == size:
            if got_path is None or str(Path(got_path).resolve()) == str(path):
                return True
        return any(_store_witness(v, path, digest, size) for v in value.values())
    if isinstance(value, list):
        return any(_store_witness(v, path, digest, size) for v in value)
    return False


class VerifiedVectorStore:
    """NumPy-like row access; each returned array owns its copied vector data."""

    ndim = 2

    def __init__(self, records, *, expected_shape, expected_dtype, identity,
                 read_chunk_rows=8192):
        if read_chunk_rows < 1 or read_chunk_rows > 16384:
            raise ValueError("source read chunks must be between 1 and 16384 rows")
        self.read_chunk_rows = read_chunk_rows
        self.identity = identity
        self.arrays = []
        self.records = records
        self.dtype = np.dtype(expected_dtype)
        self.shape = tuple(int(x) for x in expected_shape)
        if len(self.shape) != 2 or min(self.shape) < 1:
            raise ValueError("source must have a positive rank-two shape")
        paths = []
        try:
            for record in records:
                path = Path(record["path"]).resolve()
                digest = record.get("sha256", "")
                if len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
                    raise ValueError(f"source has no verified payload SHA256: {path}")
                stat = path.stat()
                if stat.st_size != record["bytes"] or stat.st_mtime_ns != record["mtime_ns"]:
                    raise ValueError(f"source changed after verification: {path}")
                fmt = record.get("format", "npy")
                if fmt == "npy":
                    array = np.load(path, mmap_mode="r", allow_pickle=False)
                elif fmt == "raw":
                    shape = tuple(record["shape"])
                    array = np.memmap(path, mode="r", dtype=np.dtype(record["dtype"]), shape=shape)
                    trailing = stat.st_size - array.nbytes
                    if trailing != record.get("ignored_trailing_bytes", 0) or not 0 <= trailing < array.shape[1] * array.dtype.itemsize:
                        raise ValueError(f"raw source whole-row/tail policy changed: {path}")
                else:
                    raise ValueError(f"unsupported vector storage format: {fmt}")
                self.arrays.append(array)
                paths.append(str(path))
                if (array.ndim != 2 or not array.flags.c_contiguous or
                        array.dtype != self.dtype or array.shape[1] != self.shape[1] or
                        list(array.shape) != list(record["shape"]) or
                        array.dtype != np.dtype(record["dtype"])):
                    raise ValueError(f"source header does not match verified shape/dtype: {path}")
            if len(set(paths)) != len(paths):
                raise ValueError("duplicate source shard path in declared concatenation")
            self.offsets = np.r_[0, np.cumsum([len(a) for a in self.arrays], dtype=np.int64)]
            if int(self.offsets[-1]) != self.shape[0]:
                raise ValueError("verified shard counts do not equal declared source rows")
        except BaseException:
            self.close()
            raise

    def __len__(self):
        return self.shape[0]

    def read_rows(self, rows, dtype=None):
        rows = np.asarray(rows)
        scalar = rows.ndim == 0
        if scalar:
            rows = rows.reshape(1)
        if rows.ndim != 1 or rows.dtype.kind not in "iu":
            raise ValueError("source selectors must be a one-dimensional integer array")
        if rows.size and (int(rows.min()) < 0 or int(rows.max()) >= len(self)):
            raise ValueError("source selector is out of bounds")
        rows = rows.astype(np.int64, copy=False)
        result = np.empty((len(rows), self.shape[1]), dtype=self.dtype if dtype is None else dtype)
        order = np.argsort(rows, kind="stable")
        sorted_rows = rows[order]
        shard_ids = np.searchsorted(self.offsets[1:], sorted_rows, side="right")
        boundaries = np.r_[0, np.flatnonzero(shard_ids[1:] != shard_ids[:-1]) + 1, len(rows)]
        for lo, hi in zip(boundaries[:-1], boundaries[1:]):
            if lo == hi:
                continue
            shard = int(shard_ids[lo])
            array = self.arrays[shard]
            for begin in range(int(lo), int(hi), self.read_chunk_rows):
                end = min(begin + self.read_chunk_rows, int(hi))
                local = sorted_rows[begin:end] - self.offsets[shard]
                copied = array[local]
                result[order[begin:end]] = copied
                del copied
                self._release(array)
        return result[0] if scalar else result

    def __getitem__(self, key):
        if isinstance(key, slice):
            start, stop, step = key.indices(len(self))
            key = np.arange(start, stop, step, dtype=np.int64)
        return self.read_rows(key)

    def __array__(self, dtype=None, copy=None):
        out_dtype = self.dtype if dtype is None else np.dtype(dtype)
        if len(self) * self.shape[1] * out_dtype.itemsize > 4 * 1024**3:
            raise MemoryError("whole-store conversion exceeds 4 GiB; use role selectors and bounded reads")
        return self.read_rows(np.arange(len(self), dtype=np.int64), dtype=out_dtype)

    @staticmethod
    def _release(array):
        mapped = getattr(array, "_mmap", None)
        if mapped is not None and not mapped.closed and hasattr(mapped, "madvise"):
            mapped.madvise(mmap.MADV_DONTNEED)

    def release(self):
        for array in self.arrays:
            self._release(array)

    def close(self):
        for array in self.arrays:
            mapped = getattr(array, "_mmap", None)
            if mapped is not None and not mapped.closed:
                mapped.close()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()


class IndexedVectorStore(VerifiedVectorStore):
    """Selected cached vectors addressed only by their original global rows."""

    def __init__(self, vectors, source_rows, *, global_shape, expected_dtype,
                 identity, read_chunk_rows=8192):
        super().__init__([vectors], expected_shape=vectors["shape"],
                         expected_dtype=expected_dtype, identity=identity,
                         read_chunk_rows=read_chunk_rows)
        try:
            path = Path(source_rows["path"]).resolve()
            stat = path.stat()
            if (stat.st_size != source_rows["bytes"] or
                    stat.st_mtime_ns != source_rows["mtime_ns"] or
                    file_sha(path) != source_rows["sha256"]):
                raise ValueError("indexed source-row mapping changed after verification")
            rows = np.load(path, mmap_mode="r", allow_pickle=False)
            self.arrays.append(rows)
            if (rows.ndim != 1 or rows.dtype.kind not in "iu" or
                    rows.dtype != np.dtype(source_rows["dtype"]) or
                    list(rows.shape) != source_rows["shape"] or
                    len(rows) != self.shape[0] or not len(rows) or
                    int(rows[0]) < 0 or int(rows[-1]) >= global_shape[0] or
                    np.any(rows[1:] <= rows[:-1])):
                raise ValueError("indexed source rows must be unique, sorted global IDs aligned to the cache")
            if self.shape[1] != global_shape[1] or self.shape[0] > global_shape[0]:
                raise ValueError("indexed cache shape differs from the global source")
            self.available_source_rows = rows
            self.cached_rows = len(rows)
            self.shape = tuple(global_shape)
            self.release()
        except BaseException:
            self.close()
            raise

    def read_rows(self, rows, dtype=None):
        rows = np.asarray(rows)
        scalar = rows.ndim == 0
        if scalar:
            rows = rows.reshape(1)
        if rows.ndim != 1 or rows.dtype.kind not in "iu":
            raise ValueError("source selectors must be a one-dimensional integer array")
        if rows.size and (int(rows.min()) < 0 or int(rows.max()) >= len(self)):
            raise ValueError("source selector is out of bounds")
        positions = np.searchsorted(self.available_source_rows, rows)
        if (np.any(positions >= self.cached_rows) or
                not np.array_equal(self.available_source_rows[positions], rows)):
            raise ValueError("requested global source row is absent from the selected cache")
        result = super().read_rows(positions.astype(np.int64, copy=False), dtype=dtype)
        self._release(self.available_source_rows)
        return result[0] if scalar else result


def open_verified_store(source, *, read_chunk_rows=8192):
    """Open a registered source with either a single-store or sharded binding.

    Single-store fields: embedding_path, shape, dtype, source_store_identity
    (path/bytes/mtime_ns/sha256/verification_receipt_path/receipt SHA).
    Sharded fields: shape, dtype, vector_manifest_path/vector_manifest_sha256,
    vector_receipt_path/vector_receipt_sha256. A scanner receipt binds the
    ordered source manifest and every source file.
    """
    if source.get("vector_manifest_path"):
        manifest_path, manifest = _read_bound_json(source["vector_manifest_path"], source["vector_manifest_sha256"])
        receipt_path, receipt = _read_bound_json(source["vector_receipt_path"], source["vector_receipt_sha256"])
        manifest_binding = receipt.get("source_manifest", {})
        if (Path(manifest_binding.get("path", "")).resolve() != manifest_path or
                manifest_binding.get("sha256") != source["vector_manifest_sha256"]):
            raise ValueError("source receipt does not bind the ordered vector manifest")
        if receipt.get("status") != "complete":
            raise ValueError("source vector verification is not complete")
        if manifest.get("schema") == "monet-dino-pca768-selected-source-cache-v1":
            global_shape = [int(manifest["expected_rows"]), int(manifest["dimension"])]
            cached = int(manifest["cached_rows"])
            if (list(source["shape"]) != global_shape or
                    np.dtype(source["dtype"]) != np.dtype(manifest["dtype"]) or
                    cached < 1 or receipt.get("match_count") != cached or
                    receipt.get("mismatch_count") != 0):
                raise ValueError("indexed cache lacks complete row-digest verification")
            for key in ["vectors", "ordered_source_rows"]:
                if receipt.get(key) != manifest[key]:
                    raise ValueError(f"indexed cache manifest/receipt mismatch: {key}")
            if manifest["vectors"]["shape"] != [cached, global_shape[1]]:
                raise ValueError("indexed vector cache row count mismatch")
            identity = {"vector_manifest_path": str(manifest_path),
                        "vector_manifest_sha256": source["vector_manifest_sha256"],
                        "vector_receipt_path": str(receipt_path),
                        "vector_receipt_sha256": source["vector_receipt_sha256"]}
            return IndexedVectorStore(manifest["vectors"], manifest["ordered_source_rows"],
                                      global_shape=global_shape, expected_dtype=source["dtype"],
                                      identity=identity, read_chunk_rows=read_chunk_rows)
        records = receipt["sources"]
        declared = manifest.get("source_records")
        if declared is None:
            declared = [{"path": p, "format": "npy"} for p in manifest["sources"]]
        if len(records) != len(declared):
            raise ValueError("source receipt and manifest have different shard counts")
        for actual, expected in zip(records, declared):
            if Path(actual["path"]).resolve() != Path(expected["path"]).resolve():
                raise ValueError("source receipt and manifest have different shard order")
            for field in ["format", "shape", "dtype", "ignored_trailing_bytes"]:
                default = {"format": "npy", "ignored_trailing_bytes": 0}.get(field)
                if field in expected and actual.get(field, default) != expected[field]:
                    raise ValueError(f"source manifest/receipt mismatch: {field}")
        if (list(source["shape"]) != [manifest["expected_rows"], manifest["dimension"]] or
                source["shape"][0] != receipt["rows"] or source["shape"][1] != receipt["dimension"] or
                np.dtype(source["dtype"]) != np.dtype(manifest["dtype"]) or
                np.dtype(source["dtype"]) != np.dtype(receipt["source_dtype"])):
            raise ValueError("source total shape/dtype does not match verification")
        identity = {"vector_manifest_path": str(manifest_path), "vector_manifest_sha256": source["vector_manifest_sha256"],
                    "vector_receipt_path": str(receipt_path), "vector_receipt_sha256": source["vector_receipt_sha256"]}
    else:
        identity = source["source_store_identity"]
        path = Path(source["embedding_path"]).resolve()
        if path != Path(identity["path"]).resolve():
            raise ValueError("source store path differs from its verified identity")
        _, witness = _read_bound_json(identity["verification_receipt_path"], identity["verification_receipt_sha256"])
        if not _store_witness(witness, path, identity["sha256"], identity["bytes"]):
            raise ValueError("source hash/size absent from bound upstream receipt")
        records = [{**identity, "format": "npy", "shape": list(source["shape"]), "dtype": np.dtype(source["dtype"]).str}]
    return VerifiedVectorStore(records, expected_shape=source["shape"], expected_dtype=source["dtype"],
                               identity=identity, read_chunk_rows=read_chunk_rows)
