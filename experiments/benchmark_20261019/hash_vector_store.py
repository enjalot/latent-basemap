"""Create exact per-row BLAKE2b-128 vector digests with bounded memory."""
from __future__ import annotations

import argparse
import hashlib
import json
import mmap
import os
from pathlib import Path
import time

import numpy as np


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(16 << 20), b""):
            h.update(block)
    return h.hexdigest()


def extract_many(sources: list[dict], output: Path, *, expected_dtype: str | None = None,
                 expected_dim: int | None = None, block_rows: int = 8192,
                 source_manifest: Path | None = None,
                 receipt_path: Path | None = None) -> dict:
    started = time.monotonic()
    if not sources:
        raise ValueError("at least one source array is required")
    arrays = []
    for record in sources:
        fmt = record.get("format", "npy")
        path = Path(record["path"])
        if fmt == "npy":
            x = np.load(path, mmap_mode="r", allow_pickle=False)
        elif fmt == "raw":
            x = np.memmap(path, mode="r", dtype=np.dtype(record["dtype"]),
                          shape=tuple(record["shape"]), order="C")
            trailing = path.stat().st_size - x.nbytes
            declared_trailing = int(record.get("ignored_trailing_bytes", 0))
            if trailing != declared_trailing or trailing < 0 or trailing >= x.shape[1] * x.dtype.itemsize:
                raise ValueError(f"raw input trailing bytes do not match declared whole-row policy: {path}")
        else:
            raise ValueError(f"unsupported source format {fmt!r}: {path}")
        arrays.append(x)
    first = arrays[0]
    for record, x in zip(sources, arrays):
        source = Path(record["path"])
        if x.ndim != 2 or not x.flags.c_contiguous:
            raise ValueError(f"source must be a C-contiguous rank-2 array: {source}")
        if x.dtype != first.dtype or x.shape[1] != first.shape[1]:
            raise ValueError(f"source shard shape/dtype mismatch: {source}")
        if expected_dtype is not None and x.dtype.str != expected_dtype:
            raise ValueError(f"source dtype {x.dtype.str} != required {expected_dtype}")
        if expected_dim is not None and x.shape[1] != expected_dim:
            raise ValueError(f"source dimension {x.shape[1]} != required {expected_dim}")
    n = sum(int(x.shape[0]) for x in arrays)
    output.parent.mkdir(parents=True, exist_ok=True)
    digest_out = np.lib.format.open_memmap(output, mode="w+", dtype="V16", shape=(n,))
    file_receipts = []
    offset = 0
    for record, x in zip(sources, arrays):
        source = Path(record["path"])
        file_sha = hashlib.sha256()
        if record.get("format", "npy") == "npy":
            with source.open("rb") as handle:
                file_sha.update(handle.read(int(x.offset)))
        for start in range(0, x.shape[0], block_rows):
            stop = min(start + block_rows, x.shape[0])
            block = np.asarray(x[start:stop])
            raw = memoryview(block).cast("B")
            file_sha.update(raw)
            for j, row in enumerate(block):
                digest_out[offset + start + j] = np.void(hashlib.blake2b(memoryview(row).cast("B"), digest_size=16).digest())
            del raw, block
            # Prevent the OS page cache behind the mapped source/output arrays
            # from accumulating in this process's resident set on long scans.
            x._mmap.madvise(mmap.MADV_DONTNEED)
            digest_out.flush()
            digest_out._mmap.madvise(mmap.MADV_DONTNEED)
        trailing_bytes = source.stat().st_size - x.nbytes if record.get("format") == "raw" else 0
        if trailing_bytes:
            with source.open("rb") as handle:
                handle.seek(x.nbytes)
                tail = handle.read(trailing_bytes)
            file_sha.update(tail)
        st = source.stat()
        file_receipts.append({"path": str(source), "format": record.get("format", "npy"),
                              "shape": list(x.shape), "dtype": x.dtype.str,
                              "bytes": st.st_size, "mtime_ns": st.st_mtime_ns,
                              "sha256": file_sha.hexdigest(),
                              "ignored_trailing_bytes": trailing_bytes})
        offset += int(x.shape[0])
    digest_out.flush()
    digest_sha = sha(output)
    result = {
        "schema": "benchmark-exact-vector-digests-v1",
        "status": "complete",
        "scanner_code": {"path": str(Path(__file__).resolve()),
                         "sha256": sha(Path(__file__).resolve())},
        "sources": file_receipts,
        "source_manifest": None if source_manifest is None else {
            "path": str(source_manifest), "sha256": sha(source_manifest), "bytes": source_manifest.stat().st_size},
        "rows": n,
        "dimension": int(first.shape[1]),
        "source_dtype": first.dtype.str,
        "digests": {"path": str(output), "dtype": "V16", "shape": [n],
                    "algorithm": "BLAKE2b-128 over each stored row's exact bytes in C order",
                    "sha256": digest_sha, "bytes": output.stat().st_size},
        "checks": {"source_values_read_for_identity_hashing": True,
                   "source_bytes_may_include_protected_or_sealed_rows": True,
                   "sealed_role_vectors_extracted_for_evaluation": False,
                   "inference_or_scoring_performed": False,
                   "test_outcomes_read": False, "rows_hashed": n,
                   "zero_hash_digest_rows": int(np.count_nonzero(digest_out == np.void(bytes(16))))},
        "seconds": time.monotonic() - started,
    }
    del digest_out
    receipt = receipt_path or output.with_name("vector-digest-receipt.json")
    tmp = receipt.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    os.replace(tmp, receipt)
    return result


def extract(source: Path, output: Path, *, expected_dtype: str | None = None,
            expected_dim: int | None = None, block_rows: int = 8192) -> dict:
    return extract_many([{"path": str(source), "format": "npy"}], output, expected_dtype=expected_dtype,
                        expected_dim=expected_dim, block_rows=block_rows)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--source", type=Path)
    ap.add_argument("--sources-manifest", type=Path)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--expected-dtype")
    ap.add_argument("--expected-dim", type=int)
    ap.add_argument("--block-rows", type=int, default=8192)
    ap.add_argument("--receipt", type=Path)
    a = ap.parse_args()
    if a.sources_manifest:
        manifest = json.loads(a.sources_manifest.read_text())
        sources = manifest.get("source_records")
        if sources is None:
            sources = [{"path": item, "format": "npy"} for item in manifest["sources"]]
        result = extract_many(sources, a.output, expected_dtype=a.expected_dtype,
                              expected_dim=a.expected_dim, block_rows=a.block_rows,
                              source_manifest=a.sources_manifest, receipt_path=a.receipt)
    else:
        if a.source is None:
            ap.error("--source is required unless --sources-manifest is provided")
        result = extract(a.source, a.output, expected_dtype=a.expected_dtype,
                         expected_dim=a.expected_dim, block_rows=a.block_rows)
    print(json.dumps(result, indent=2))
