"""Extract stable BLAKE2b-128 family keys from row-aligned corpus parquet shards."""
from __future__ import annotations

import argparse
import hashlib
import json
import mmap
import os
from pathlib import Path
import time

import numpy as np
import pyarrow.parquet as pq


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(8 << 20), b""):
            h.update(block)
    return h.hexdigest()


def extract(manifest_path: Path, source_receipt_path: Path, parquet_dir: Path,
            family_field: str, output_path: Path, receipt_path: Path,
            batch_rows: int = 65_536) -> dict:
    started = time.monotonic()
    manifest_path, source_receipt_path = manifest_path.resolve(), source_receipt_path.resolve()
    parquet_dir = parquet_dir.resolve()
    manifest, source_receipt = json.loads(manifest_path.read_text()), json.loads(source_receipt_path.read_text())
    manifest_sha, vector_receipt_sha = sha(manifest_path), sha(source_receipt_path)
    binding = source_receipt.get("source_manifest") or {}
    if (source_receipt.get("status") != "complete" or
            Path(binding.get("path", "")).resolve() != manifest_path or
            binding.get("sha256") != manifest_sha):
        raise ValueError("exact-vector receipt must verify the ordered vector manifest")
    vectors = manifest.get("source_records")
    if vectors is None:
        vectors = [{"path": p, "format": "npy"} for p in manifest["sources"]]
    if len(vectors) != len(source_receipt["sources"]):
        raise ValueError("vector receipt and manifest have different shard counts")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output = np.lib.format.open_memmap(output_path, mode="w+", dtype="V16",
                                       shape=(int(manifest["expected_rows"]),))
    source_records, global_offset = [], 0
    value_stream_hash = hashlib.sha256()
    try:
        for vector_spec, vector_receipt in zip(vectors, source_receipt["sources"]):
            vector_path = Path(vector_receipt["path"]).resolve()
            if Path(vector_spec["path"]).resolve() != vector_path:
                raise ValueError("vector receipt and source manifest order differs")
            vector_stat = vector_path.stat()
            if (vector_stat.st_size, vector_stat.st_mtime_ns) != (vector_receipt["bytes"], vector_receipt["mtime_ns"]):
                raise ValueError(f"vector source changed since exact-vector digest scan: {vector_path}")
            parquet_path = parquet_dir / f"{vector_path.stem}.parquet"
            st_before = parquet_path.stat()
            pf = pq.ParquetFile(parquet_path)
            rows = int(vector_receipt["shape"][0])
            if pf.metadata.num_rows != rows:
                raise ValueError(f"row-aligned parquet/vector count differs: {parquet_path}")
            if family_field not in pf.schema_arrow.names:
                raise ValueError(f"missing registered family field {family_field}: {parquet_path}")
            local_rows = 0
            field_hash = hashlib.sha256()
            for batch in pf.iter_batches(columns=[family_field], batch_size=batch_rows):
                values = batch.column(0).to_pylist()
                keys = np.empty(len(values), dtype="V16")
                for j, value in enumerate(values):
                    if value is None or not str(value):
                        raise ValueError(f"null/empty {family_field} at {parquet_path} row {local_rows+j}")
                    raw = str(value).encode("utf-8")
                    # Length-prefix the canonical value stream to make its digest
                    # unambiguous across adjacent values.
                    length = len(raw).to_bytes(8, "little")
                    field_hash.update(length); field_hash.update(raw)
                    value_stream_hash.update(length); value_stream_hash.update(raw)
                    keys[j] = np.void(hashlib.blake2b(raw, digest_size=16).digest())
                end = local_rows + len(values)
                output[global_offset+local_rows:global_offset+end] = keys
                output.flush()
                output._mmap.madvise(mmap.MADV_DONTNEED)
                local_rows = end
            if local_rows != rows:
                raise ValueError(f"parquet batches cover {local_rows} rows, expected {rows}: {parquet_path}")
            metadata_bytes = json.dumps(pf.metadata.to_dict(), sort_keys=True,
                                        separators=(",", ":"), default=str).encode()
            metadata_sha = hashlib.sha256(metadata_bytes).hexdigest()
            st = parquet_path.stat()
            if (st.st_size, st.st_ino, st.st_mtime_ns) != (st_before.st_size, st_before.st_ino, st_before.st_mtime_ns):
                raise ValueError(f"parquet changed during identity extraction: {parquet_path}")
            source_records.append({"vector_path": str(vector_path), "vector_rows": rows,
                                   "global_start": global_offset, "parquet_path": str(parquet_path),
                                   "vector_bytes": vector_stat.st_size,
                                   "vector_mtime_ns": vector_stat.st_mtime_ns,
                                   "vector_sha256": vector_receipt["sha256"],
                                   "parquet_bytes": st.st_size, "parquet_mtime_ns": st.st_mtime_ns,
                                   "parquet_inode": st.st_ino, "parquet_metadata_sha256": metadata_sha,
                                   "parquet_rows": pf.metadata.num_rows,
                                   "family_field": family_field,
                                   "family_value_stream_sha256": field_hash.hexdigest()})
            global_offset += rows
        if global_offset != int(manifest["expected_rows"]):
            raise ValueError("family sidecar total row count differs from source manifest")
        output.flush()
    finally:
        output._mmap.close()
    receipt = {
        "schema": "benchmark-text-family-sidecar-v1", "status": "verified",
        "dataset_id": manifest["dataset_id"],
        "source_vector_manifest": {"path": str(manifest_path), "sha256": manifest_sha},
        "source_vector_receipt": {"path": str(source_receipt_path), "sha256": vector_receipt_sha},
        "family_field": family_field,
        "family_key_encoding": "BLAKE2b-128 of exact UTF-8 encoding of str(source_field_value); no URL canonicalization",
        "family_rows": global_offset,
        "family_sidecar": {"path": str(output_path), "dtype": "V16", "shape": [global_offset],
                           "sha256": sha(output_path), "bytes": output_path.stat().st_size},
        "row_order": "exact concatenation order of source_vector_manifest; every parquet stem matched vector stem and per-shard row count",
        "parquet_value_stream_sha256": value_stream_hash.hexdigest(),
        "sources": source_records,
        "checks": {"source_vector_values_opened": False,
                   "source_metadata_family_values_read": True,
                   "null_or_empty_family_values": 0,
                   "sealed_role_vectors_extracted_for_evaluation": False,
                   "inference_or_scoring_performed": False, "test_outcomes_read": False},
        "seconds": time.monotonic()-started,
    }
    tmp = receipt_path.with_suffix(receipt_path.suffix + ".tmp")
    tmp.parent.mkdir(parents=True, exist_ok=True)
    tmp.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n")
    os.replace(tmp, receipt_path)
    return receipt


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--source-receipt", type=Path, required=True)
    ap.add_argument("--parquet-dir", type=Path, required=True)
    ap.add_argument("--family-field", required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--receipt", type=Path, required=True)
    a = ap.parse_args()
    print(json.dumps(extract(a.manifest, a.source_receipt, a.parquet_dir, a.family_field,
                              a.output, a.receipt), indent=2))


if __name__ == "__main__":
    main()
