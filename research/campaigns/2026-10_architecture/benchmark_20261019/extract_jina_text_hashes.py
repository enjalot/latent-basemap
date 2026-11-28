"""Stream exact chunk-text identity keys for the registered Jina 30M source.

Only the source parquet ``chunk_text`` column is read. No text is persisted or
printed, and no embedding values, held-out results, inference, or scores are
opened or computed.
"""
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


def hash_text_values(values: list[str]) -> tuple[np.ndarray, bytes]:
    """Return global text keys and a framed stream digest input for tests/audits."""
    keys = np.empty(len(values), dtype="V16")
    framed_stream = bytearray()
    for i, value in enumerate(values):
        if value is None:
            raise ValueError("null chunk_text value")
        raw = str(value).encode("utf-8")
        framed = len(raw).to_bytes(8, "little") + raw
        framed_stream.extend(framed)
        keys[i] = np.void(hashlib.blake2b(raw, digest_size=16).digest())
    return keys, bytes(framed_stream)


def extract(*, vector_manifest_path: Path, vector_receipt_path: Path,
            producer_manifest_path: Path, chunk_root: Path,
            output_path: Path, receipt_path: Path,
            batch_rows: int = 8192) -> dict:
    started = time.monotonic()
    vm_path, vr_path = vector_manifest_path.resolve(), vector_receipt_path.resolve()
    pm_path, chunk_root = producer_manifest_path.resolve(), chunk_root.resolve()
    vm, vr, pm = (json.loads(p.read_text()) for p in (vm_path, vr_path, pm_path))
    vm_sha, vr_sha, pm_sha = sha(vm_path), sha(vr_path), sha(pm_path)
    binding = vr.get("source_manifest", {})
    if vr.get("status") != "complete" or Path(binding.get("path", "")).resolve() != vm_path or binding.get("sha256") != vm_sha:
        raise ValueError("exact-vector receipt does not bind the ordered vector manifest")
    n = int(vm.get("expected_rows", vr.get("rows", -1)))
    if n != 30_000_000 or int(vr.get("rows", -1)) != n:
        raise ValueError("registered Jina multilingual source must have exactly 30M rows")
    blocks = pm.get("blocks")
    if not isinstance(blocks, list) or len(blocks) != 23 or sum(int(b["rows"]) for b in blocks) != n:
        raise ValueError("producer manifest must bind 23 ordered blocks covering 30M rows")
    records = vm.get("source_records")
    if records is None:
        records = [{"path": p, "shape": r["shape"], "dtype": r["dtype"]}
                   for p, r in zip(vm["sources"], vr["sources"])]
    if len(records) != len(vr["sources"]):
        raise ValueError("vector manifest/receipt shard counts differ")
    for spec, rec in zip(records, vr["sources"]):
        if Path(spec["path"]).resolve() != Path(rec["path"]).resolve():
            raise ValueError("vector source order differs from its digest receipt")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output = np.lib.format.open_memmap(output_path, mode="w+", dtype="V16", shape=(n,))
    global_row, block_receipts = 0, []
    text_stream = hashlib.sha256()
    try:
        for block in blocks:
            name, dirname, rows = block["name"], block["chunks_dir"], int(block["rows"])
            vector_records = [r for r in records if Path(r["path"]).name.startswith(name + "-")]
            if not vector_records or sum(int(r["shape"][0]) for r in vector_records) != rows:
                raise ValueError(f"vector manifest row count mismatch in block {name}")
            source_dir = chunk_root / dirname / "train"
            parquet_paths = sorted(source_dir.glob("*.parquet"))
            if not parquet_paths:
                raise FileNotFoundError(source_dir)
            remaining, local_row, file_receipts = rows, 0, []
            for parquet_path in parquet_paths:
                if remaining <= 0:
                    break
                before = parquet_path.stat()
                pf = pq.ParquetFile(parquet_path)
                if "chunk_text" not in pf.schema_arrow.names:
                    raise ValueError(f"missing chunk_text column: {parquet_path}")
                take_from_file = min(remaining, int(pf.metadata.num_rows))
                used, local_hash = 0, hashlib.sha256()
                for batch in pf.iter_batches(columns=["chunk_text"], batch_size=batch_rows):
                    if used >= take_from_file:
                        break
                    values = batch.column(0).slice(0, min(len(batch), take_from_file-used)).to_pylist()
                    keys, framed_values = hash_text_values(values)
                    local_hash.update(framed_values); text_stream.update(framed_values)
                    output[global_row+local_row+used:global_row+local_row+used+len(values)] = keys
                    used += len(values)
                    output.flush()
                    output._mmap.madvise(mmap.MADV_DONTNEED)
                if used != take_from_file:
                    raise ValueError(f"read {used}/{take_from_file} rows from {parquet_path}")
                after = parquet_path.stat()
                if (before.st_size, before.st_ino, before.st_mtime_ns) != (after.st_size, after.st_ino, after.st_mtime_ns):
                    raise ValueError(f"source parquet changed during hashing: {parquet_path}")
                file_receipts.append({"path": str(parquet_path), "rows": take_from_file,
                    "total_parquet_rows": int(pf.metadata.num_rows), "bytes": after.st_size,
                    "inode": after.st_ino, "mtime_ns": after.st_mtime_ns,
                    "chunk_text_stream_sha256": local_hash.hexdigest()})
                local_row += used; remaining -= used
            if remaining:
                raise ValueError(f"source text covered {rows-remaining}/{rows} rows in {name}")
            block_receipts.append({"block": name, "chunks_dir": dirname,
                "global_start": global_row, "global_stop": global_row+rows,
                "source_rows": local_row, "vector_rows": rows,
                "parquet_sources": file_receipts})
            global_row += local_row
            output.flush(); output._mmap.madvise(mmap.MADV_DONTNEED)
        if global_row != n:
            raise ValueError(f"hashed {global_row}/{n} rows")
        output.flush()
    finally:
        output._mmap.close()
    chunker = Path("/home/enjalot/code/latent-data-modal/chunk_multilingual.py")
    embedder = Path("/home/enjalot/code/latent-data-modal/embed_jina30m_cpu.py")
    result = {"schema": "jina-exact-chunk-text-hash-identity-v1", "status": "verified",
        "dataset_id": "jina-multilingual", "rows": n,
        "family_key_semantics": "global BLAKE2b-128 of exact UTF-8 chunk_text bytes; no normalization; identical text is linked across source blocks/languages",
        "family_keys": {"path": str(output_path.resolve()), "dtype": "V16", "shape": [n],
                         "bytes": output_path.stat().st_size, "sha256": sha(output_path)},
        "text_value_stream_sha256": text_stream.hexdigest(),
        "source_vector_manifest": {"path": str(vm_path), "sha256": vm_sha},
        "source_vector_receipt": {"path": str(vr_path), "sha256": vr_sha},
        "embedding_producer_manifest": {"path": str(pm_path), "sha256": pm_sha},
        "producer_code": {"chunker": {"path": str(chunker.resolve()), "sha256": sha(chunker)},
                          "embedder": {"path": str(embedder.resolve()), "sha256": sha(embedder)}},
        "row_order": "23 producer-declared blocks in exact vector-manifest order; each block uses sorted chunk parquet rows and exact per-block row-count checks",
        "checks": {"only_chunk_text_metadata_read": True, "text_values_persisted_or_logged": False,
                   "source_vector_values_opened": False, "sealed_role_vectors_opened": False,
                   "inference_or_scoring_performed": False, "test_outcomes_read": False},
        "blocks": block_receipts, "seconds": time.monotonic()-started}
    receipt_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = receipt_path.with_suffix(receipt_path.suffix + ".tmp")
    tmp.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    os.replace(tmp, receipt_path)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--vector-manifest", type=Path, required=True)
    parser.add_argument("--vector-receipt", type=Path, required=True)
    parser.add_argument("--producer-manifest", type=Path, required=True)
    parser.add_argument("--chunk-root", type=Path, default=Path("/data/chunks"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--receipt", type=Path, required=True)
    parser.add_argument("--batch-rows", type=int, default=8192)
    a = parser.parse_args()
    print(json.dumps(extract(vector_manifest_path=a.vector_manifest,
        vector_receipt_path=a.vector_receipt, producer_manifest_path=a.producer_manifest,
        chunk_root=a.chunk_root, output_path=a.output, receipt_path=a.receipt,
        batch_rows=a.batch_rows), indent=2))


if __name__ == "__main__":
    main()
