"""Extract family keys from a registered external held-out parquet prefix.

This reads only the requested metadata column. It never opens the paired
embedding values or computes embeddings, scores, or outcomes.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import tempfile
import time

import numpy as np
import pyarrow.parquet as pq


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(8 << 20), b""):
            h.update(block)
    return h.hexdigest()


def extract(spec_path: Path) -> dict:
    spec = json.loads(spec_path.read_text())
    source = Path(spec["parquet_path"]).resolve()
    st = source.stat()
    rows = int(spec["rows"])
    field = spec["family_field"]
    output = Path(spec["output"]).resolve()
    receipt_path = Path(spec["receipt"]).resolve()
    batch_rows = int(spec.get("batch_rows", 65_536))
    pf = pq.ParquetFile(source)
    if pf.metadata.num_rows < rows or field not in pf.schema_arrow.names:
        raise ValueError("external parquet does not cover requested row prefix/field")
    output.parent.mkdir(parents=True, exist_ok=True)
    mm = np.lib.format.open_memmap(output, mode="w+", dtype="V16", shape=(rows,))
    value_hash = hashlib.sha256()
    offset = 0
    started = time.monotonic()
    try:
        for batch in pf.iter_batches(columns=[field], batch_size=batch_rows):
            values = batch.column(0).to_pylist()
            take = min(len(values), rows - offset)
            keys = np.empty(take, dtype="V16")
            for i, value in enumerate(values[:take]):
                if value is None or not str(value):
                    raise ValueError(f"null/empty {field} at external row {offset+i}")
                raw = str(value).encode("utf-8")
                value_hash.update(len(raw).to_bytes(8, "little")); value_hash.update(raw)
                keys[i] = np.void(hashlib.blake2b(raw, digest_size=16).digest())
            mm[offset:offset+take] = keys
            offset += take
            if offset == rows:
                break
        if offset != rows:
            raise ValueError(f"read {offset} rows, expected {rows}")
        mm.flush()
    finally:
        mm._mmap.close()
    st_after = source.stat()
    if (st.st_size, st.st_ino, st.st_mtime_ns) != (st_after.st_size, st_after.st_ino, st_after.st_mtime_ns):
        raise ValueError("external parquet changed during metadata extraction")
    receipt = {
        "schema": "benchmark-external-family-keys-v1", "status": "verified",
        "dataset_id": spec["dataset_id"], "external_role": spec["external_role"],
        "source_parquet": {"path": str(source), "bytes": st.st_size,
                           "inode": st.st_ino, "mtime_ns": st.st_mtime_ns,
                           "sha256": sha(source), "total_rows": int(pf.metadata.num_rows)},
        "selected_rows": rows, "selection": f"source parquet rows [0,{rows})",
        "family_field": field,
        "family_key_encoding": "BLAKE2b-128 of exact UTF-8 encoding of str(source_field_value); no normalization",
        "family_value_stream_sha256": value_hash.hexdigest(),
        "family_keys": {"path": str(output), "dtype": "V16", "shape": [rows],
                        "bytes": output.stat().st_size, "sha256": sha(output)},
        "checks": {"metadata_column_only": True, "embedding_values_opened": False,
                   "inference_or_scoring_performed": False, "test_outcomes_read": False},
        "seconds": time.monotonic()-started,
    }
    receipt_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = receipt_path.with_suffix(receipt_path.suffix + ".tmp")
    tmp.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n")
    os.replace(tmp, receipt_path)
    return receipt


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spec", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(extract(args.spec), indent=2))


if __name__ == "__main__":
    main()
