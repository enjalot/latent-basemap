"""Freeze unsealed OpenAlex development-query metadata labels.

Reads only candidate metadata parquet columns (not embeddings, test labels, or
results) and joins the 4,096 registered development role store rows. Raw field,
year, and type values are retained; field cohorts with fewer than 30 queries
are marked ineligible for stratified summaries.
"""
from __future__ import annotations

import argparse
import hashlib
import json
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


def write_json(path: Path, value: dict) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
    os.replace(tmp, path)


def extract(candidate_root: Path, roles_dir: Path, out: Path) -> dict:
    started = time.monotonic()
    manifest = json.loads((roles_dir / "manifest.json").read_text())
    role_rows_path = roles_dir / manifest["role_arrays"]["dev_queries"]
    dev_rows = np.load(role_rows_path, mmap_mode="r", allow_pickle=False)
    if dev_rows.shape != (4096,):
        raise ValueError(f"expected exactly 4,096 dev query rows, got {dev_rows.shape}")
    candidate_receipt = json.loads((candidate_root / "complete.json").read_text())
    shard_bindings = {}
    for p in sorted((candidate_root / "shards").glob("*.json")):
        record = json.loads(p.read_text())
        rel, digest = record.get("metadata_file"), record.get("metadata_sha256")
        if not rel or not digest or rel in shard_bindings:
            raise ValueError(f"invalid metadata shard receipt: {p}")
        shard_bindings[rel] = digest
    paths = sorted((candidate_root / "metadata").glob("*.parquet"))
    if len(paths) != len(shard_bindings):
        raise ValueError("candidate metadata files are not completely covered by shard receipts")
    n = len(dev_rows)
    raw_field = np.full(n, "", dtype="U128")
    raw_type = np.full(n, "", dtype="U64")
    raw_year = np.full(n, -1, dtype=np.int16)
    seen = np.zeros(n, dtype=np.bool_)
    receipts = []
    row_to_pos = {int(row): i for i, row in enumerate(dev_rows)}
    for path in paths:
        rel = path.relative_to(candidate_root).as_posix()
        expected = shard_bindings.get(rel)
        if expected is None or sha(path) != expected:
            raise ValueError(f"metadata shard digest mismatch: {path}")
        table = pq.read_table(path, columns=["store_row", "field", "year", "type"])
        stores = np.asarray(table["store_row"].to_numpy(), dtype=np.int64)
        # Most shards do not intersect the 4K query rows. Vectorized selection
        # avoids materializing Python records for the full metadata corpus.
        local = {int(row): j for j, row in enumerate(stores) if int(row) in row_to_pos}
        if local:
            fields = table["field"].to_pylist()
            years = np.asarray(table["year"].to_numpy(), dtype=np.int16)
            types = table["type"].to_pylist()
            for row, j in local.items():
                i = row_to_pos[row]
                if seen[i]:
                    raise ValueError(f"duplicate metadata for development row {row}")
                raw_field[i] = "" if fields[j] is None else str(fields[j])
                raw_year[i] = int(years[j])
                raw_type[i] = "" if types[j] is None else str(types[j])
                seen[i] = True
        st = path.stat()
        receipts.append({"path": str(path), "bytes": st.st_size, "sha256": expected,
                         "matched_dev_rows": len(local)})
    if not bool(seen.all()):
        missing = np.flatnonzero(~seen)[:20].tolist()
        raise ValueError(f"development metadata join incomplete: {int(seen.sum())}/{n}; positions {missing}")

    labels, counts = np.unique(raw_field, return_counts=True)
    count_map = {str(k): int(v) for k, v in zip(labels, counts)}
    eligible = np.asarray([v if count_map[str(v)] >= 30 else "__ineligible_lt30__"
                           for v in raw_field], dtype="U128")
    out.mkdir(parents=True, exist_ok=True)
    outputs = {
        "field_raw.u128.npy": raw_field,
        "field_eligible30.u128.npy": eligible,
        "year_raw.i16.npy": raw_year,
        "type_raw.u64.npy": raw_type,
    }
    for name, arr in outputs.items():
        np.save(out / name, arr, allow_pickle=False)
    role_sha = sha(role_rows_path)
    receipt = {
        "schema": "openalex-benchmark-dev-labels-v1",
        "status": "complete",
        "dataset_id": "openalex-denseon",
        "role_manifest_id": manifest["manifest_id"],
        "role_manifest_sha256": sha(roles_dir / "manifest.json"),
        "dev_role_path": str(role_rows_path),
        "dev_role_sha256": role_sha,
        "query_count": n,
        "raw_field_counts": count_map,
        "field_eligibility": "field labels with >=30 dev queries retain their label; all smaller fields map to __ineligible_lt30__ for stratified summaries; raw labels remain available for every method",
        "source_metadata_shards": receipts,
        "source_candidate_pool_complete_sha256": sha(candidate_root / "complete.json"),
        "outputs": {name: {"path": str(out / name), "sha256": sha(out / name),
                           "dtype": str(arr.dtype), "count": len(arr)} for name, arr in outputs.items()},
        "checks": {"dev_rows_joined": int(seen.sum()), "unsealed_dev_only": True,
                   "test_role_or_test_labels_opened": False, "embedding_values_read": False,
                   "results_read": False},
        "seconds": time.monotonic() - started,
    }
    write_json(out / "dev-labels-receipt.json", receipt)
    return receipt


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--candidate-root", type=Path, required=True)
    ap.add_argument("--roles-dir", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    a = ap.parse_args()
    print(json.dumps(extract(a.candidate_root, a.roles_dir, a.output), indent=2))
