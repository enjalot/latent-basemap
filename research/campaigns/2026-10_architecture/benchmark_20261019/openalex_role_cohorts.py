"""Freeze OpenAlex dev/test field, year-bin, and work-type cohort labels.

This scans registered candidate metadata parquet columns only. It never opens
OpenAlex embeddings, model outputs, scores, or test outcomes.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq


MINIMUM = 30


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(8 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _write_json(path: Path, value: dict) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
    os.replace(tmp, path)


def extract(candidate_root: Path, manifest_path: Path, output_dir: Path) -> dict:
    candidate_root = candidate_root.resolve()
    manifest_path = manifest_path.resolve()
    output_dir = output_dir.resolve()
    if output_dir.exists():
        raise FileExistsError(output_dir)
    manifest = json.loads(manifest_path.read_text())
    if manifest.get("dataset_id") != "openalex-denseon":
        raise ValueError("role manifest is not OpenAlex dense-on")
    candidate_receipt_path = candidate_root / "complete.json"
    candidate_receipt = json.loads(candidate_receipt_path.read_text())
    roles_root = manifest_path.parent
    roles = {}
    row_to_positions = {}
    for role in ("dev_queries", "test_queries"):
        row_path = Path(manifest["role_arrays"][role])
        if not row_path.is_absolute():
            row_path = roles_root / row_path
        id_path = Path(manifest["role_id_arrays"][role])
        if not id_path.is_absolute():
            id_path = roles_root / id_path
        row_path, id_path = row_path.resolve(), id_path.resolve()
        rows = np.load(row_path, mmap_mode="r", allow_pickle=False)
        ids = np.load(id_path, mmap_mode="r", allow_pickle=False)
        if rows.shape != (4096,) or ids.shape != (4096,):
            raise ValueError(f"{role} must contain exactly 4,096 ordered rows and IDs")
        for pos, row in enumerate(rows):
            key = int(row)
            if key in row_to_positions:
                raise ValueError("dev and test selectors overlap")
            row_to_positions[key] = (role, pos)
        roles[role] = {"rows": np.asarray(rows, dtype=np.int64), "ids": np.asarray(ids),
                       "row_path": row_path, "id_path": id_path,
                       "field": np.full(len(rows), "__unknown__", dtype="U128"),
                       "work_type": np.full(len(rows), "__unknown__", dtype="U64"),
                       "year": np.full(len(rows), -1, dtype=np.int16),
                       "seen": np.zeros(len(rows), dtype=np.bool_)}

    shard_bindings = {}
    for record_path in sorted((candidate_root / "shards").glob("*.json")):
        record = json.loads(record_path.read_text())
        rel, digest = record.get("metadata_file"), record.get("metadata_sha256")
        if not rel or not digest or rel in shard_bindings:
            raise ValueError(f"invalid candidate metadata shard binding: {record_path}")
        shard_bindings[rel] = digest
    paths = sorted((candidate_root / "metadata").glob("*.parquet"))
    if len(paths) != len(shard_bindings):
        raise ValueError("metadata parquet files are not fully covered by shard receipts")

    source_shards = []
    for path in paths:
        rel = path.relative_to(candidate_root).as_posix()
        expected = shard_bindings.get(rel)
        if expected is None or sha(path) != expected:
            raise ValueError(f"candidate metadata parquet digest mismatch: {path}")
        parquet = pq.ParquetFile(path)
        before = path.stat()
        table = parquet.read(columns=["store_row", "field", "year", "type"])
        stores = np.asarray(table["store_row"].to_numpy(), dtype=np.int64)
        fields = table["field"].to_pylist()
        years = table["year"].to_pylist()
        types = table["type"].to_pylist()
        matches = 0
        for j, row in enumerate(stores):
            pair = row_to_positions.get(int(row))
            if pair is None:
                continue
            role, pos = pair
            state = roles[role]
            if state["seen"][pos]:
                raise ValueError(f"duplicate selected metadata row {row} in {role}")
            field_value = fields[j]
            type_value = types[j]
            year_value = years[j]
            state["field"][pos] = "__unknown__" if field_value is None or str(field_value).strip() == "" else str(field_value)
            state["work_type"][pos] = "__unknown__" if type_value is None or str(type_value).strip() == "" else str(type_value)
            if year_value is None or int(year_value) <= 0:
                state["year"][pos] = -1
            else:
                state["year"][pos] = int(year_value)
            state["seen"][pos] = True
            matches += 1
        after = path.stat()
        if (before.st_size, before.st_mtime_ns, before.st_ino) != (after.st_size, after.st_mtime_ns, after.st_ino):
            raise ValueError(f"metadata parquet changed during read: {path}")
        source_shards.append({"path": str(path), "bytes": int(after.st_size),
                              "metadata_sha256": expected, "matched_query_rows": matches,
                              "parquet_rows": int(parquet.metadata.num_rows)})

    output_dir.mkdir(parents=True, exist_ok=False)
    role_receipts = {}
    for role, state in roles.items():
        if not bool(state["seen"].all()):
            raise ValueError(f"{role} metadata join incomplete: {int(state['seen'].sum())}/4096")
        year_raw = np.asarray(["__unknown__" if x <= 0 else str(int(x)) for x in state["year"]], dtype="U32")
        year_bin = np.asarray([
            "__unknown__" if x <= 0 else f"{(int(x)//5)*5}-{(int(x)//5)*5+4}"
            for x in state["year"]], dtype="U32")
        dimensions = {"field": state["field"], "year_bin5": year_bin,
                      "work_type": state["work_type"], "year_raw": year_raw}
        dim_receipts = {}
        for dim, labels in dimensions.items():
            labels_path = output_dir / f"{role}.{dim}.raw.u128.npy"
            np.save(labels_path, labels, allow_pickle=False)
            counts = {str(k): int(v) for k, v in zip(*np.unique(labels, return_counts=True))}
            dim_receipts[dim] = {"labels": {"path": str(labels_path), "sha256": sha(labels_path),
                                            "dtype": str(labels.dtype), "shape": list(labels.shape)},
                                 "raw_counts": counts,
                                 "unsupported_below_minimum": sorted(k for k, v in counts.items()
                                                                        if v < MINIMUM),
                                 "minimum_queries": MINIMUM,
                                 "missing_label": "__unknown__",
                                 "unsupported_cohorts_are_missing": True}
        role_receipts[role] = {
            "query_count": 4096,
            "ordered_source_rows": {"path": str(state["row_path"]), "sha256": sha(state["row_path"])},
            "ordered_stable_ids": {"path": str(state["id_path"]), "sha256": sha(state["id_path"])},
            "dimensions": dim_receipts,
        }
    receipt = {
        "schema": "benchmark-source-reporting-cohorts-v1", "status": "complete",
        "dataset_id": "openalex-denseon",
        "role_manifest": {"path": str(manifest_path), "sha256": sha(manifest_path),
                           "manifest_id": manifest["manifest_id"]},
        "candidate_metadata_receipt": {"path": str(candidate_receipt_path),
                                        "sha256": sha(candidate_receipt_path)},
        "source_metadata_shards": source_shards,
        "roles": role_receipts,
        "field_policy": "raw OpenAlex field strings, with null/empty values labeled __unknown__",
        "year_policy": "raw years retained; null and nonpositive years are labeled __unknown__. The named year_bin5 reporting axis uses fixed non-overlapping bands floor(year/5)*5 through +4, with unknown for missing years. The earlier evaluation freeze named year bins but did not preregister their exact edges; this receipt freezes these edges before outcome access as an operational reporting convention.",
        "work_type_policy": "raw OpenAlex work-type strings, with null/empty values labeled __unknown__",
        "membership_policy": "fixed from source metadata before candidate scores; dev/test query rows only",
        "minimum_queries": MINIMUM,
        "checks": {"dev_and_test_query_roles_only": True,
                   "candidate_metadata_columns_only": ["store_row", "field", "year", "type"],
                   "embedding_values_opened": False, "model_outputs_opened": False,
                   "scores_or_outcomes_opened": False,
                   "test_metadata_label_freeze_only": True},
        "extractor_code_sha256": sha(Path(__file__).resolve()),
    }
    _write_json(output_dir / "cohort-receipt.json", receipt)
    return receipt


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--candidate-root", type=Path, required=True)
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    a = p.parse_args()
    print(json.dumps(extract(a.candidate_root, a.manifest, a.output_dir), indent=2))


if __name__ == "__main__":
    main()
