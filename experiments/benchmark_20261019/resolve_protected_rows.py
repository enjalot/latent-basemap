"""Resolve registered held-out row/family/vector identities into source rows."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(8 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _load_keys(paths: list[str], expected_dtype: np.dtype) -> np.ndarray:
    arrays = [np.load(p, mmap_mode="r", allow_pickle=False) for p in paths]
    if not arrays:
        return np.empty(0, dtype=expected_dtype)
    for a in arrays:
        if a.ndim != 1 or a.dtype != expected_dtype:
            raise ValueError(f"protected identity key dtype mismatch: expected {expected_dtype}, got {a.dtype}")
    values = np.unique(np.concatenate([np.asarray(a) for a in arrays]))
    if values.dtype.kind == "V":
        values = values[values != np.void(bytes(values.dtype.itemsize))]
    return values


def resolve(*, dataset_id: str, source_family_paths: dict[str, str], source_vector_digest_path: str,
            explicit_row_paths: list[str], protected_family_paths: dict[str, list[str]],
            protected_vector_digest_paths: list[str], invalid_row_path: str | None,
            output_path: str, receipt_path: str, source_universe_rows: int,
            block_rows: int = 1_000_000) -> dict:
    source_families = {name: np.load(path, mmap_mode="r", allow_pickle=False)
                       for name, path in source_family_paths.items()}
    if not source_families:
        raise ValueError("at least one source family-key column is required")
    for name, a in source_families.items():
        if a.ndim != 1 or len(a) != source_universe_rows:
            raise ValueError(f"source family sidecar {name} does not align with source rows")
    digests = np.load(source_vector_digest_path, mmap_mode="r", allow_pickle=False)
    if digests.ndim != 1 or digests.shape != (source_universe_rows,) or digests.dtype.kind != "V":
        raise ValueError("source exact-vector digests must be row-aligned fixed-width void values")
    external_families = {}
    for name, paths in protected_family_paths.items():
        if name not in source_families:
            raise ValueError(f"external protected family has no source key column: {name}")
        external_families[name] = _load_keys(paths, source_families[name].dtype)
    external_digests = _load_keys(protected_vector_digest_paths, digests.dtype)
    explicit = [np.load(p, mmap_mode="r", allow_pickle=False) for p in explicit_row_paths]
    for rows in explicit:
        if rows.ndim != 1 or rows.dtype.kind not in "iu":
            raise ValueError("explicit protected source rows must be integer vectors")
        if len(rows) and (rows.min() < 0 or rows.max() >= source_universe_rows):
            raise ValueError("explicit protected source row out of range")
    invalid = None if invalid_row_path is None else np.fromfile(invalid_row_path, dtype="<u8")
    if invalid is not None and len(invalid) and invalid.max() >= source_universe_rows:
        raise ValueError("invalid source row out of range")
    marked = np.zeros(source_universe_rows, dtype=np.bool_)
    if explicit:
        marked[np.unique(np.concatenate([np.asarray(r, dtype=np.int64) for r in explicit]))] = True
    if invalid is not None:
        marked[invalid.astype(np.int64)] = True
    hits = {name: 0 for name in source_families}
    digest_hits = 0
    for start in range(0, source_universe_rows, block_rows):
        stop = min(start + block_rows, source_universe_rows)
        local = np.zeros(stop - start, dtype=np.bool_)
        for name, source in source_families.items():
            keys = external_families.get(name)
            if keys is None or not len(keys):
                continue
            values = np.asarray(source[start:stop])
            at = np.searchsorted(keys, values)
            clipped = np.minimum(at, len(keys)-1)
            match = (at < len(keys)) & (keys[clipped] == values)
            if values.dtype.kind == "V":
                match &= values != np.void(bytes(values.dtype.itemsize))
            local |= match
            hits[name] += int(match.sum())
        if len(external_digests):
            values = np.asarray(digests[start:stop])
            at = np.searchsorted(external_digests, values)
            clipped = np.minimum(at, len(external_digests)-1)
            match = (at < len(external_digests)) & (external_digests[clipped] == values)
            match &= values != np.void(bytes(values.dtype.itemsize))
            local |= match
            digest_hits += int(match.sum())
        marked[start:stop] |= local
    selected = np.flatnonzero(marked).astype(np.uint64)
    outpath = Path(output_path)
    outpath.parent.mkdir(parents=True, exist_ok=True)
    tmp = outpath.with_suffix(outpath.suffix + ".tmp")
    with tmp.open("wb") as f:
        np.save(f, selected, allow_pickle=False)
        f.flush(); os.fsync(f.fileno())
    os.replace(tmp, outpath)
    input_paths = set([*source_family_paths.values(), source_vector_digest_path,
                       *explicit_row_paths, *protected_vector_digest_paths])
    input_paths.update(p for paths in protected_family_paths.values() for p in paths)
    if invalid_row_path:
        input_paths.add(invalid_row_path)
    files = [{"path": str(Path(p)), "bytes": Path(p).stat().st_size,
              "mtime_ns": Path(p).stat().st_mtime_ns, "sha256": sha(Path(p))}
             for p in sorted(input_paths)]
    result = {"schema": "benchmark-protected-source-rows-v1", "status": "verified",
              "dataset_id": dataset_id, "source_universe_rows": source_universe_rows,
              "protected_source_rows": int(len(selected)),
              "protected_rows_path": str(outpath), "protected_rows_dtype": "uint64 source row index",
              "protected_rows_sha256": sha(outpath),
              "explicit_row_count": int(sum(len(r) for r in explicit)),
              "invalid_source_row_count": 0 if invalid is None else int(len(invalid)),
              "family_match_rows_by_key": hits, "exact_vector_match_rows": digest_hits,
              "transitive_component_closure_applied": False,
              "closure_note": "This sidecar seeds protected rows from every explicit row and matching registered external family/vector key. The role builder must still close identity components transitively over the full source universe, including non-candidate bridges.",
              "source_family_columns": list(source_families), "external_family_key_counts": {k:len(v) for k,v in external_families.items()},
              "external_vector_key_count": int(len(external_digests)), "input_files": files}
    outreceipt = Path(receipt_path); outreceipt.parent.mkdir(parents=True, exist_ok=True)
    tmp_receipt = outreceipt.with_suffix(outreceipt.suffix + ".tmp")
    tmp_receipt.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    os.replace(tmp_receipt, outreceipt)
    return result


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--spec", type=Path, required=True)
    a = ap.parse_args()
    print(json.dumps(resolve(**json.loads(a.spec.read_text())), indent=2))


if __name__ == "__main__":
    main()
