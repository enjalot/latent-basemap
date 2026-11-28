"""Bind OpenAlex candidate-pool rows to work IDs, DOI families and exact digests.

Reads the 1.5 GiB candidate metadata parquet set and the supplied-atlas work-ID
array. It does not read embedding values, query vectors, sealed outputs, or
scores. DOI strings are normalized and hashed; work IDs remain numeric.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import tempfile
import time
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

ROOT = Path("/data/openalex-denseon/20261012T073823Z")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(8 << 20), b""):
            h.update(block)
    return h.hexdigest()


def normalize_doi(value: str | None) -> str:
    if value is None:
        return ""
    doi = str(value).strip().casefold()
    for prefix in ("https://doi.org/", "http://doi.org/", "https://dx.doi.org/",
                   "http://dx.doi.org/", "doi:"):
        if doi.startswith(prefix):
            doi = doi[len(prefix):].strip()
            break
    return doi


def _atomic_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n")
    os.replace(tmp, path)


def extract(output: Path, *, root: Path = ROOT) -> dict:
    started = time.monotonic()
    pool = root / "candidate-pool"
    selection = root / "qualified-selection"
    atlas = root / "supplied-atlas"
    source_rows_path = pool / "source_rows.u32.npy"
    work_ids_path = atlas / "work_ids.u64.npy"
    candidate_receipt = json.loads((pool / "complete.json").read_text())
    qualified_receipt = json.loads((selection / "complete.json").read_text())
    atlas_receipt = json.loads((atlas / "complete.json").read_text())
    source_rows = np.load(source_rows_path, mmap_mode="r", allow_pickle=False)
    work_ids = np.load(work_ids_path, mmap_mode="r", allow_pickle=False)
    n = len(source_rows)
    if source_rows.dtype != np.uint32 or source_rows.ndim != 1:
        raise ValueError("candidate pool source row IDs must be one-dimensional uint32")
    if work_ids.dtype != np.uint64 or work_ids.ndim != 1 or int(source_rows.max()) >= len(work_ids):
        raise ValueError("supplied-atlas work-ID array does not cover candidate source IDs")
    qualified_store_rows = np.load(selection / "pool_store_rows.u32.npy", mmap_mode="r", allow_pickle=False)
    qualified_source_rows = np.load(selection / "pool_source_rows.u32.npy", mmap_mode="r", allow_pickle=False)
    if qualified_store_rows.dtype != np.uint32 or qualified_source_rows.dtype != np.uint32:
        raise ValueError("qualified selection row maps must be uint32")
    if qualified_store_rows.shape != qualified_source_rows.shape or not np.array_equal(
            source_rows[qualified_store_rows], qualified_source_rows):
        raise ValueError("qualified source/store row maps do not join to candidate pool")

    output.mkdir(parents=True, exist_ok=True)
    work_out = np.lib.format.open_memmap(output / "work_ids.u64.npy", mode="w+",
                                         dtype=np.uint64, shape=(n,))
    # Candidate pool source rows are a random ordering; bound memory by gathering
    # small chunks from the atlas memmap and recording replayable row positions.
    chunk = 250_000
    for begin in range(0, n, chunk):
        end = min(begin + chunk, n)
        source = np.asarray(source_rows[begin:end], dtype=np.int64)
        work_out[begin:end] = work_ids[source]
    work_out.flush()
    del work_out

    doi_out_path = output / "doi_family_hash.v16.npy"
    doi_out = np.lib.format.open_memmap(doi_out_path, mode="w+", dtype="V16", shape=(n,))
    doi_out[:] = np.void(bytes(16))
    seen = np.zeros(n, dtype=np.bool_)
    metadata_dir = pool / "metadata"
    metadata_paths = sorted(metadata_dir.glob("*.parquet"))
    if not metadata_paths:
        raise FileNotFoundError(f"no candidate metadata parquet files in {metadata_dir}")
    shard_receipts = {}
    for receipt_path in sorted((pool / "shards").glob("*.json")):
        receipt = json.loads(receipt_path.read_text())
        rel = receipt.get("metadata_file")
        digest = receipt.get("metadata_sha256")
        if not rel or not digest or rel in shard_receipts:
            raise ValueError(f"invalid or repeated metadata binding in {receipt_path}")
        shard_receipts[rel] = digest
    if len(shard_receipts) != len(metadata_paths):
        raise ValueError(f"metadata receipt coverage mismatch: {len(shard_receipts)} receipts, {len(metadata_paths)} files")
    for path in metadata_paths:
        rel = path.relative_to(pool).as_posix()
        expected = shard_receipts.get(rel)
        if expected is None or sha256(path) != expected:
            raise ValueError(f"candidate metadata does not match its shard receipt: {path}")
        table = pq.read_table(path, columns=["row", "doi", "store_row"])
        source = np.asarray(table["row"].to_numpy(), dtype=np.uint32)
        store = np.asarray(table["store_row"].to_numpy(), dtype=np.int64)
        doi = table["doi"].to_pylist()
        if len(source) != len(store) or len(source) != len(doi):
            raise ValueError(f"metadata columns have inconsistent row counts: {path}")
        if np.any(store < 0) or np.any(store >= n):
            raise ValueError(f"metadata store_row is out of range: {path}")
        if not np.array_equal(source, np.asarray(source_rows[store], dtype=np.uint32)):
            raise ValueError(f"metadata/source row join mismatch: {path}")
        if seen[store].any():
            raise ValueError(f"candidate store row occurs in multiple metadata shards: {path}")
        hashes = np.empty(len(doi), dtype="V16")
        for i, value in enumerate(doi):
            normalized = normalize_doi(value)
            hashes[i] = np.void(hashlib.blake2b(normalized.encode("utf-8"), digest_size=16).digest()) if normalized else np.void(bytes(16))
        doi_out[store] = hashes
        seen[store] = True
    if int(seen.sum()) != n:
        raise ValueError(f"DOI identity coverage incomplete: {int(seen.sum())}/{n}")
    doi_out.flush()
    missing_doi = int(np.count_nonzero(np.asarray(doi_out) == np.void(bytes(16))))
    del doi_out, seen

    # Bind every upstream source and generated sidecar. Exact vector digests are
    # already stored at the original candidate-store row index.
    sidecars = {
        "candidate_source_rows": source_rows_path,
        "candidate_embedding_hash": pool / "embedding_hash.v16.npy",
        "candidate_text_hash": pool / "text_hash.v16.npy",
        "qualified_pool_store_rows": selection / "pool_store_rows.u32.npy",
        "qualified_pool_source_rows": selection / "pool_source_rows.u32.npy",
        "supplied_atlas_work_ids": work_ids_path,
        "generated_work_ids": output / "work_ids.u64.npy",
        "generated_doi_family_hash": doi_out_path,
    }
    bindings = {name: {"path": str(path), "bytes": path.stat().st_size,
                       "sha256": sha256(path)} for name, path in sidecars.items()}
    bindings["candidate_metadata_shards"] = {
        "count": len(shard_receipts),
        "bindings": [{"path": str(pool / rel), "bytes": (pool / rel).stat().st_size,
                      "sha256": digest} for rel, digest in sorted(shard_receipts.items())],
    }
    receipt = {
        "schema": "openalex-benchmark-identity-v1",
        "status": "identity_sidecars_built_pending_role_audit",
        "candidate_pool_rows": n,
        "qualified_pool_rows": int(qualified_receipt["pool_rows"]),
        "dimension": 768,
        "source_dtype": "float16",
        "metric": "cosine on L2-normalized source vectors",
        "family_keys": {
            "openalex_work_id": {"path": str(output / "work_ids.u64.npy"), "dtype": "uint64", "semantics": "numeric W-ID from supplied-atlas/work_ids.u64.npy indexed by candidate source row"},
            "normalized_doi": {"path": str(doi_out_path), "dtype": "V16", "algorithm": "BLAKE2b-128 of casefolded, trimmed DOI after removing a recognized DOI URL/doi: prefix; zero digest means DOI absent", "missing_rows": missing_doi},
        },
        "exact_vector_digest": {"path": str(pool / "embedding_hash.v16.npy"), "dtype": "V16", "algorithm": "BLAKE2b-128 of original stored little-endian fp16 vector bytes; exact equality"},
        "source_identity": {"row_ids_path": str(source_rows_path), "source_index_namespace": "candidate-pool store row", "source_to_candidate_store_path": str(selection / "pool_store_rows.u32.npy"), "qualified_source_ids_path": str(selection / "pool_source_rows.u32.npy")},
        "upstream_receipts": {
            "candidate_pool_complete_sha256": sha256(pool / "complete.json"),
            "qualified_selection_complete_sha256": sha256(selection / "complete.json"),
            "atlas_complete_sha256": sha256(atlas / "complete.json"),
            "candidate_identity_audit_sha256": sha256(pool / "identity-audit.json"),
        },
        "bindings": bindings,
        "checks": {
            "metadata_rows_joined_to_source_ids": n,
            "metadata_source_store_mismatches": 0,
            "missing_doi_rows": missing_doi,
            "source_embedding_values_read": False,
            "sealed_embedding_values_read": False,
            "sealed_results_read": False,
        },
        "seconds": time.monotonic() - started,
        "limitations": ["DOI is treated as an additional family key; missing DOI is not imputed.", "Role-level family/vector disjointness and protected-role exclusion remain to be built and audited."],
    }
    _atomic_json(output / "identity-receipt.json", receipt)
    return receipt


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(extract(args.output, root=args.root), indent=2))
