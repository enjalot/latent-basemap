"""Materialize bounded, manifest-bound source vectors for scorer diagnostics.

Each output is a role-aligned, source-dtype NPY copied in physical source-row
order. The receipt binds the role manifest, selector and ID artifacts, and the
verified source-store identity. This supports source-distance excess without
loading the full source universe.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np

from experiments.benchmark_20261019.source_store import open_verified_store
from experiments.benchmark_20261019.truth_roles import _role_arrays, validate_manifest


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def gather_roles(manifest_path: str | Path, output_dir: str | Path,
                 roles: list[str], chunk_rows: int = 8192) -> dict:
    manifest_path = Path(manifest_path).resolve()
    out = Path(output_dir).resolve()
    manifest = json.loads(manifest_path.read_text())
    validate_manifest(manifest, require_verified=True)
    if not roles or len(set(roles)) != len(roles):
        raise ValueError("at least one unique registered role is required")
    if chunk_rows <= 0:
        raise ValueError("chunk_rows must be positive")
    for role in roles:
        if role not in manifest.get("role_arrays", {}):
            raise ValueError(f"role is not present in the verified manifest: {role}")
    out.mkdir(parents=True, exist_ok=True)
    store = open_verified_store(manifest["source"])
    source_identity = dict(store.identity)
    source_dtype = np.dtype(store.dtype)
    started = time.monotonic()
    role_receipts = {}
    try:
        for role in roles:
            rows, ids, rows_path, ids_path = _role_arrays(manifest_path, manifest, role)
            path = out / f"{role}.source_vectors.npy"
            if path.exists():
                raise FileExistsError(f"refusing to overwrite source-vector view: {path}")
            rows = np.asarray(rows, dtype=np.int64)
            ids = np.asarray(ids)
            if rows.ndim != 1 or ids.shape != rows.shape:
                raise ValueError(f"selector/ID arrays are not aligned for {role}")
            target = np.lib.format.open_memmap(
                path, mode="w+", dtype=source_dtype,
                shape=(len(rows), int(store.shape[1])))
            order = np.argsort(rows, kind="stable")
            for begin in range(0, len(rows), chunk_rows):
                positions = order[begin:begin + chunk_rows]
                block = store.read_rows(rows[positions], dtype=source_dtype)
                if block.shape != (len(positions), int(store.shape[1])) or block.dtype != source_dtype:
                    raise ValueError(f"source-store read changed shape/dtype for {role}")
                if not np.isfinite(block).all():
                    raise ValueError(f"source vectors contain nonfinite values for {role}")
                target[positions] = block
                del block
                store.release()
            target.flush()
            del target
            expected_rows = manifest.get("role_array_sha256", {}).get(role)
            expected_ids = manifest.get("role_id_sha256", {}).get(role)
            role_receipts[role] = {
                "rows_path": str(rows_path), "rows_sha256": expected_rows,
                "ids_path": str(ids_path), "ids_sha256": expected_ids,
                "rows": len(rows), "shape": [len(rows), int(store.shape[1])],
                "output_path": str(path), "output_bytes": path.stat().st_size,
                "output_sha256": sha(path),
                "role_order": "manifest order; physical source-row reads scattered back",
                "physical_read_order_sha256": hashlib.sha256(
                    np.ascontiguousarray(order).view(np.uint8)).hexdigest(),
            }
    finally:
        store.close()
    receipt = {
        "schema": "benchmark-source-role-views-v1",
        "dataset_id": manifest["dataset_id"], "manifest_id": manifest["manifest_id"],
        "manifest_path": str(manifest_path), "manifest_sha256": sha(manifest_path),
        "source_store_identity": source_identity, "source_dtype": source_dtype.str,
        "source_shape": list(manifest["source"]["shape"]),
        "roles": role_receipts, "chunk_rows": int(chunk_rows),
        "elapsed_seconds": time.monotonic() - started,
        "metric": manifest["source"]["metric"],
    }
    receipt_path = out / "source_views_receipt.json"
    if receipt_path.exists():
        raise FileExistsError(f"refusing to overwrite source-view receipt: {receipt_path}")
    receipt["receipt_sha256"] = hashlib.sha256(json.dumps(
        receipt, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    receipt_path.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n")
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--role", action="append", required=True)
    parser.add_argument("--chunk-rows", type=int, default=8192)
    args = parser.parse_args()
    receipt = gather_roles(args.manifest, args.out, args.role, args.chunk_rows)
    print(json.dumps({"dataset_id": receipt["dataset_id"],
                      "roles": sorted(receipt["roles"]),
                      "receipt_sha256": receipt["receipt_sha256"]}, sort_keys=True))


if __name__ == "__main__":
    main()
