"""Stage audited public source-vector roles for repeated source-search reads.

Only raw public role vectors are copied.  The staging pass is a byte-preserving
cache, not a transform: it binds the source role manifest, role audit,
selectors/IDs, verified vector-store receipt, and original full-row vector
digests.  Test roles are intentionally outside the accepted role set.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import mmap
import os
from pathlib import Path
import time
from typing import Any

import numpy as np

from . import projection_search, source_store


PUBLIC_ROLES = ("dev_queries", "ref_heldout", "proj_1m", "proj_4m")
DEFAULT_PUBLIC_ROLES = ("dev_queries", "ref_heldout", "proj_1m")
SCHEMA = "benchmark-public-source-role-stage-v1"


def _sha(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _resolve(base: Path, value: str | Path) -> Path:
    path = Path(value)
    return path.resolve() if path.is_absolute() else (base / path).resolve()


def _release(array: np.ndarray) -> None:
    mapped = getattr(array, "_mmap", None)
    if mapped is not None and not mapped.closed and hasattr(mapped, "madvise"):
        try:
            mapped.madvise(mmap.MADV_DONTNEED)
        except OSError:
            pass


def _row_digest(row: np.ndarray) -> bytes:
    return hashlib.blake2b(memoryview(np.ascontiguousarray(row)).cast("B"),
                           digest_size=16).digest()


def _same_array_bits(left: np.ndarray, right: np.ndarray) -> bool:
    left = np.asarray(left)
    right = np.asarray(right)
    return (left.dtype == right.dtype and left.shape == right.shape and
            np.ascontiguousarray(left).tobytes() == np.ascontiguousarray(right).tobytes())


def _write_json(path: Path, value: dict[str, Any]) -> None:
    path.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")


def _role_files(manifest_path: Path, manifest: dict[str, Any], role: str):
    rows_path = _resolve(manifest_path.parent, manifest["role_arrays"][role])
    ids_path = _resolve(manifest_path.parent, manifest["role_id_arrays"][role])
    if (_sha(rows_path) != manifest["role_array_sha256"][role]
            or _sha(ids_path) != manifest["role_id_sha256"][role]):
        raise ValueError(f"role selector or stable-ID SHA changed for {role}")
    rows = np.load(rows_path, mmap_mode="r", allow_pickle=False)
    ids = np.load(ids_path, mmap_mode="r", allow_pickle=False)
    expected = int(manifest["role_sizes"][role])
    if (rows.ndim != 1 or rows.shape != (expected,) or rows.dtype.kind not in "iu"
            or ids.ndim != 1 or ids.shape != (expected,) or ids.dtype.kind not in "iu"):
        raise ValueError(f"role selectors/IDs do not match the audited role count: {role}")
    return rows_path, ids_path, rows, ids


def _checked_role_audit(path: Path, manifest_path: Path, manifest: dict[str, Any],
                        expected_sha: str) -> dict[str, Any]:
    if _sha(path) != expected_sha:
        raise ValueError("independent role-audit receipt SHA changed")
    audit = json.loads(path.read_text())
    if (audit.get("schema") != "benchmark-manager-independent-role-audit-v1"
            or audit.get("status") != "passed" or audit.get("failures")
            or audit.get("manifest_id") != manifest["manifest_id"]
            or Path(audit.get("manifest_path", "")).resolve() != manifest_path
            or audit.get("manifest_sha256") != _sha(manifest_path)):
        raise ValueError("role audit does not independently pass for the exact manifest")
    return audit


def _source_digest_array(manifest_path: Path, manifest: dict[str, Any], source_rows: int):
    audit = manifest.get("identity_audit", {})
    entry = audit.get("exact_vector_digests", {})
    path = Path(entry.get("path", "")).resolve()
    expected_sha = entry.get("sha256")
    if not path.is_file() or not expected_sha or _sha(path) != expected_sha:
        raise ValueError("full-source exact-vector digest sidecar is not bound or changed")
    digests = np.load(path, mmap_mode="r", allow_pickle=False)
    if (digests.dtype != np.dtype("V16") or digests.shape != (source_rows,)
            or entry.get("algorithm") != "BLAKE2b-128 of exact stored fp16 full DINO row bytes"):
        raise ValueError("full-source digest sidecar shape/dtype/algorithm is not the registered DINO identity")
    receipt_path = Path(audit.get("receipt_path", "")).resolve()
    if (not receipt_path.is_file() or _sha(receipt_path) != audit.get("receipt_sha256")):
        raise ValueError("full-source identity audit receipt changed")
    sidecars = {item.get("name"): item for item in audit.get("sidecars", [])}
    receipt_sidecar = sidecars.get("vector-digest-receipt.json", {})
    digest_receipt_path = Path(receipt_sidecar.get("path", "")).resolve()
    receipt_sha = receipt_sidecar.get("sha256")
    if (not digest_receipt_path.is_file() or not receipt_sha
            or _sha(digest_receipt_path) != receipt_sha):
        raise ValueError("full-source vector digest receipt is missing or changed")
    receipt = json.loads(digest_receipt_path.read_text())
    source_binding = receipt.get("source_manifest", {})
    source = manifest["source"]
    source_manifest_path = _resolve(manifest_path.parent, manifest["source"]["vector_manifest_path"])
    if (receipt.get("status") != "complete" or receipt.get("checks", {}).get("rows_hashed") != source_rows
            or receipt.get("checks", {}).get("sealed_role_values_read") is not False
            or receipt.get("digests", {}).get("path") != str(path)
            or receipt.get("digests", {}).get("sha256") != expected_sha
            or receipt.get("digests", {}).get("dtype") != "V16"
            or receipt.get("digests", {}).get("shape") != [source_rows]
            or receipt.get("digests", {}).get("algorithm")
               != "BLAKE2b-128 over each stored row's exact bytes in C order"
            or receipt.get("rows") != source_rows
            or receipt.get("dimension") != int(source["shape"][1])
            or np.dtype(receipt.get("source_dtype")) != np.dtype(source["dtype"])
            or Path(source_binding.get("path", "")).resolve() != source_manifest_path
            or source_binding.get("sha256") != manifest["source"]["vector_manifest_sha256"]):
        raise ValueError("full-source digest receipt does not bind the registered source store")
    return digests, {"path": str(path), "sha256": expected_sha,
                     "receipt_path": str(digest_receipt_path),
                     "receipt_sha256": _sha(digest_receipt_path),
                     "identity_audit_receipt_path": str(receipt_path),
                     "identity_audit_receipt_sha256": _sha(receipt_path)}


def stage_public_source_roles(*, manifest_path: str | Path,
                              role_audit_path: str | Path,
                              role_audit_sha256: str,
                              output_dir: str | Path,
                              roles: tuple[str, ...] = DEFAULT_PUBLIC_ROLES,
                              block_rows: int = 8192,
                              qualification_rows: int = 128) -> dict[str, Any]:
    """Stage public DINO source vectors and prove exact 128-row normalization.

    Role arrays are emitted in their audited manifest order.  Reads are
    scheduled jointly in ascending global source-row order and scattered to
    role-local positions, reducing shard seeks while preserving row identity.
    """
    started = time.monotonic()
    manifest_path = Path(manifest_path).resolve()
    audit_path = Path(role_audit_path).resolve()
    output_dir = Path(output_dir).resolve()
    if output_dir.exists():
        raise FileExistsError(f"refusing to overwrite public source-role stage: {output_dir}")
    projections = [role for role in roles if role in {"proj_1m", "proj_4m"}]
    if (not roles or len(set(roles)) != len(roles)
            or any(role not in PUBLIC_ROLES for role in roles)
            or "dev_queries" not in roles or "ref_heldout" not in roles
            or len(projections) != 1):
        raise ValueError(f"stage only the registered public roles {PUBLIC_ROLES}")
    if block_rows < 1 or block_rows > 16384 or qualification_rows != 128:
        raise ValueError("stage blocks must be bounded and normalization qualification is fixed at 128 rows")
    if not manifest_path.is_file():
        raise FileNotFoundError(manifest_path)
    manifest_sha = _sha(manifest_path)
    manifest = json.loads(manifest_path.read_text())
    if (manifest.get("schema") not in {"latent-basemap-benchmark-roles-v1",
                                       "latent-basemap-benchmark-partial-roles-v1"}
            or manifest.get("dataset_id") != "monet-dino-full"):
        raise ValueError("this source-search stage is restricted to the audited full-DINO role manifest")
    _checked_role_audit(audit_path, manifest_path, manifest, role_audit_sha256)
    source = manifest["source"]
    source_rows, dimension = (int(source["shape"][0]), int(source["shape"][1]))
    dtype = np.dtype(source["dtype"])
    if dtype != np.dtype("<f2") or dimension != 1536:
        raise ValueError("full-DINO source staging requires the registered FP16, 1536-dimensional store")
    identity_audit = manifest.get("identity_audit", {})
    full_digests, digest_identity = _source_digest_array(manifest_path, manifest, source_rows)
    role_data = {}
    for role in roles:
        files = _role_files(manifest_path, manifest, role)
        rows = files[2]
        if rows.size and (int(rows.min()) < 0 or int(rows.max()) >= source_rows):
            raise ValueError(f"role selector is outside the global source row space: {role}")
        role_data[role] = {"rows_path": files[0], "ids_path": files[1],
                           "rows": files[2], "ids": files[3],
                           "count": len(files[2])}

    # Build a compact row-to-output scatter plan; role assignment is already
    # audited, but staging independently refuses duplicate source rows.
    global_rows = np.concatenate([np.asarray(role_data[r]["rows"], dtype=np.int64)
                                  for r in roles])
    role_codes = np.concatenate([np.full(role_data[r]["count"], i, dtype=np.uint8)
                                 for i, r in enumerate(roles)])
    role_positions = np.concatenate([np.arange(role_data[r]["count"], dtype=np.int64)
                                     for r in roles])
    order = np.argsort(global_rows, kind="stable")
    ordered_rows = global_rows[order]
    if ordered_rows.size > 1 and np.any(ordered_rows[1:] == ordered_rows[:-1]):
        raise ValueError("public source roles overlap in global source rows")
    ordered_codes, ordered_positions = role_codes[order], role_positions[order]
    del global_rows, role_codes, role_positions, order

    output_dir.mkdir(parents=True, exist_ok=False)
    vectors = {}
    row_digests = {}
    role_receipts = {}
    for role in roles:
        count = role_data[role]["count"]
        vectors_path = output_dir / f"{role}.vectors.npy"
        digest_path = output_dir / f"{role}.row_digests.v16.npy"
        vectors[role] = np.lib.format.open_memmap(
            vectors_path, mode="w+", dtype=dtype, shape=(count, dimension))
        row_digests[role] = np.lib.format.open_memmap(
            digest_path, mode="w+", dtype="V16", shape=(count,))
        role_receipts[role] = {
            "rows": count, "shape": [count, dimension], "dtype": dtype.str,
            "vectors_path": str(vectors_path), "row_digests_path": str(digest_path),
            "role_selector_path": str(role_data[role]["rows_path"]),
            "role_selector_sha256": manifest["role_array_sha256"][role],
            "stable_ids_path": str(role_data[role]["ids_path"]),
            "stable_ids_sha256": manifest["role_id_sha256"][role],
        }
    store = source_store.open_verified_store(source, read_chunk_rows=min(block_rows, 8192))
    physical_read_hash = hashlib.sha256()
    row_digest_matches = 0
    normalized_raw_hash = hashlib.sha256()
    normalized_staged_hash = hashlib.sha256()
    dev_original_hash = hashlib.sha256()
    dev_staged_hash = hashlib.sha256()
    try:
        for begin in range(0, len(ordered_rows), block_rows):
            end = min(begin + block_rows, len(ordered_rows))
            selected_rows = ordered_rows[begin:end]
            block = store.read_rows(selected_rows, dtype=dtype)
            if block.dtype != dtype or block.shape != (end - begin, dimension):
                raise ValueError("verified source reader changed raw dtype or selected block shape")
            physical_read_hash.update(np.ascontiguousarray(selected_rows).view(np.uint8))
            source_digests = np.asarray(full_digests[selected_rows])
            actual_digests = np.empty(end - begin, dtype="V16")
            raw = np.ascontiguousarray(block)
            for local in range(end - begin):
                actual_digests[local] = _row_digest(raw[local])
            if not np.array_equal(actual_digests, source_digests):
                mismatch = int(np.flatnonzero(actual_digests != source_digests)[0])
                raise ValueError(f"staged raw vector differs from original full-row digest at source row {int(selected_rows[mismatch])}")
            row_digest_matches += end - begin
            for role_code, role in enumerate(roles):
                mask = ordered_codes[begin:end] == role_code
                if np.any(mask):
                    positions = ordered_positions[begin:end][mask]
                    vectors[role][positions] = block[mask]
                    row_digests[role][positions] = source_digests[mask]
            staged_block = np.empty_like(block)
            for role_code, role in enumerate(roles):
                mask = ordered_codes[begin:end] == role_code
                if np.any(mask):
                    positions = ordered_positions[begin:end][mask]
                    staged_block[mask] = vectors[role][positions]
            for norm_begin in range(0, len(block), qualification_rows):
                norm_end = min(norm_begin + qualification_rows, len(block))
                raw_norm = projection_search._read_block(
                    block, None, 0, norm_end - norm_begin,
                    order=np.arange(norm_begin, norm_end, dtype=np.int64))
                staged_norm = projection_search._read_block(
                    staged_block, None, 0, norm_end - norm_begin,
                    order=np.arange(norm_begin, norm_end, dtype=np.int64))
                if not _same_array_bits(raw_norm, staged_norm):
                    raise ValueError("FP32 normalized batch-128 output changed while scattering staged rows")
                normalized_raw_hash.update(np.ascontiguousarray(raw_norm).view(np.uint8))
                normalized_staged_hash.update(np.ascontiguousarray(staged_norm).view(np.uint8))
                del raw_norm, staged_norm
            store.release()
            del source_digests, actual_digests, raw, staged_block, block
            if end % (block_rows * 8) == 0 or end == len(ordered_rows):
                for role in roles:
                    vectors[role].flush()
                    row_digests[role].flush()
                    _release(vectors[role])
                    _release(row_digests[role])
                _release(full_digests)
        for role in roles:
            vectors[role].flush()
            row_digests[role].flush()
    finally:
        store.close()

    dev = role_data["dev_queries"]
    dev_order = np.argsort(np.asarray(dev["rows"], dtype=np.int64), kind="stable")
    staged_dev_raw = vectors["dev_queries"]
    independent_dev_store = source_store.open_verified_store(
        source, read_chunk_rows=min(block_rows, 8192))
    for begin in range(0, len(dev_order), qualification_rows):
        end = min(begin + qualification_rows, len(dev_order))
        positions = dev_order[begin:end]
        source_rows = np.asarray(dev["rows"][positions], dtype=np.int64)
        original_raw = independent_dev_store.read_rows(source_rows, dtype=dtype)
        for local, source_row in enumerate(source_rows):
            if _row_digest(original_raw[local]) != bytes(full_digests[source_row]):
                raise ValueError(f"independent public dev reread differs from full-source digest at row {int(source_row)}")
        original = projection_search._read_block(original_raw, None, 0, len(original_raw))
        staged = projection_search._read_block(staged_dev_raw, None, begin, end,
                                                order=dev_order)
        if not _same_array_bits(original, staged):
            raise ValueError(f"FP32 normalized physical-order public dev batch-128 mismatch at {begin}:{end}")
        dev_original_hash.update(np.ascontiguousarray(original).view(np.uint8))
        dev_staged_hash.update(np.ascontiguousarray(staged).view(np.uint8))
        del original_raw, original, staged, positions, source_rows
        independent_dev_store.release()
    independent_dev_store.close()
    del staged_dev_raw
    if dev_original_hash.hexdigest() != dev_staged_hash.hexdigest():
        raise ValueError("public dev normalized output hashes differ")
    if normalized_raw_hash.hexdigest() != normalized_staged_hash.hexdigest():
        raise ValueError("gathered-role normalized output hashes differ")
    qualification = {
        "status": "passed", "batch_rows": qualification_rows,
        "all_gathered_rows": {"passed": True, "rows": len(ordered_rows),
                               "ordering": "ascending global source row",
                               "source_normalized_sha256": normalized_raw_hash.hexdigest(),
                               "staged_normalized_sha256": normalized_staged_hash.hexdigest()},
        "public_dev_queries": {"passed": True, "rows": role_data["dev_queries"]["count"],
                               "ordering": "ascending global source row; independently re-read after gather",
                               "source_normalized_sha256": dev_original_hash.hexdigest(),
                               "staged_normalized_sha256": dev_staged_hash.hexdigest()},
        "arithmetic": "projection_search._read_block; FP32 conversion then FP32 L2 normalization",
        "source_code_path": str(Path(projection_search.__file__).resolve()),
        "source_code_sha256": _sha(Path(projection_search.__file__).resolve()),
    }
    store.close()

    # Recheck source and identity bindings after the complete read/write pass.
    if _sha(manifest_path) != manifest_sha or _sha(audit_path) != role_audit_sha256:
        raise ValueError("role manifest or role audit changed during staging")
    if _sha(digest_identity["path"]) != digest_identity["sha256"]:
        raise ValueError("full-source vector digest sidecar changed during staging")
    source_manifest_path = _resolve(manifest_path.parent, source["vector_manifest_path"])
    source_receipt_path = _resolve(manifest_path.parent, source["vector_receipt_path"])
    if (_sha(source_manifest_path) != source["vector_manifest_sha256"]
            or _sha(source_receipt_path) != source["vector_receipt_sha256"]
            or _sha(Path(digest_identity["receipt_path"])) != digest_identity["receipt_sha256"]):
        raise ValueError("a bound source manifest or verification/digest receipt changed during staging")
    for role in roles:
        data = role_data[role]
        if (_sha(data["rows_path"]) != manifest["role_array_sha256"][role]
                or _sha(data["ids_path"]) != manifest["role_id_sha256"][role]):
            raise ValueError(f"role identity changed during staging: {role}")
        vectors_path = Path(role_receipts[role]["vectors_path"])
        digest_path = Path(role_receipts[role]["row_digests_path"])
        role_receipts[role]["vectors_sha256"] = _sha(vectors_path)
        role_receipts[role]["vectors_bytes"] = vectors_path.stat().st_size
        role_receipts[role]["row_digests_sha256"] = _sha(digest_path)
        role_receipts[role]["row_digests_bytes"] = digest_path.stat().st_size
        role_receipts[role]["source_row_digest_content_sha256"] = hashlib.sha256(
            np.ascontiguousarray(row_digests[role]).view(np.uint8)).hexdigest()
        del vectors[role], row_digests[role]
    source_records = json.loads(Path(source["vector_receipt_path"]).read_text())["sources"]
    for record in source_records:
        path = Path(record["path"])
        stat = path.stat()
        if stat.st_size != record["bytes"] or stat.st_mtime_ns != record["mtime_ns"]:
            raise ValueError(f"source shard stat changed during staging: {path}")
    receipt = {
        "schema": SCHEMA, "status": "complete", "dataset_id": manifest["dataset_id"],
        "role_manifest": {"path": str(manifest_path), "manifest_id": manifest["manifest_id"],
                           "sha256": manifest_sha},
        "role_audit": {"path": str(audit_path), "sha256": role_audit_sha256,
                       "schema": "benchmark-manager-independent-role-audit-v1"},
        "source": {"shape": list(source["shape"]), "dtype": dtype.str,
                   "metric": source.get("metric"), "preprocessing": source.get("preprocessing"),
                   "store_identity": store.identity,
                   "vector_manifest_path": str(_resolve(manifest_path.parent,
                                                         source["vector_manifest_path"])),
                   "vector_manifest_sha256": source["vector_manifest_sha256"],
                   "vector_receipt_path": str(_resolve(manifest_path.parent,
                                                        source["vector_receipt_path"])),
                   "vector_receipt_sha256": source["vector_receipt_sha256"]},
        "source_row_digest_identity": digest_identity,
        "roles": role_receipts,
        "joint_read": {"ordering": "ascending global source row, union of public role selectors",
                       "block_rows": block_rows,
                       "selected_rows": len(ordered_rows),
                       "global_source_rows_sha256": physical_read_hash.hexdigest(),
                       "duplicate_global_rows": 0,
                       "row_digest_matches": row_digest_matches,
                       "row_digest_algorithm": "BLAKE2b-128 over exact stored row bytes"},
        "normalization_qualification": qualification,
        "test_role_values_read": False,
        "elapsed_seconds": time.monotonic() - started,
        "implementation": {"path": str(Path(__file__).resolve()),
                           "sha256": _sha(Path(__file__).resolve())},
    }
    receipt_path = output_dir / "stage_receipt.json"
    _write_json(receipt_path, receipt)
    receipt["receipt_path"] = str(receipt_path)
    receipt["receipt_sha256"] = _sha(receipt_path)
    return receipt


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--role-audit", type=Path, required=True)
    parser.add_argument("--role-audit-sha256", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--roles", nargs="+", default=list(DEFAULT_PUBLIC_ROLES), choices=PUBLIC_ROLES)
    parser.add_argument("--block-rows", type=int, default=8192)
    args = parser.parse_args()
    result = stage_public_source_roles(
        manifest_path=args.manifest, role_audit_path=args.role_audit,
        role_audit_sha256=args.role_audit_sha256, output_dir=args.output_dir,
        roles=tuple(args.roles), block_rows=args.block_rows)
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
