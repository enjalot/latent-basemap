"""Blindly derive exact FP16 identities in the frozen DINO PCA-768 space.

Reads full-source DINO rows and applies the registered frozen transform only to
produce exact-vector identity digests. It performs no role extraction,
inference, scoring, or test-outcome access and persists no transformed vectors.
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


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(16 << 20), b""):
            h.update(block)
    return h.hexdigest()


def run(manifest_path: Path, source_receipt_path: Path, pca_model_path: Path,
        pca_manifest_path: Path, output_path: Path, receipt_path: Path,
        invalid_source_path: Path, invalid_pca_path: Path, invalid_union_path: Path,
        *, pca_audit_path: Path | None = None, block_rows: int = 20_000,
        expected_source_rows: int = 103_816_750) -> dict:
    import threadpoolctl

    started = time.monotonic()
    manifest_path, source_receipt_path = manifest_path.resolve(), source_receipt_path.resolve()
    pca_model_path, pca_manifest_path = pca_model_path.resolve(), pca_manifest_path.resolve()
    if pca_audit_path is not None:
        pca_audit_path = pca_audit_path.resolve()
    manifest = json.loads(manifest_path.read_text())
    source_receipt = json.loads(source_receipt_path.read_text())
    pca_manifest = json.loads(pca_manifest_path.read_text())
    manifest_sha, source_receipt_sha = sha(manifest_path), sha(source_receipt_path)
    binding = source_receipt.get("source_manifest") or {}
    if (source_receipt.get("status") != "complete" or
            Path(binding.get("path", "")).resolve() != manifest_path or
            binding.get("sha256") != manifest_sha):
        raise ValueError("full DINO exact-vector receipt does not bind its ordered vector manifest")
    if (manifest.get("dataset_id") != "monet-dino-full" or manifest.get("dimension") != 1536 or
            manifest.get("dtype") != "<f2" or int(manifest.get("expected_rows", -1)) != expected_source_rows):
        raise ValueError("unexpected full DINO source store contract")
    expected_model_sha = pca_manifest.get("pca_model_sha256")
    model_sha = sha(pca_model_path)
    if expected_model_sha and expected_model_sha != model_sha:
        raise ValueError("PCA model digest differs from its manifest")
    if pca_manifest.get("dim_in") != 1536 or pca_manifest.get("dim_out") != 768:
        raise ValueError("frozen PCA manifest is not 1536 -> 768")
    if "6M draw only" not in pca_manifest.get("fit_on", ""):
        raise ValueError("PCA fit provenance does not identify the registered frozen 6M fit")
    pca_audit = None
    if pca_audit_path is not None:
        pca_audit = json.loads(pca_audit_path.read_text())
        audit_model = next((r for r in pca_audit.get("files", [])
                            if Path(r.get("path", "")).resolve() == pca_model_path), None)
        if (pca_audit.get("status") != "verified" or pca_audit.get("fit_rows") != 6_000_000 or
                not pca_audit.get("fit_ids_equal_nested_6m_membership") or
                not pca_audit.get("fit_val_test_disjoint") or audit_model is None or
                audit_model.get("sha256") != model_sha):
            raise ValueError("campaign PCA fit-identity audit does not verify the frozen 6M model/roles")

    pca = np.load(pca_model_path, allow_pickle=False)
    mean = np.ascontiguousarray(pca["mean"], dtype=np.float32)
    components = np.ascontiguousarray(pca["components"], dtype=np.float32)
    if mean.shape != (1536,) or components.shape != (1536, 768):
        raise ValueError("PCA model tensor shapes do not match the frozen transform contract")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    total = int(manifest["expected_rows"])
    digests = np.lib.format.open_memmap(output_path, mode="w+", dtype="V16", shape=(total,))
    invalid_source_path.parent.mkdir(parents=True, exist_ok=True)
    invalid_source_path.write_bytes(b"")
    invalid_pca_path.write_bytes(b"")
    invalid_source_count = invalid_pca_count = 0
    invalid_source_hash = hashlib.sha256()
    invalid_pca_hash = hashlib.sha256()
    invalid_union_rows: list[np.ndarray] = []
    sources = manifest.get("source_records", [])
    source_receipts = source_receipt.get("sources", [])
    if len(sources) != len(source_receipts) or not sources:
        raise ValueError("full DINO source manifest and digest receipt shard counts differ")
    row_offset = 0
    input_records = []
    hashers = []
    for spec, receipt in zip(sources, source_receipts):
        path = Path(receipt["path"]).resolve()
        if Path(spec["path"]).resolve() != path or spec.get("format") != "npy":
            raise ValueError("unsupported/reordered source record in full DINO manifest")
        st = path.stat()
        if (st.st_size, st.st_mtime_ns) != (receipt["bytes"], receipt["mtime_ns"]):
            raise ValueError(f"DINO source changed after exact-vector scan: {path}")
        x = np.load(path, mmap_mode="r", allow_pickle=False)
        if x.dtype.str != "<f2" or x.shape != tuple(receipt["shape"]):
            raise ValueError(f"DINO source shape/dtype differs from receipt: {path}")
        input_records.append({"path": str(path), "rows": len(x), "shape": list(x.shape),
                              "dtype": x.dtype.str, "bytes": st.st_size, "mtime_ns": st.st_mtime_ns,
                              "source_sha256": receipt["sha256"], "global_start": row_offset})
        source_hasher = hashlib.sha256()
        with path.open("rb") as f:
            source_hasher.update(f.read(int(x.offset)))
        hashers.append((x, source_hasher, receipt["sha256"]))
        row_offset += len(x)
    if row_offset != total:
        raise ValueError("DINO shards do not cover exact expected full-source rows")

    with threadpoolctl.threadpool_limits(limits=4):
        for source_idx, ((x, source_hasher, expected_source_sha), input_info) in enumerate(zip(hashers, input_records)):
            base = input_info["global_start"]
            for lo in range(0, len(x), block_rows):
                hi = min(lo + block_rows, len(x))
                source_block = np.asarray(x[lo:hi])
                source_hasher.update(memoryview(source_block).cast("B"))
                source_finite = np.isfinite(source_block).all(axis=1)
                source_nonzero = np.any(source_block != 0, axis=1)
                source_invalid = ~(source_finite & source_nonzero)
                block = source_block.astype(np.float32)
                projected = (block - mean) @ components
                norms = np.linalg.norm(projected, axis=1, keepdims=True)
                projected_finite = np.isfinite(projected).all(axis=1) & np.isfinite(norms[:, 0])
                projected_nonzero = norms[:, 0] > 0
                pca_invalid = ~(projected_finite & projected_nonzero) | source_invalid
                good = ~pca_invalid
                projected[good] /= norms[good] + np.float32(1e-12)
                stored = projected.astype(np.float16)
                stored_valid = np.isfinite(stored).all(axis=1) & np.any(stored != 0, axis=1)
                pca_invalid |= ~stored_valid
                for j, row in enumerate(stored):
                    digests[base + lo + j] = (np.void(hashlib.blake2b(memoryview(row).cast("B"), digest_size=16).digest())
                                                if not pca_invalid[j] else np.void(bytes(16)))
                source_rows = np.flatnonzero(source_invalid).astype("<u8") + base + lo
                pca_rows = np.flatnonzero(pca_invalid).astype("<u8") + base + lo
                if len(source_rows):
                    with invalid_source_path.open("ab") as f:
                        source_rows.tofile(f)
                    invalid_source_hash.update(source_rows.tobytes()); invalid_source_count += len(source_rows)
                if len(pca_rows):
                    with invalid_pca_path.open("ab") as f:
                        pca_rows.tofile(f)
                    invalid_pca_hash.update(pca_rows.tobytes()); invalid_pca_count += len(pca_rows)
                if len(source_rows) or len(pca_rows):
                    invalid_union_rows.append(np.union1d(source_rows, pca_rows))
                digests.flush(); digests._mmap.madvise(mmap.MADV_DONTNEED)
                x._mmap.madvise(mmap.MADV_DONTNEED)
            if source_hasher.hexdigest() != expected_source_sha:
                raise ValueError(f"DINO source content differs from exact-vector scan: {input_info['path']}")
    digests.flush()
    digest_sha = sha(output_path)
    del digests
    invalid_union = (np.unique(np.concatenate(invalid_union_rows)).astype("<u8")
                     if invalid_union_rows else np.empty(0, dtype="<u8"))
    invalid_union_path.parent.mkdir(parents=True, exist_ok=True)
    invalid_union.tofile(invalid_union_path)
    result = {
        "schema": "benchmark-exact-vector-digests-frozen-dino-pca768-v1", "status": "complete",
        "dataset_id": "monet-dino-pca768", "rows": total, "dimension": 768, "source_dtype": "<f2",
        "derived_from": {"source_manifest": {"path": str(manifest_path), "sha256": manifest_sha},
            "source_vector_digest_receipt": {"path": str(source_receipt_path), "sha256": source_receipt_sha}},
        "pca_transform": {"manifest_path": str(pca_manifest_path), "manifest_sha256": sha(pca_manifest_path),
            "model_path": str(pca_model_path), "model_sha256": model_sha,
            "fit_identity_audit": None if pca_audit_path is None else {
                "path": str(pca_audit_path), "sha256": sha(pca_audit_path), "status": pca_audit["status"]},
            "mean_sha256": hashlib.sha256(mean.tobytes()).hexdigest(),
            "components_sha256": hashlib.sha256(components.tobytes()).hexdigest(),
            "operation": "float32 x; y=(x-mean) @ components; y/=norm(y)+1e-12; cast to little-endian float16; BLAKE2b-128 exact stored bytes",
            "fit_population": "registered 6M draw only; that identity exposure is excluded from both paired DINO roles"},
        "digests": {"path": str(output_path), "dtype": "V16", "shape": [total],
            "algorithm": "BLAKE2b-128 over exact row-major FP16 PCA-768 representation bytes",
            "sha256": digest_sha, "bytes": output_path.stat().st_size},
        "invalid_rows": {
            "source_nonfinite_or_zero": {"path": str(invalid_source_path), "dtype": "<u8",
                "count": invalid_source_count, "sha256": sha(invalid_source_path),
                "incremental_sha256": invalid_source_hash.hexdigest()},
            "derived_pca_nonfinite_or_zero": {"path": str(invalid_pca_path), "dtype": "<u8",
                "count": invalid_pca_count, "sha256": sha(invalid_pca_path),
                "incremental_sha256": invalid_pca_hash.hexdigest()},
            "union_for_exclusion": {"path": str(invalid_union_path), "dtype": "<u8",
                "count": int(len(invalid_union)), "sha256": sha(invalid_union_path)},
        },
        "sources": input_records,
        "source_bytes_read": sum(int(r["bytes"]) for r in input_records),
        "source_gib_read": sum(int(r["bytes"]) for r in input_records) / (1024 ** 3),
        "block_rows": block_rows,
        "checks": {"full_source_values_read_for_identity_and_frozen_transform": True,
            "source_values_read_for_quality_or_evaluation": False,
            "finite_nonzero_source_validity_checked": True, "finite_nonzero_derived_pca_validity_checked": True,
            "all_rows_valid": int(len(invalid_union)) == 0,
            "sealed_role_vectors_extracted_for_evaluation": False, "inference_or_scoring_performed": False,
            "test_outcomes_read": False, "transformed_full_matrix_persisted": False},
        "scanner_code_sha256": sha(Path(__file__).resolve()), "seconds": time.monotonic() - started,
        "numeric_execution": {"block_rows": block_rows, "blas_thread_limit": 4,
            "threadpools": threadpoolctl.threadpool_info(),
            "note": "Selected-row PCA generation must reuse registered arithmetic, FP16 cast, and block shape for exact digest reproduction."},
    }
    receipt_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = receipt_path.with_suffix(receipt_path.suffix + ".tmp")
    tmp.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    os.replace(tmp, receipt_path)
    return result


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--source-receipt", type=Path, required=True)
    ap.add_argument("--pca-model", type=Path, required=True)
    ap.add_argument("--pca-manifest", type=Path, required=True)
    ap.add_argument("--pca-audit", type=Path)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--receipt", type=Path, required=True)
    ap.add_argument("--invalid-source-rows", type=Path, required=True)
    ap.add_argument("--invalid-pca-rows", type=Path, required=True)
    ap.add_argument("--invalid-union-rows", type=Path, required=True)
    ap.add_argument("--block-rows", type=int, default=20_000)
    a = ap.parse_args()
    result = run(a.manifest, a.source_receipt, a.pca_model, a.pca_manifest, a.output, a.receipt,
                 a.invalid_source_rows, a.invalid_pca_rows, a.invalid_union_rows,
                 pca_audit_path=a.pca_audit, block_rows=a.block_rows)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
