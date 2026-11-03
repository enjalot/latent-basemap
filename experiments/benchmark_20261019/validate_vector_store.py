"""Stream a verified vector store and record non-finite or zero-norm rows."""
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
        for block in iter(lambda: f.read(8 << 20), b""):
            h.update(block)
    return h.hexdigest()


def validate(manifest_path: Path, source_receipt_path: Path, invalid_rows_path: Path,
             receipt_path: Path, *, block_rows: int = 8192,
             output_cap_bytes: int = 200 * 1024**2) -> dict:
    started = time.monotonic()
    manifest_path, source_receipt_path = manifest_path.resolve(), source_receipt_path.resolve()
    manifest = json.loads(manifest_path.read_text())
    receipt = json.loads(source_receipt_path.read_text())
    manifest_sha, source_receipt_sha = sha(manifest_path), sha(source_receipt_path)
    binding = receipt.get("source_manifest") or {}
    if receipt.get("status") != "complete":
        raise ValueError("completed exact-vector source receipt is required")
    if (Path(binding.get("path", "")).resolve() != manifest_path or
            binding.get("sha256") != manifest_sha):
        raise ValueError("source receipt does not bind the exact ordered source manifest")
    declared = manifest.get("source_records")
    if declared is None:
        declared = [{"path": p, "format": "npy"} for p in manifest["sources"]]
    if len(declared) != len(receipt["sources"]):
        raise ValueError("manifest and source receipt have different shard counts")
    invalid_rows_path.parent.mkdir(parents=True, exist_ok=True)
    receipt_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_invalid = invalid_rows_path.with_suffix(invalid_rows_path.suffix + ".tmp")
    n_invalid = 0
    offset = 0
    records = []
    with tmp_invalid.open("wb") as out:
        for spec, verified in zip(declared, receipt["sources"]):
            path = Path(verified["path"]).resolve()
            if Path(spec["path"]).resolve() != path:
                raise ValueError("manifest and source receipt shard order differs")
            if spec.get("format", "npy") != verified.get("format", "npy"):
                raise ValueError(f"source format changed: {path}")
            st = path.stat()
            if (st.st_size, st.st_mtime_ns) != (verified["bytes"], verified["mtime_ns"]):
                raise ValueError(f"source changed since exact-vector identity scan: {path}")
            fmt = verified.get("format", "npy")
            if fmt == "npy":
                x = np.load(path, mmap_mode="r", allow_pickle=False)
            elif fmt == "raw":
                x = np.memmap(path, mode="r", dtype=np.dtype(verified["dtype"]),
                              shape=tuple(verified["shape"]), order="C")
                tail = st.st_size - x.nbytes
                if tail != int(verified.get("ignored_trailing_bytes", 0)):
                    raise ValueError(f"raw file tail policy mismatch: {path}")
            else:
                raise ValueError(f"unsupported source storage: {fmt}")
            if (list(x.shape) != list(verified["shape"]) or x.ndim != 2 or
                    x.dtype.str != verified["dtype"] or not x.flags.c_contiguous):
                raise ValueError(f"source header changed since identity scan: {path}")
            before = n_invalid
            for start in range(0, len(x), block_rows):
                stop = min(start + block_rows, len(x))
                block = np.asarray(x[start:stop])
                finite = np.isfinite(block).all(axis=1)
                with np.errstate(over="ignore", invalid="ignore", under="ignore"):
                    norms = np.linalg.norm(block.astype(np.float32, copy=False), axis=1)
                bad = np.flatnonzero(~(finite & np.isfinite(norms) & (norms > 0)))
                if len(bad):
                    np.asarray(bad + offset + start, dtype="<u8").tofile(out)
                    n_invalid += len(bad)
                    if out.tell() > output_cap_bytes:
                        raise ValueError("invalid-row ID sidecar exceeded approved output cap")
                del block, finite, norms, bad
                mapped = getattr(x, "_mmap", None)
                if mapped is not None and hasattr(mapped, "madvise"):
                    mapped.madvise(mmap.MADV_DONTNEED)
            records.append({"path": str(path), "rows": len(x), "global_start": offset,
                            "invalid_rows": n_invalid - before,
                            "source_sha256": verified["sha256"],
                            "source_bytes": verified["bytes"], "source_mtime_ns": verified["mtime_ns"]})
            offset += len(x)
            mapped = getattr(x, "_mmap", None)
            if mapped is not None:
                mapped.close()
    if offset != int(manifest["expected_rows"]) or offset != int(receipt["rows"]):
        raise ValueError("verified concatenated row count differs from manifest")
    os.replace(tmp_invalid, invalid_rows_path)
    if n_invalid == 0:
        invalid_rows_path.unlink()
        invalid_descriptor = {"path": None, "dtype": "<u8", "rows": 0, "sha256": None, "bytes": 0}
    else:
        invalid_descriptor = {"path": str(invalid_rows_path), "dtype": "<u8", "rows": n_invalid,
                              "sha256": sha(invalid_rows_path), "bytes": invalid_rows_path.stat().st_size}
    result = {
        "schema": "benchmark-vector-value-validity-v1", "status": "verified",
        "validator_code": {"path": str(Path(__file__).resolve()),
                           "sha256": sha(Path(__file__).resolve())},
        "dataset_id": manifest["dataset_id"],
        "source_manifest": {"path": str(manifest_path), "sha256": manifest_sha},
        "source_verification_receipt": {"path": str(source_receipt_path), "sha256": source_receipt_sha},
        "source_rows": offset, "dimension": int(receipt["dimension"]),
        "source_dtype": receipt["source_dtype"],
        "rule": "valid iff every stored component is finite and row L2 norm computed in float32 is finite and strictly positive",
        "valid_rows": offset - n_invalid, "invalid_rows": n_invalid,
        "invalid_global_source_row_ids": invalid_descriptor,
        "per_source": records,
        "checks": {"vector_values_read_for_validity_only": True,
                   "source_bytes_may_include_protected_or_sealed_rows": True,
                   "sealed_role_vectors_extracted_for_evaluation": False,
                   "inference_or_scoring_performed": False, "test_outcomes_read": False},
        "seconds": time.monotonic() - started,
    }
    tmp = receipt_path.with_suffix(receipt_path.suffix + ".tmp")
    tmp.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    os.replace(tmp, receipt_path)
    return result


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--source-receipt", type=Path, required=True)
    ap.add_argument("--invalid-rows", type=Path, required=True)
    ap.add_argument("--receipt", type=Path, required=True)
    ap.add_argument("--block-rows", type=int, default=8192)
    ap.add_argument("--output-cap-bytes", type=int, default=200 * 1024**2)
    a = ap.parse_args()
    print(json.dumps(validate(a.manifest, a.source_receipt, a.invalid_rows, a.receipt,
                              block_rows=a.block_rows, output_cap_bytes=a.output_cap_bytes), indent=2))


if __name__ == "__main__":
    main()
