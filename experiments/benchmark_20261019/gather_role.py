"""Gather one audited source-store role into a contiguous fp16 matrix for cuVS."""

from __future__ import annotations

import hashlib
import json
import mmap
import os
from pathlib import Path
import resource
import sys
import time
import traceback

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO))


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + f".{os.getpid()}.tmp")
    temp.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")
    os.replace(temp, path)


def resolve_output_dtype(source_dtype: np.dtype, requested: str | None) -> np.dtype:
    source_dtype = np.dtype(source_dtype)
    output_dtype = np.dtype(requested) if requested is not None else source_dtype
    if output_dtype != source_dtype:
        raise ValueError("shared role gather must preserve source dtype")
    return output_dtype


def run(spec_path: str) -> dict:
    from experiments.benchmark_20261019.native_fit import audit_spec_contract

    started = time.monotonic()
    spec = json.loads(Path(spec_path).resolve().read_text())
    out = Path(spec["output_path"]).resolve()
    receipt_path = Path(spec.get("receipt_path", str(out) + ".receipt.json")).resolve()
    try:
        audit = audit_spec_contract(spec)
        train = spec["roles"]["train"]
        sharded_source = spec["inputs"].get("source_vector_store_manifest")
        source_store = None
        if sharded_source is not None:
            from experiments.benchmark_20261019.source_store import open_verified_store
            source_store = open_verified_store(sharded_source)
            source_shape, source_dtype = source_store.shape, np.dtype(source_store.dtype)
            source = None
        else:
            source_path = Path(spec["inputs"]["source_vector_store"]).resolve()
            source = np.load(source_path, mmap_mode="r", allow_pickle=False)
            source_shape, source_dtype = source.shape, source.dtype
        rows = np.load(train["store_rows"], mmap_mode="r", allow_pickle=False)
        if rows.dtype.kind not in "iu" or rows.ndim != 1 or len(rows) != int(train["rows"]):
            raise ValueError("train selector must be an aligned integer vector")
        if rows.dtype.kind == "i" and np.any(rows < 0) or np.any(rows >= source_shape[0]):
            raise ValueError("train selector is out of source-store bounds")
        if len(source_shape) != 2 or source_dtype.kind != "f":
            raise ValueError("gather source must be rank-2 floating-point vectors")
        output_dtype = resolve_output_dtype(source_dtype, spec.get("output_dtype"))
        if out.exists():
            raise FileExistsError(f"refusing to overwrite gathered role vectors: {out}")
        out.parent.mkdir(parents=True, exist_ok=True)
        matrix = np.lib.format.open_memmap(out, mode="w+", dtype=output_dtype,
                                           shape=(len(rows), source_shape[1]))
        batch = int(spec.get("batch_rows", 8192))
        # Read the source store in physical order to limit random page churn,
        # then scatter each gathered block back to the canonical role order.
        read_order = np.argsort(rows, kind="stable")
        for begin in range(0, len(rows), batch):
            end = min(begin + batch, len(rows))
            role_rows = read_order[begin:end]
            if source_store is not None:
                matrix[role_rows] = source_store.read_rows(rows[role_rows])
            else:
                matrix[role_rows] = source[rows[role_rows]]
            # Random role rows touch far more source pages than the gathered
            # block size. Drop clean mmap pages each pass so scheduler RSS
            # reflects working memory rather than file-cache churn.
            if source_store is not None:
                source_store.release()
            else:
                try:
                    source._mmap.madvise(mmap.MADV_DONTNEED)
                except (AttributeError, OSError):
                    pass
        matrix.flush()
        del matrix
        result = {
            "status": "complete", "dataset": spec["dataset"],
            "role_name": spec.get("role_name", "train"),
            "rows": len(rows), "dimensions": int(source_shape[1]),
            "source_dtype": np.dtype(source_dtype).str,
            "dtype": np.dtype(output_dtype).str,
            "output_cast": ("fp32_to_fp16_model_input" if output_dtype != source_dtype else "none"),
            "role_manifest_id": audit["role_manifest_id"],
            "role_manifest_path": audit["role_manifest_path"],
            "role_manifest_sha256": audit["role_manifest_sha256"],
            "source_vector_store_identity": audit,
            "role_identity": {"ordered_ids_path": str(Path(train["ids"]).resolve()),
                              "ordered_ids_sha256": audit["role_id_manifest_sha256"]["train"],
                              "store_rows_path": str(Path(train["store_rows"]).resolve()),
                              "store_rows_sha256": audit["role_store_rows_manifest_sha256"]["train"]},
            "selector_processing_order": "stable physical source-row order; output scattered to manifest role order",
            "physical_read_order_sha256": hashlib.sha256(
                np.ascontiguousarray(read_order).view(np.uint8)).hexdigest(),
            "batch_rows": batch, "output": {"path": str(out), "sha256": sha(out),
                                              "bytes": out.stat().st_size},
            "elapsed_seconds": time.monotonic() - started,
            "max_rss_bytes": int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024),
        }
        write(receipt_path, result)
        if source_store is not None:
            source_store.close()
        return result
    except BaseException as exc:
        result = {"status": "failed", "error": repr(exc),
                  "traceback": traceback.format_exc(),
                  "elapsed_seconds": time.monotonic() - started}
        write(receipt_path, result)
        return result


def main() -> int:
    if len(sys.argv) != 2:
        return 2
    result = run(sys.argv[1])
    print(json.dumps({k: result.get(k) for k in ("status", "rows", "elapsed_seconds", "error")},
                     sort_keys=True), flush=True)
    return 0 if result.get("status") == "complete" else 1


if __name__ == "__main__":
    raise SystemExit(main())
