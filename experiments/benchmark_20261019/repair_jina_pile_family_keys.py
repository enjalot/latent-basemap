"""Repair uninitialized Pile family prefixes at metadata batch boundaries.

The historical extractor assigned chunk-index runs independently inside each
Arrow batch. A batch beginning mid-document left its prefix uninitialized. This
fresh derivative carries the run key across Arrow and parquet boundaries while
preserving the other 25M family keys byte-for-byte.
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


ROOT = Path("/data2/latent-basemap-research/benchmark-20261019")
DEFAULT_IDENTITY = ROOT / "datasets/jina-multilingual/identity"


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(8 << 20), b""):
            h.update(block)
    return h.hexdigest()


def run_key(namespace: str, ordinal: int) -> bytes:
    # Preserve the already registered sidecar contract:
    # hash_key("en-pile", f"document-run:{ordinal}").
    value = f"{namespace}:document-run:{ordinal}".encode("utf-8")
    return hashlib.blake2b(value, digest_size=16).digest()


def labels_and_omissions(file_batches, *, namespace="en-pile"):
    """Yield family-key arrays for an ordered stream, carrying across batches/files.

    `file_batches` is an ordered iterable of files, each an iterable of 1-D
    chunk_index arrays. Batch boundaries never reset a document. A file
    boundary is treated exactly like a batch boundary: index 0 starts a new
    document, otherwise only the next sequential index can prove continuation.
    """
    ordinal = 0
    previous_index = None
    current_key = None
    for batches in file_batches:
        for values in batches:
            indices = np.asarray(values, dtype=np.int64)
            if indices.ndim != 1:
                raise ValueError("chunk_index batches must be one-dimensional")
            keys = np.empty(len(indices), dtype="V16")
            omitted = np.zeros(len(indices), dtype=np.bool_)
            reset_rows = np.flatnonzero(indices == 0)
            first_reset = int(reset_rows[0]) if len(reset_rows) else len(indices)
            omitted[:first_reset] = True
            for i, index_value in enumerate(indices):
                index = int(index_value)
                if index < 0:
                    raise ValueError("negative chunk_index")
                if index == 0:
                    ordinal += 1
                    current_key = run_key(namespace, ordinal)
                else:
                    if previous_index is None or current_key is None:
                        raise ValueError("source begins with a nonzero chunk_index")
                    if index != previous_index + 1:
                        raise ValueError(
                            f"chunk_index discontinuity: {previous_index} -> {index}")
                keys[i] = current_key
                previous_index = index
            yield keys, omitted


def labels_for_batches(file_batches, *, namespace="en-pile"):
    """Compatibility wrapper yielding only the corrected keys."""
    for keys, _ in labels_and_omissions(file_batches, namespace=namespace):
        yield keys


def _source_batches(source, batch_rows, ordered_stream_hash, file_records):
    path = Path(source["path"])
    before = path.stat()
    expected = (int(source["bytes"]), int(source["mtime_ns"]), int(source["inode"]))
    actual = (int(before.st_size), int(before.st_mtime_ns), int(before.st_ino))
    if actual != expected:
        raise ValueError(f"source parquet changed since family extraction: {path}")
    parquet = pq.ParquetFile(path)
    if parquet.metadata.num_rows < int(source["rows_used"]):
        raise ValueError(f"source parquet is shorter than the bound prefix: {path}")
    actual_metadata_sha = hashlib.sha256(json.dumps(
        parquet.metadata.to_dict(), sort_keys=True, separators=(",", ":"), default=str
    ).encode()).hexdigest()
    if actual_metadata_sha != source.get("metadata_sha256"):
        raise ValueError(f"parquet metadata identity changed: {path}")

    remaining = int(source["rows_used"])
    row_count = 0
    for batch in parquet.iter_batches(columns=["chunk_index"], batch_size=batch_rows,
                                      use_threads=False):
        if remaining <= 0:
            break
        take = min(len(batch), remaining)
        values = np.asarray(batch.column(0).slice(0, take).to_numpy(zero_copy_only=False),
                            dtype=np.int64)
        ordered_stream_hash.update(values.astype("<i8", copy=False).tobytes())
        remaining -= take
        row_count += take
        yield values
    if remaining:
        raise ValueError(f"metadata prefix short by {remaining} rows: {path}")
    after = path.stat()
    if (after.st_size, after.st_mtime_ns, after.st_ino) != actual:
        raise ValueError(f"source parquet changed during read: {path}")
    file_records.append({"path": str(path.resolve()), "rows_used": row_count,
                         "bytes": actual[0], "mtime_ns": actual[1], "inode": actual[2],
                         "parquet_metadata_sha256": actual_metadata_sha})


def repair(source_receipt_path: Path, input_sidecar: Path,
           output_sidecar: Path, output_receipt: Path, batch_rows=65536) -> dict:
    source_receipt_path = source_receipt_path.resolve()
    input_sidecar, output_sidecar = input_sidecar.resolve(), output_sidecar.resolve()
    output_receipt = output_receipt.resolve()
    if output_sidecar.exists() or output_receipt.exists():
        raise FileExistsError("repair outputs must be fresh paths")
    started = time.monotonic()
    old_receipt = json.loads(source_receipt_path.read_text())
    if old_receipt.get("status") != "verified" or old_receipt.get("dataset_id") != "jina-multilingual":
        raise ValueError("unexpected source family receipt")
    block = next(x for x in old_receipt["blocks"] if x["block"] == "en-pile")
    rows = int(old_receipt["family_rows"])
    start, stop = int(block["global_start"]), int(block["global_stop"])
    if stop - start != int(block["source_rows_used"]):
        raise ValueError("Pile block source row bounds disagree")
    source = np.load(input_sidecar, mmap_mode="r", allow_pickle=False)
    if source.shape != (rows,) or source.dtype != np.dtype("V16"):
        raise ValueError("input family sidecar shape/dtype mismatch")
    output_sidecar.parent.mkdir(parents=True, exist_ok=True)
    out = np.lib.format.open_memmap(output_sidecar, mode="w+", dtype="V16", shape=(rows,))
    np.copyto(out[:start], source[:start])
    np.copyto(out[stop:], source[stop:])

    pile_receipts = []
    cursor = start
    run_count_after = 0
    changed = 0
    omitted_rows = 0
    diff_hash = hashlib.sha256()
    ordered_stream_hash = hashlib.sha256()
    file_records = []
    try:
        def ordered_file_batches():
            for item in block["parquet_sources"]:
                yield _source_batches(item, batch_rows, ordered_stream_hash, file_records)

        for keys, omitted in labels_and_omissions(ordered_file_batches()):
            right = cursor + len(keys)
            if right > stop:
                raise ValueError("corrected Pile family rows exceed registered block")
            actual_diff = source[cursor:right] != keys
            if not np.array_equal(actual_diff, omitted):
                raise ValueError("source/corrected diff mask does not equal omitted batch prefixes")
            changed += int(actual_diff.sum())
            omitted_rows += int(omitted.sum())
            diff_hash.update(np.flatnonzero(actual_diff).astype("<i8", copy=False).tobytes())
            out[cursor:right] = keys
            cursor = right
        if cursor != stop:
            raise ValueError(f"corrected Pile sidecar covered {cursor-start}/{stop-start} rows")
        # The exact run count is represented by distinct run keys in the output.
        run_count_after = int(np.count_nonzero(out[start+1:stop] != out[start:stop-1]) + 1)
        if run_count_after < 1:
            raise ValueError("empty corrected Pile block")
        if changed != 3468 or omitted_rows != 3468:
            raise ValueError(f"unexpected repair mask cardinality: diff={changed} omitted={omitted_rows}")
        out.flush()
    finally:
        out._mmap.close()

    result = {
        "schema": "jina-multilingual-pile-family-batch-boundary-repair-v1",
        "status": "complete",
        "dataset_id": "jina-multilingual",
        "source_family_receipt": {"path": str(source_receipt_path),
                                   "sha256": sha(source_receipt_path)},
        "source_family_sidecar": {"path": str(input_sidecar), "sha256": sha(input_sidecar),
                                   "dtype": "V16", "shape": [rows]},
        "corrected_family_sidecar": {"path": str(output_sidecar),
                                      "sha256": sha(output_sidecar), "dtype": "V16",
                                      "shape": [rows]},
        "block": {"name": "en-pile", "global_start": start, "global_stop": stop,
                  "rows": stop-start, "family_key": "BLAKE2b-128(en-pile:document-run:<ordinal>)",
                  "document_run_count_after": run_count_after,
                  "rows_changed": changed,
                  "omitted_batch_prefix_rows": omitted_rows,
                  "diff_mask_equals_omitted_prefixes": True,
                  "ordered_changed_local_offsets_sha256": diff_hash.hexdigest()},
        "source_metadata": {"files": file_records,
                            "ordered_chunk_index_stream_sha256": ordered_stream_hash.hexdigest(),
                            "streamed_rows": stop-start,
                            "batch_rows": int(batch_rows),
                            "batch_and_file_boundaries_preserve_run_state": True},
        "preservation": {"prefix_rows": start, "suffix_rows": rows-stop,
                         "outside_pile_bitwise_preserved": True,
                         "outside_pile_sha256_before": hashlib.sha256(source[:start].tobytes() +
                                                                      source[stop:].tobytes()).hexdigest(),
                         "outside_pile_sha256_after": hashlib.sha256(
                             np.load(output_sidecar, mmap_mode="r", allow_pickle=False)[:start].tobytes() +
                             np.load(output_sidecar, mmap_mode="r", allow_pickle=False)[stop:].tobytes()).hexdigest()},
        "checks": {"vectors_opened": False, "scores_or_outcomes_opened": False,
                   "source_row_order_changed": False, "batch_partition_changes_identity": False},
        "repair_code_sha256": sha(Path(__file__).resolve()),
        "seconds": time.monotonic() - started,
    }
    if result["preservation"]["outside_pile_sha256_before"] != result["preservation"]["outside_pile_sha256_after"]:
        raise ValueError("non-Pile rows changed")
    output_receipt.parent.mkdir(parents=True, exist_ok=True)
    tmp = output_receipt.with_suffix(output_receipt.suffix + ".tmp")
    tmp.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    os.replace(tmp, output_receipt)
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source-receipt", type=Path, required=True)
    p.add_argument("--input-sidecar", type=Path, required=True)
    p.add_argument("--output-sidecar", type=Path, required=True)
    p.add_argument("--output-receipt", type=Path, required=True)
    p.add_argument("--batch-rows", type=int, default=65536)
    a = p.parse_args()
    print(json.dumps(repair(a.source_receipt, a.input_sidecar, a.output_sidecar,
                            a.output_receipt, a.batch_rows), indent=2))


if __name__ == "__main__":
    main()
