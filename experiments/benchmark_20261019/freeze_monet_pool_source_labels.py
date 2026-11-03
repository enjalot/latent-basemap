"""Project registered MONET source-collection metadata to pool-local rows."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda: f.read(8 << 20), b""):
            h.update(b)
    return h.hexdigest()


def project(summary_path: Path, source_labels_path: Path, candidate_receipt_path: Path,
            candidate_rows_path: Path, source_row_ids_path: Path, output_dir: Path) -> dict:
    summary_path, source_labels_path = summary_path.resolve(), source_labels_path.resolve()
    candidate_receipt_path, candidate_rows_path = candidate_receipt_path.resolve(), candidate_rows_path.resolve()
    source_row_ids_path, output_dir = source_row_ids_path.resolve(), output_dir.resolve()
    if output_dir.exists():
        raise FileExistsError(output_dir)
    summary, candidate = json.loads(summary_path.read_text()), json.loads(candidate_receipt_path.read_text())
    if summary.get("status") != "complete" or candidate.get("status", "complete") != "complete":
        raise ValueError("MONET source/candidate metadata receipts are incomplete")
    n = int(candidate["candidate_rows"]["rows"])
    if candidate["candidate_rows"]["path"] != str(candidate_rows_path) or \
            sha(candidate_rows_path) != candidate["candidate_rows"]["sha256"]:
        raise ValueError("candidate row sidecar differs from receipt")
    if (summary.get("pool_boundary") != n or summary.get("rows") != len(np.load(source_labels_path, mmap_mode="r"))):
        raise ValueError("MONET full source labels and pool boundary do not match")
    labels_full = np.load(source_labels_path, mmap_mode="r", allow_pickle=False)
    candidate_rows = np.load(candidate_rows_path, mmap_mode="r", allow_pickle=False)
    source_ids = np.load(source_row_ids_path, mmap_mode="r", allow_pickle=False)
    if (labels_full.shape != (int(summary["rows"]),) or labels_full.dtype != np.dtype("uint8") or
            candidate_rows.shape != (n,) or candidate_rows.dtype.kind not in "iu" or
            source_ids.ndim != 1 or len(source_ids) < n or source_ids.dtype.kind not in "iu"):
        raise ValueError("MONET source sidecar shapes/dtypes are invalid")
    # Verify the continuity pool is exactly the first N full source positions
    # in bounded blocks; role selectors are pool-local row indices.
    step = 1_000_000
    for start in range(0, n, step):
        stop = min(n, start + step)
        expected = np.arange(start, stop, dtype=np.int64)
        if (not np.array_equal(np.asarray(candidate_rows[start:stop], dtype=np.int64), expected) or
                not np.array_equal(np.asarray(source_ids[start:stop], dtype=np.int64), expected)):
            raise ValueError(f"MONET pool/full-row mapping differs from identity at {start}:{stop}")
    source_names = summary["source_names"]
    if sorted(np.unique(labels_full[:n]).tolist()) != list(range(len(source_names))):
        raise ValueError("pool source labels contain unknown or missing category codes")
    output_dir.mkdir(parents=True)
    pool_path = output_dir / "pool-source-collection-labels.u8.npy"
    with pool_path.open("xb") as f:
        np.save(f, np.asarray(labels_full[:n]), allow_pickle=False)
    receipt = {
        "schema": "benchmark-monet-pool-source-collection-labels-v1",
        "status": "complete",
        "dataset_id": "monet-clip",
        "pool_boundary": n,
        "label_values": {str(i): str(name) for i, name in enumerate(source_names)},
        "labels": {"path": str(pool_path), "sha256": sha(pool_path),
                   "dtype": "uint8", "shape": [n]},
        "source_metadata": {"summary": {"path": str(summary_path), "sha256": sha(summary_path)},
                            "full_source_labels": {"path": str(source_labels_path),
                                                   "sha256": sha(source_labels_path)},
                            "candidate_rows": {"path": str(candidate_rows_path),
                                               "sha256": sha(candidate_rows_path)},
                            "full_source_row_ids": {"path": str(source_row_ids_path),
                                                    "sha256": sha(source_row_ids_path)},
                            "candidate_receipt": {"path": str(candidate_receipt_path),
                                                  "sha256": sha(candidate_receipt_path)}},
        "mapping_policy": "candidate-pool rows are verified blockwise to be exact full-source positions 0..pool_boundary-1; labels come from the complete source metadata sidecar in that order",
        "checks": {"source_collection_labels_from_registered_metadata": True,
                   "candidate_to_source_identity_verified": True,
                   "source_rows_scanned_in_bounded_blocks": True,
                   "embeddings_opened": False, "test_outcomes_opened": False},
    }
    receipt_path = output_dir / "receipt.json"
    receipt_path.write_text(json.dumps(receipt, sort_keys=True, indent=2) + "\n")
    return receipt


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--summary", type=Path, required=True)
    p.add_argument("--source-labels", type=Path, required=True)
    p.add_argument("--candidate-receipt", type=Path, required=True)
    p.add_argument("--candidate-rows", type=Path, required=True)
    p.add_argument("--source-row-ids", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    a = p.parse_args()
    print(json.dumps(project(a.summary, a.source_labels, a.candidate_receipt,
                             a.candidate_rows, a.source_row_ids, a.output_dir), indent=2))


if __name__ == "__main__":
    main()
