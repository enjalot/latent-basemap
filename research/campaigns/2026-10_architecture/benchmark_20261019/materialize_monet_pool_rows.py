"""Materialize a compact selector for MONET's established 19,344,847-row pool."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def sha256(path: str | Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            h.update(block)
    return h.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-row-ids", required=True)
    parser.add_argument("--pool-rows", type=int, default=19_344_847)
    parser.add_argument("--output", required=True)
    parser.add_argument("--receipt", required=True)
    args = parser.parse_args()
    source = np.load(args.source_row_ids, mmap_mode="r", allow_pickle=False)
    if source.ndim != 1 or len(source) < args.pool_rows:
        raise ValueError("stable source-row IDs do not cover the registered pool")
    if not np.array_equal(source[:args.pool_rows], np.arange(args.pool_rows, dtype=source.dtype)):
        raise ValueError("registered pool is not the ordered source-row prefix")
    path = Path(args.output)
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = np.lib.format.open_memmap(path, mode="w+", dtype="<i8", shape=(args.pool_rows,))
    rows[:] = np.arange(args.pool_rows, dtype=np.int64)
    rows.flush()
    del rows
    Path(args.receipt).write_text(json.dumps({
        "schema": "benchmark-monet-pool-candidate-rows-v1",
        "dataset_id": "monet-clip",
        "candidate_policy": "retain the existing first 19,344,847-row pool for continuity",
        "source_row_ids": {"path": args.source_row_ids, "sha256": sha256(args.source_row_ids),
                           "rows": int(len(source)), "dtype": str(source.dtype)},
        "candidate_rows": {"path": str(path), "sha256": sha256(path),
                           "rows": args.pool_rows, "dtype": "int64"},
        "checks": {"vector_values_read": False, "inference_or_scoring_performed": False,
                   "test_outcomes_read": False},
    }, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
