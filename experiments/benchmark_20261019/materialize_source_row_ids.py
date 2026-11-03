"""Materialize uint64 global row IDs for stores whose source order is identity."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", type=int, required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--receipt", required=True)
    parser.add_argument("--block-rows", type=int, default=1_000_000)
    parser.add_argument("--dtype", choices=["uint32", "uint64"], default="uint64")
    args = parser.parse_args()
    path = Path(args.output)
    path.parent.mkdir(parents=True, exist_ok=True)
    dtype = np.dtype(args.dtype)
    if args.rows > np.iinfo(dtype).max:
        raise ValueError(f"{args.rows} rows do not fit {dtype}")
    values = np.lib.format.open_memmap(path, mode="w+", dtype=dtype,
                                       shape=(args.rows,))
    for start in range(0, args.rows, args.block_rows):
        stop = min(args.rows, start + args.block_rows)
        values[start:stop] = np.arange(start, stop, dtype=dtype)
    values.flush()
    del values
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            digest.update(block)
    receipt = {
        "schema": "benchmark-global-source-row-ids-v1",
        "rows": args.rows,
        "dtype": args.dtype,
        "semantics": "ordered global row index in the exact vector source manifest concatenation",
        "path": str(path),
        "bytes": path.stat().st_size,
        "sha256": digest.hexdigest(),
    }
    Path(args.receipt).write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
