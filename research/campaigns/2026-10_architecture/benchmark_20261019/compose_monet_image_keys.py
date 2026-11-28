"""Pack MONET image identity as a validity-tagged exact (prefix,value) key."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            h.update(block)
    return h.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prefix", required=True)
    parser.add_argument("--value", required=True)
    parser.add_argument("--valid", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--receipt", required=True)
    parser.add_argument("--block-rows", type=int, default=1_000_000)
    args = parser.parse_args()
    prefix = np.load(args.prefix, mmap_mode="r", allow_pickle=False)
    value = np.load(args.value, mmap_mode="r", allow_pickle=False)
    valid = np.load(args.valid, mmap_mode="r", allow_pickle=False)
    if prefix.shape != value.shape or prefix.shape != valid.shape or prefix.ndim != 1:
        raise ValueError("MONET image identity columns are not row aligned")
    if prefix.dtype != np.dtype("<u2") or value.dtype != np.dtype("<u8"):
        raise ValueError(f"unexpected identity column dtypes: {prefix.dtype}, {value.dtype}")
    path = Path(args.output)
    path.parent.mkdir(parents=True, exist_ok=True)
    packed = np.lib.format.open_memmap(path, mode="w+", dtype="V11", shape=prefix.shape)
    valid_count = zero_identity_count = 0
    for start in range(0, len(prefix), args.block_rows):
        stop = min(len(prefix), start + args.block_rows)
        out = packed[start:stop].view(np.uint8).reshape(-1, 11)
        mask = np.asarray(valid[start:stop], dtype=np.bool_)
        valid_count += int(np.count_nonzero(mask))
        zero_identity_count += int(np.count_nonzero(mask & (prefix[start:stop] == 0) &
                                                     (value[start:stop] == 0)))
        out[:] = 0
        out[mask, 0] = 1  # nonzero validity tag; preserves valid (prefix,value)==(0,0)
        out[mask, 1:3] = np.asarray(prefix[start:stop]).view(np.uint8).reshape(-1, 2)[mask]
        out[mask, 3:11] = np.asarray(value[start:stop]).view(np.uint8).reshape(-1, 8)[mask]
    packed.flush()
    del packed
    receipt = {
        "schema": "benchmark-monet-composite-image-identity-v1",
        "rows": int(len(prefix)),
        "dtype": "V11",
        "encoding": "validity byte (0 missing, 1 valid), exact uint16 prefix bytes, exact uint64 value bytes; no prefix-only grouping",
        "valid_rows": valid_count,
        "invalid_rows": int(len(valid) - valid_count),
        "valid_zero_prefix_value_rows": zero_identity_count,
        "input_bindings": [
            {"path": args.prefix, "sha256": sha256_file(args.prefix)},
            {"path": args.value, "sha256": sha256_file(args.value)},
            {"path": args.valid, "sha256": sha256_file(args.valid)},
        ],
        "output": {"path": str(path), "bytes": path.stat().st_size,
                   "sha256": sha256_file(path)},
        "checks": {"vector_values_read": False, "sealed_role_vectors_extracted_for_evaluation": False,
                   "inference_or_scoring_performed": False, "test_outcomes_read": False},
    }
    Path(args.receipt).write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
