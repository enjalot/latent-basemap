"""Add a valid-key tag to registered MONET protected (prefix,value) IDs."""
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
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--receipt", required=True)
    parser.add_argument("--block-rows", type=int, default=1_000_000)
    args = parser.parse_args()
    source = np.load(args.input, mmap_mode="r", allow_pickle=False)
    if source.dtype.names != ("prefix", "value"):
        raise ValueError(f"unexpected protected identity dtype: {source.dtype}")
    if source.dtype["prefix"] != np.dtype("<u2") or source.dtype["value"] != np.dtype("<u8"):
        raise ValueError(f"unexpected protected identity fields: {source.dtype}")
    path = Path(args.output)
    path.parent.mkdir(parents=True, exist_ok=True)
    packed = np.lib.format.open_memmap(path, mode="w+", dtype="V11", shape=source.shape)
    for start in range(0, len(source), args.block_rows):
        stop = min(len(source), start + args.block_rows)
        block = source[start:stop]
        out = packed[start:stop].view(np.uint8).reshape(-1, 11)
        out[:, 0] = 1  # all entries in the registered protected sidecar are valid IDs
        # Structured fields are strided by the full record width. Copy each
        # field before viewing bytes so NumPy does not reject the noncontiguous
        # last axis or accidentally include neighboring fields.
        prefix = np.ascontiguousarray(block["prefix"])
        value = np.ascontiguousarray(block["value"])
        out[:, 1:3] = prefix.view(np.uint8).reshape(-1, 2)
        out[:, 3:11] = value.view(np.uint8).reshape(-1, 8)
    packed.flush()
    del packed
    receipt = {
        "schema": "benchmark-monet-protected-composite-image-keys-v1",
        "source": {"path": args.input, "sha256": sha256(args.input),
                   "rows": int(len(source)), "dtype": str(source.dtype)},
        "output": {"path": str(path), "sha256": sha256(path),
                   "bytes": path.stat().st_size, "rows": int(len(source)), "dtype": "V11"},
        "encoding": "validity tag 1 + exact little-endian uint16 prefix + uint64 image ID; retains composite identity",
        "checks": {"vector_values_read": False, "inference_or_scoring_performed": False,
                   "sealed_role_vectors_extracted_for_evaluation": False, "test_outcomes_read": False},
    }
    Path(args.receipt).write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
