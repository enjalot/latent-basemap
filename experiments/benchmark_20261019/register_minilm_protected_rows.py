"""Register prior held-out and invalid-value source rows as exclusions."""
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
    parser.add_argument("--prior", required=True)
    parser.add_argument("--invalid", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--receipt", required=True)
    args = parser.parse_args()
    prior = np.load(args.prior, mmap_mode="r", allow_pickle=False).astype(np.int64)
    invalid = np.fromfile(args.invalid, dtype="<u8").astype(np.int64)
    combined = np.unique(np.concatenate((prior, invalid)))
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("wb") as stream:
        np.save(stream, combined, allow_pickle=False)
    receipt = {
        "schema": "benchmark-minilm-registered-protected-source-rows-v1",
        "dataset_id": "minilm-mix",
        "protected_rows": {"path": str(output), "dtype": "int64", "rows": len(combined),
                            "bytes": output.stat().st_size, "sha256": sha256_file(output)},
        "prior_heldout": {"path": args.prior, "sha256": sha256_file(args.prior),
                           "rows": len(prior), "role": "prior validation/test IDs"},
        "invalid_vector_rows": {"path": args.invalid, "sha256": sha256_file(args.invalid),
                                 "rows": len(invalid), "role": "finite/nonzero data-integrity quarantine"},
        "overlap_rows": int(len(prior) + len(invalid) - len(combined)),
        "checks": {"vector_values_opened": False, "sealed_outcomes_read": False},
    }
    Path(args.receipt).write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
