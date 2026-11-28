"""Union named, source-aligned held-out selectors into auditable row IDs."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import tempfile

import numpy as np


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(8 << 20), b""):
            h.update(block)
    return h.hexdigest()


def collect(spec_path: Path) -> dict:
    spec = json.loads(spec_path.read_text())
    n = int(spec["source_rows"])
    selectors = []
    inputs = []
    for entry in spec["selectors"]:
        path = Path(entry["path"]).resolve()
        a = np.load(path, mmap_mode="r", allow_pickle=False)
        if a.ndim != 1 or a.dtype.kind not in "iu":
            raise ValueError(f"selector must be a one-dimensional integer array: {path}")
        if len(a) and (int(a.min()) < 0 or int(a.max()) >= n):
            raise ValueError(f"selector is outside source row range: {path}")
        selectors.append(np.asarray(a, dtype=np.uint64))
        inputs.append({"name": entry["name"], "purpose": entry["purpose"],
                       "path": str(path), "rows": int(len(a)), "sha256": sha(path),
                       "dtype": str(a.dtype)})
    if not selectors:
        raise ValueError("at least one named selector is required")
    rows = np.unique(np.concatenate(selectors))
    out = Path(spec["output"]).resolve(); out.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=f".{out.name}.", suffix=".tmp", dir=out.parent)
    try:
        with os.fdopen(fd, "wb") as f:
            np.save(f, rows, allow_pickle=False); f.flush(); os.fsync(f.fileno())
        os.replace(tmp, out)
    except BaseException:
        try: os.unlink(tmp)
        except FileNotFoundError: pass
        raise
    result = {"schema": "benchmark-protected-row-union-v1", "status": "verified",
              "dataset_id": spec["dataset_id"], "source_rows": n,
              "protected_rows": int(len(rows)), "protected_rows_path": str(out),
              "protected_rows_dtype": "uint64 source embedding-store row index",
              "protected_rows_sha256": sha(out), "selectors": inputs,
              "selection_rule": "union of explicitly registered prior held-out, validation, reserved, and quality-evaluation source-row selectors; training-only support was not included",
              "test_vectors_opened": False, "test_outcomes_opened": False}
    receipt = Path(spec["receipt"]).resolve(); receipt.parent.mkdir(parents=True, exist_ok=True)
    tmp_receipt = receipt.with_suffix(receipt.suffix + ".tmp")
    tmp_receipt.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    os.replace(tmp_receipt, receipt)
    return result


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--spec", type=Path, required=True)
    a = p.parse_args()
    print(json.dumps(collect(a.spec), indent=2))


if __name__ == "__main__":
    main()
