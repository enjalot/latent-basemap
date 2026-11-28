"""Union historical row-derived Jina keys with shared FineWeb/RPJ keys."""
from __future__ import annotations
import argparse, hashlib, json
from pathlib import Path
import numpy as np


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda: f.read(8 << 20), b""):
            h.update(b)
    return h.hexdigest()


def merge(row_keys: Path, row_receipt: Path, shared_keys: Path,
          output: Path, receipt_path: Path) -> dict:
    for p in (row_keys, row_receipt, shared_keys):
        if not p.is_file():
            raise FileNotFoundError(p)
    if output.exists() or receipt_path.exists():
        raise FileExistsError("protected-key outputs must be fresh")
    bound = json.loads(row_receipt.read_text())
    if bound.get("status") != "prepared_pending_independent_manager_audit":
        raise ValueError("corrected Jina family derivation is not ready")
    if bound["protected_family_keys"]["sha256"] != sha(row_keys):
        raise ValueError("row-derived family keys do not match derivation receipt")
    a = np.load(row_keys, mmap_mode="r", allow_pickle=False)
    b = np.load(shared_keys, mmap_mode="r", allow_pickle=False)
    if a.ndim != 1 or b.ndim != 1 or a.dtype != np.dtype("V16") or b.dtype != np.dtype("V16"):
        raise ValueError("family key arrays must be one-dimensional V16")
    # Keys use the same Jina family namespace and exact BLAKE2b-128 encoding.
    merged = np.unique(np.concatenate((a, b)))
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("xb") as f:
        np.save(f, merged, allow_pickle=False)
    result = {
        "schema": "jina-multilingual-protected-family-key-union-v1",
        "status": "prepared_pending_independent_manager_audit",
        "encoding": "BLAKE2b-128 V16 Jina family key; missing all-zero keys excluded",
        "row_derived_keys": {"path": str(row_keys.resolve()), "sha256": sha(row_keys),
                             "count": int(len(a))},
        "row_derivation_receipt": {"path": str(row_receipt.resolve()), "sha256": sha(row_receipt)},
        "shared_fineweb_rpj_keys": {"path": str(shared_keys.resolve()), "sha256": sha(shared_keys),
                                    "count": int(len(b))},
        "merged_keys": {"path": str(output.resolve()), "sha256": sha(output),
                        "count": int(len(merged))},
        "checks": {"vectors_opened": False, "outcomes_opened": False,
                   "test_embeddings_opened": False, "role_draw_performed": False},
    }
    receipt_path.parent.mkdir(parents=True, exist_ok=True)
    receipt_path.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    result["receipt_path"] = str(receipt_path.resolve())
    result["receipt_sha256"] = sha(receipt_path)
    return result


def main() -> None:
    p = argparse.ArgumentParser()
    for name in ("row-keys", "row-receipt", "shared-keys", "output", "receipt"):
        p.add_argument(f"--{name}", type=Path, required=True)
    a = p.parse_args()
    print(json.dumps(merge(a.row_keys, a.row_receipt, a.shared_keys, a.output, a.receipt),
                     indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
