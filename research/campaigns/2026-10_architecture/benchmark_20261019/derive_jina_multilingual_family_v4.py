"""Prepare corrected Jina multilingual family identities without reading vectors.

This additive derivation merges the independently repaired Pile block into the
registered 30M family sidecar, then maps protected global source-row selectors
through that corrected sidecar. It deliberately writes to a fresh directory and
does not allocate benchmark roles.
"""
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


def _load_rows(path: Path, n: int) -> np.ndarray:
    a = np.load(path, mmap_mode="r", allow_pickle=False)
    if a.ndim != 1 or a.dtype.kind not in "iu":
        raise ValueError(f"protected selector must be 1-D integer NPY: {path}")
    rows = np.asarray(a, dtype=np.int64)
    if np.any(rows < 0) or np.any(rows >= n):
        raise ValueError(f"protected selector out of source range: {path}")
    return rows


def merge_family_block(base: np.ndarray, replacement: np.ndarray,
                       start: int, stop: int) -> np.ndarray:
    """Return a copy with one validated replacement block merged."""
    if base.ndim != 1 or replacement.shape != base.shape:
        raise ValueError("family sidecars must have the same one-dimensional shape")
    if base.dtype != np.dtype("V16") or replacement.dtype != np.dtype("V16"):
        raise ValueError("family sidecars must use V16 keys")
    if start < 0 or stop <= start or stop > len(base):
        raise ValueError("replacement block bounds are invalid")
    out = np.array(base, copy=True)
    out[start:stop] = replacement[start:stop]
    return out


def derive(*, base_receipt: Path, base_sidecar: Path,
           repair_receipt: Path, repaired_pile_sidecar: Path,
           protected_selectors: list[Path], output_dir: Path) -> dict:
    for p in (base_receipt, base_sidecar, repair_receipt, repaired_pile_sidecar,
              *protected_selectors):
        if not p.is_file():
            raise FileNotFoundError(p)
    output_dir = output_dir.resolve()
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(exist_ok=False)

    old = json.loads(base_receipt.read_text())
    repair = json.loads(repair_receipt.read_text())
    if old.get("status") != "verified" or old.get("dataset_id") != "jina-multilingual":
        raise ValueError("unexpected base family receipt")
    if repair.get("status") != "complete":
        raise ValueError("Pile family repair is not complete")
    if Path(repair["source_family_sidecar"]["path"]).resolve() != base_sidecar.resolve():
        raise ValueError("repair was not derived from the bound base sidecar")
    if repair["source_family_sidecar"]["sha256"] != sha(base_sidecar):
        raise ValueError("base sidecar digest differs from repair binding")
    if Path(repair["corrected_family_sidecar"]["path"]).resolve() != repaired_pile_sidecar.resolve():
        raise ValueError("wrong corrected Pile sidecar")
    if repair["corrected_family_sidecar"]["sha256"] != sha(repaired_pile_sidecar):
        raise ValueError("corrected Pile sidecar digest mismatch")

    base = np.load(base_sidecar, mmap_mode="r", allow_pickle=False)
    pile = np.load(repaired_pile_sidecar, mmap_mode="r", allow_pickle=False)
    if base.shape != (30_000_000,) or base.dtype != np.dtype("V16"):
        raise ValueError("unexpected registered family sidecar contract")
    start, stop = (int(repair["block"][k]) for k in ("global_start", "global_stop"))
    if pile.shape != (30_000_000,) or pile.dtype != np.dtype("V16"):
        raise ValueError("unexpected repaired family sidecar contract")
    if (int(repair["block"]["rows_changed"]) != 3468 or
            repair["block"]["diff_mask_equals_omitted_prefixes"] is not True):
        raise ValueError("repair receipt does not bind the reviewed exact prefix correction")

    merged_path = output_dir / "family-keys.v16.corrected-v4.npy"
    merged = np.lib.format.open_memmap(merged_path, mode="w+", dtype="V16", shape=base.shape)
    merged[:] = merge_family_block(base, pile, start, stop)
    merged.flush()
    merged._mmap.close()
    del merged
    merged = np.load(merged_path, mmap_mode="r", allow_pickle=False)
    if not np.array_equal(merged[:start], base[:start]) or not np.array_equal(merged[stop:], base[stop:]):
        raise AssertionError("non-Pile identity rows changed")
    if not np.array_equal(merged[start:stop], pile[start:stop]):
        raise AssertionError("merged Pile identity rows differ from repaired sidecar")

    selector_records = []
    protected_family_keys: set[bytes] = set()
    protected_rows: set[int] = set()
    for p in protected_selectors:
        rows = _load_rows(p, len(merged))
        selector_records.append({"path": str(p.resolve()), "sha256": sha(p),
                                 "rows": int(len(rows)),
                                 "unique_rows": int(len(np.unique(rows)))})
        protected_rows.update(map(int, rows))
        protected_family_keys.update(bytes(x) for x in merged[rows])
    key_arr = np.asarray(sorted(protected_family_keys), dtype="V16")
    key_path = output_dir / "historical-protected-family-keys.v16.npy"
    with key_path.open("wb") as f:
        np.save(f, key_arr, allow_pickle=False)

    result = {
        "schema": "jina-multilingual-corrected-family-identity-derivative-v1",
        "status": "prepared_pending_independent_manager_audit",
        "dataset_id": "jina-multilingual",
        "base_family_receipt": {"path": str(base_receipt.resolve()), "sha256": sha(base_receipt)},
        "base_family_sidecar": {"path": str(base_sidecar.resolve()), "sha256": sha(base_sidecar)},
        "pile_repair_receipt": {"path": str(repair_receipt.resolve()), "sha256": sha(repair_receipt)},
        "pile_repair_sidecar": {"path": str(repaired_pile_sidecar.resolve()), "sha256": sha(repaired_pile_sidecar)},
        "corrected_family_sidecar": {"path": str(merged_path), "sha256": sha(merged_path),
                                      "dtype": "V16", "shape": [30_000_000]},
        "pile_block": {"start": start, "stop": stop,
                       "changed_rows": int(repair["block"]["rows_changed"]),
                       "preserved_rows_outside_block": 30_000_000 - (stop - start)},
        "protected_source_rows": {"unique_count": len(protected_rows),
                                  "selectors": selector_records},
        "protected_family_keys": {"path": str(key_path), "sha256": sha(key_path),
                                  "dtype": "V16", "unique_count": len(key_arr),
                                  "derivation": "union of corrected family keys at the registered protected source-row selectors"},
        "checks": {"vectors_opened": False, "sealed_test_embeddings_opened": False,
                   "scores_or_outcomes_opened": False, "role_draw_performed": False,
                   "non_pile_family_rows_preserved_bitwise": True},
    }
    receipt_path = output_dir / "derivation-receipt.json"
    receipt_path.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    result["receipt_path"] = str(receipt_path)
    result["receipt_sha256"] = sha(receipt_path)
    return result


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--base-receipt", type=Path, required=True)
    p.add_argument("--base-sidecar", type=Path, required=True)
    p.add_argument("--repair-receipt", type=Path, required=True)
    p.add_argument("--repaired-pile-sidecar", type=Path, required=True)
    p.add_argument("--protected-selectors-json", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    a = p.parse_args()
    selectors = [Path(x) for x in json.loads(a.protected_selectors_json.read_text())]
    print(json.dumps(derive(base_receipt=a.base_receipt, base_sidecar=a.base_sidecar,
                            repair_receipt=a.repair_receipt,
                            repaired_pile_sidecar=a.repaired_pile_sidecar,
                            protected_selectors=selectors, output_dir=a.output_dir),
                     indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
