"""Extract current-source row selectors for the registered sealed Jina panel.

This reads only the sealed panel's index arrays and manifests. It never opens
reference/query embeddings, truth arrays, scores, or test outcomes.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(8 << 20), b""):
            h.update(block)
    return h.hexdigest()


def extract(*, panel_dir: Path, vector_manifest: Path, output_rows: Path,
            receipt_path: Path) -> dict:
    panel_dir, vector_manifest = panel_dir.resolve(), vector_manifest.resolve()
    pm = json.loads((panel_dir / "manifest.json").read_text())
    vm = json.loads(vector_manifest.read_text())
    blocks = vm.get("blocks")
    if not isinstance(blocks, list) or len(blocks) != 23:
        raise ValueError("registered source manifest must contain its ordered 23 blocks")
    rows = sum(int(b["rows"]) for b in blocks)
    if int(vm.get("expected_rows", -1)) != rows or rows != 30_000_000:
        raise ValueError("registered source block counts do not cover the 30M universe")
    if pm.get("schema") != "eval-common-multilingual-sealed-2026-09-09":
        raise ValueError("unexpected sealed panel manifest")
    if pm.get("global_index") != "row position in the BLOCKS-order concatenation of jina30m-multilingual-v1 (EN then 20 langs)":
        raise ValueError("panel global-index convention does not match the registered source order")
    if int(pm.get("reference", {}).get("total", -1)) != 249_987 or int(pm.get("val", {}).get("total", -1)) != 27_600:
        raise ValueError("sealed panel row counts differ from registered role sizes")
    index_paths = {"ref": panel_dir / "ref_idx.npy", "val": panel_dir / "val_idx.npy"}
    loaded, records = [], []
    for name, path in index_paths.items():
        arr = np.load(path, mmap_mode="r", allow_pickle=False)
        panel_key = "reference" if name == "ref" else "val"
        if arr.ndim != 1 or len(arr) != int(pm[panel_key].get("total", -1)):
            raise ValueError(f"{name} index array shape disagrees with panel manifest")
        if arr.dtype.kind not in "iu" or (len(arr) and (int(arr.min()) < 0 or int(arr.max()) >= rows)):
            raise ValueError(f"{name} source index array out of bounds")
        loaded.append(np.asarray(arr, dtype=np.int64))
        records.append({"path": str(path), "sha256": sha(path), "rows": len(arr), "dtype": str(arr.dtype)})
    merged = np.concatenate(loaded)
    union = np.unique(merged)
    if len(union) != len(merged):
        raise ValueError("reference and validation source indices overlap or contain duplicates")
    output_rows.parent.mkdir(parents=True, exist_ok=True)
    tmp = output_rows.with_suffix(output_rows.suffix + ".tmp")
    with tmp.open("wb") as f:
        np.save(f, union, allow_pickle=False)
    os.replace(tmp, output_rows)
    receipt = {
        "schema": "jina-multilingual-prior-protected-source-indices-v1",
        "status": "verified",
        "dataset_id": "jina-multilingual",
        "source_row_semantics": "global row positions in the registered 23-block vector-store order; positional IDs are stable within the bound vector manifest",
        "source_vector_manifest": {"path": str(vector_manifest), "sha256": sha(vector_manifest),
                                   "rows": rows, "blocks": [{"name": b["name"], "rows": int(b["rows"])} for b in blocks]},
        "sealed_panel_manifest": {"path": str(panel_dir / "manifest.json"), "sha256": sha(panel_dir / "manifest.json"),
                                  "schema": pm["schema"]},
        "role_index_files": records,
        "protected_union": {"path": str(output_rows.resolve()), "sha256": sha(output_rows),
                            "rows": len(union), "dtype": "<i8"},
        "checks": {"panel_indices_only": True, "embedding_or_truth_arrays_opened": False,
                   "scores_or_test_outcomes_read": False, "duplicate_or_overlapping_roles": False},
    }
    receipt_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = receipt_path.with_suffix(receipt_path.suffix + ".tmp")
    tmp.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n")
    os.replace(tmp, receipt_path)
    return receipt


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--panel-dir", type=Path, required=True)
    ap.add_argument("--vector-manifest", type=Path, required=True)
    ap.add_argument("--output-rows", type=Path, required=True)
    ap.add_argument("--receipt", type=Path, required=True)
    a = ap.parse_args()
    print(json.dumps(extract(panel_dir=a.panel_dir, vector_manifest=a.vector_manifest,
        output_rows=a.output_rows, receipt_path=a.receipt), indent=2))


if __name__ == "__main__":
    main()
