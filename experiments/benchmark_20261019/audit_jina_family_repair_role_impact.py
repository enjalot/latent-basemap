"""Bind the Jina family-key repair to the existing role selector artifacts."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(8 << 20), b""):
            h.update(block)
    return h.hexdigest()


def audit(manifest_path: Path, old_family_path: Path, new_family_path: Path,
          repair_receipt_path: Path, output_path: Path) -> dict:
    manifest_path = manifest_path.resolve()
    old_family_path, new_family_path = old_family_path.resolve(), new_family_path.resolve()
    repair_receipt_path, output_path = repair_receipt_path.resolve(), output_path.resolve()
    if output_path.exists():
        raise FileExistsError(output_path)
    manifest = json.loads(manifest_path.read_text())
    repair = json.loads(repair_receipt_path.read_text())
    old = np.load(old_family_path, mmap_mode="r", allow_pickle=False)
    new = np.load(new_family_path, mmap_mode="r", allow_pickle=False)
    if old.shape != new.shape or old.dtype != np.dtype("V16") or new.dtype != np.dtype("V16"):
        raise ValueError("family sidecar shape or dtype mismatch")
    changed_rows = np.flatnonzero(old != new).astype(np.int64, copy=False)
    expected_count = int(repair["block"]["rows_changed"])
    if len(changed_rows) != expected_count or len(changed_rows) != 3468:
        raise ValueError("actual changed-row set disagrees with repair receipt")
    if np.any(changed_rows < 10_000_000) or np.any(changed_rows >= 15_000_000):
        raise ValueError("family-key repair changed rows outside the Pile block")

    roles = {}
    role_manifest_root = manifest_path.parent
    source_ids_path = Path(manifest["source"]["row_id_path"])
    source_ids = np.load(source_ids_path, mmap_mode="r", allow_pickle=False)
    for role, rel_path in sorted(manifest["role_arrays"].items()):
        rows_path = Path(rel_path)
        if not rows_path.is_absolute():
            rows_path = role_manifest_root / rows_path
        rows_path = rows_path.resolve()
        rows = np.load(rows_path, mmap_mode="r", allow_pickle=False)
        id_path = Path(manifest["role_id_arrays"][role])
        if not id_path.is_absolute():
            id_path = role_manifest_root / id_path
        id_path = id_path.resolve()
        ids = np.load(id_path, mmap_mode="r", allow_pickle=False)
        if len(rows) != len(ids) or not np.array_equal(ids, source_ids[rows]):
            raise ValueError(f"role stable IDs do not join source rows: {role}")
        selected_diff = np.isin(rows, changed_rows, assume_unique=True)
        old_labels = old[rows]
        new_labels = new[rows]
        roles[role] = {
            "rows": int(len(rows)),
            "ordered_source_rows": {"path": str(rows_path), "sha256": sha(rows_path)},
            "ordered_stable_ids": {"path": str(id_path), "sha256": sha(id_path)},
            "selected_rows_with_repaired_family_key": int(selected_diff.sum()),
            "ordered_rows_with_repaired_key_sha256": hashlib.sha256(
                np.asarray(rows[selected_diff], dtype="<i8").tobytes()).hexdigest(),
            "unique_family_keys_before": int(len(np.unique(old_labels))),
            "unique_family_keys_after": int(len(np.unique(new_labels))),
        }

    result = {
        "schema": "jina-multilingual-family-repair-role-impact-v1",
        "status": "complete",
        "role_manifest": {"path": str(manifest_path), "sha256": sha(manifest_path),
                           "manifest_id": manifest["manifest_id"]},
        "repair_receipt": {"path": str(repair_receipt_path), "sha256": sha(repair_receipt_path)},
        "old_family_sidecar": {"path": str(old_family_path), "sha256": sha(old_family_path)},
        "corrected_family_sidecar": {"path": str(new_family_path), "sha256": sha(new_family_path)},
        "source_row_ids": {"path": str(source_ids_path), "sha256": sha(source_ids_path)},
        "actual_changed_source_rows": int(len(changed_rows)),
        "actual_changed_source_rows_sha256": hashlib.sha256(
            changed_rows.astype("<i8", copy=False).tobytes()).hexdigest(),
        "changed_rows_global_bounds": [int(changed_rows[0]), int(changed_rows[-1])],
        "roles": roles,
        "checks": {"vectors_opened": False, "scores_or_outcomes_opened": False,
                   "role_selector_arrays_modified": False,
                   "ordered_role_ids_join_exactly": True,
                   "actual_sidecar_diff_count_matches_repair_receipt": True},
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--old-family", type=Path, required=True)
    p.add_argument("--new-family", type=Path, required=True)
    p.add_argument("--repair-receipt", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    print(json.dumps(audit(a.manifest, a.old_family, a.new_family,
                           a.repair_receipt, a.output), indent=2))


if __name__ == "__main__":
    main()
