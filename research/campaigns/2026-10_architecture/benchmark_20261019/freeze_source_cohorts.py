"""Freeze outcome-blind dev/test cohorts from registered source metadata.

The adapter consumes only role selectors/IDs and source label metadata. It does
not open vector stores, model outputs, scores, or test outcomes.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np


MINIMUM = 30


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(8 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _json_binding(path: Path) -> dict:
    path = path.resolve()
    return {"path": str(path), "sha256": sha(path)}


def _labels_for_rows(spec: dict, rows: np.ndarray, root: Path) -> tuple[np.ndarray, dict]:
    source = spec["source"]
    kind = source["kind"]
    if kind == "constant":
        label = str(source["label"])
        labels = np.full(len(rows), label, dtype="U128")
        binding = {"kind": kind, "label": label,
                   "source_evidence": [_json_binding(Path(p)) for p in source["evidence_paths"]]}
    elif kind == "blocks":
        receipt_path = Path(source["receipt_path"]).resolve()
        receipt = json.loads(receipt_path.read_text())
        blocks = receipt[source.get("block_list_key", "blocks")]
        total_rows = int(source.get("total_rows", receipt.get("family_rows", -1)))
        if total_rows <= 0:
            raise ValueError("block source requires a positive total_rows")
        labels = np.full(len(rows), "__missing__", dtype="U128")
        covered = np.zeros(len(rows), dtype=np.bool_)
        normalized = []
        for b in blocks:
            start = int(b["global_start"]); stop = int(b["global_stop"])
            name = str(b.get(source.get("block_label_key", "block"), ""))
            if not name or start < 0 or stop <= start or stop > total_rows:
                raise ValueError(f"invalid source block record: {b}")
            take = (rows >= start) & (rows < stop)
            if np.any(covered & take):
                raise ValueError("source block ranges overlap")
            labels[take] = name
            covered |= take
            normalized.append({"label": name, "global_start": start,
                               "global_stop": stop, "rows": stop-start})
        if not bool(covered.all()):
            raise ValueError("some selected role rows lack a source block label")
        labels[rows >= total_rows] = "__out_of_source__"
        if np.any(rows >= total_rows):
            raise ValueError("role selector exceeds block source universe")
        binding = {"kind": kind, "receipt": _json_binding(receipt_path),
                   "total_rows": total_rows, "ordered_blocks": normalized}
    elif kind == "label_array":
        label_path = Path(source["path"]).resolve()
        actual_sha = sha(label_path)
        if actual_sha != source["sha256"]:
            raise ValueError("source label array SHA-256 mismatch")
        raw = np.load(label_path, mmap_mode="r", allow_pickle=False)
        if raw.ndim != 1:
            raise ValueError("source labels must be one-dimensional")
        if len(rows) and (int(rows.min()) < 0 or int(rows.max()) >= len(raw)):
            raise ValueError("role source row exceeds label array")
        mapping = {str(k): str(v) for k, v in source["label_values"].items()}
        labels = np.empty(len(rows), dtype="U128")
        selected = np.asarray(raw[rows])
        for value in np.unique(selected):
            key = str(int(value)) if np.issubdtype(selected.dtype, np.integer) else str(value)
            if key not in mapping:
                raise ValueError(f"unmapped source label value: {key}")
            labels[selected == value] = mapping[key]
        binding = {"kind": kind, "label_array": {"path": str(label_path),
                                                   "sha256": actual_sha,
                                                   "dtype": str(raw.dtype),
                                                   "shape": list(raw.shape)},
                   "label_values": mapping,
                   "source_evidence": [_json_binding(Path(p)) for p in source["evidence_paths"]]}
    else:
        raise ValueError(f"unsupported source kind: {kind}")
    return labels, binding


def freeze(spec_path: Path) -> dict:
    spec_path = spec_path.resolve()
    spec = json.loads(spec_path.read_text())
    manifest_path = Path(spec["role_manifest_path"]).resolve()
    manifest = json.loads(manifest_path.read_text())
    if manifest.get("dataset_id") != spec["dataset_id"]:
        raise ValueError("dataset ID mismatch between cohort spec and role manifest")
    if spec.get("roles") != ["dev_queries", "test_queries"]:
        raise ValueError("only the registered dev and test query roles can be frozen")
    out = Path(spec["output_dir"]).resolve()
    out.mkdir(parents=True, exist_ok=False)
    roles_root = manifest_path.parent
    manifest_sha = sha(manifest_path)
    role_records = {}
    for role in spec["roles"]:
        row_path = Path(manifest["role_arrays"][role])
        if not row_path.is_absolute():
            row_path = roles_root / row_path
        row_path = row_path.resolve()
        id_path = Path(manifest["role_id_arrays"][role])
        if not id_path.is_absolute():
            id_path = roles_root / id_path
        id_path = id_path.resolve()
        expected_rows_sha = manifest.get("role_array_sha256", {}).get(role)
        expected_ids_sha = manifest.get("role_id_sha256", {}).get(role)
        if expected_rows_sha and sha(row_path) != expected_rows_sha:
            raise ValueError(f"role selector SHA mismatch: {role}")
        if expected_ids_sha and sha(id_path) != expected_ids_sha:
            raise ValueError(f"stable ID SHA mismatch: {role}")
        rows = np.load(row_path, mmap_mode="r", allow_pickle=False)
        ids = np.load(id_path, mmap_mode="r", allow_pickle=False)
        if rows.ndim != 1 or ids.ndim != 1 or len(rows) != len(ids):
            raise ValueError(f"role selector and ordered IDs disagree: {role}")
        selected = np.asarray(rows, dtype=np.int64)
        dimensions = {}
        for dimension, dimension_spec in sorted(spec["dimensions"].items()):
            labels, binding = _labels_for_rows(dimension_spec, selected, roles_root)
            if len(labels) != len(ids):
                raise ValueError("cohort label count does not match query IDs")
            path = out / f"{role}.{dimension}.raw.u128.npy"
            np.save(path, labels, allow_pickle=False)
            counts = {str(k): int(v) for k, v in zip(*np.unique(labels, return_counts=True))}
            dimension_minimum = int(dimension_spec.get("minimum_queries", MINIMUM))
            dimensions[dimension] = {
                "labels": {"path": str(path), "sha256": sha(path),
                           "dtype": str(labels.dtype), "shape": list(labels.shape)},
                "raw_counts": counts,
                "unsupported_below_minimum": sorted(k for k, v in counts.items()
                                                       if v < dimension_minimum),
                "minimum_queries": dimension_minimum,
                "source_metadata": binding,
                "missing_label": dimension_spec.get("missing_label", "__missing__"),
                "unsupported_cohorts_are_missing": True,
            }
        role_records[role] = {
            "query_count": int(len(ids)),
            "ordered_source_rows": {"path": str(row_path), "sha256": sha(row_path)},
            "ordered_stable_ids": {"path": str(id_path), "sha256": sha(id_path)},
            "dimensions": dimensions,
        }
    result = {
        "schema": "benchmark-source-reporting-cohorts-v1",
        "status": "complete",
        "dataset_id": spec["dataset_id"],
        "role_manifest": {"path": str(manifest_path), "sha256": manifest_sha,
                           "manifest_id": manifest["manifest_id"]},
        "cohort_spec": _json_binding(spec_path),
        "membership_policy": "fixed from source metadata before candidate scores; dev/test query rows only",
        "minimum_queries": MINIMUM,
        "roles": role_records,
        "checks": {"dev_and_test_query_roles_only": True,
                   "embedding_values_opened": False, "model_outputs_opened": False,
                   "scores_or_outcomes_opened": False,
                   "query_order_matches_role_manifest": True},
        "extractor_code_sha256": sha(Path(__file__).resolve()),
    }
    receipt_path = out / "cohort-receipt.json"
    receipt_path.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--spec", type=Path, required=True)
    a = p.parse_args()
    print(json.dumps(freeze(a.spec), indent=2))


if __name__ == "__main__":
    main()
