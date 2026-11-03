"""Build hash-bound coordinate/ID inputs for public UMAP score panels.

This only copies already-saved float32 coordinates and role IDs. It does not
read source vectors, truth values, or sealed test role values.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def _sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _resolve(base: Path, value: str | Path) -> Path:
    p = Path(value)
    return p.resolve() if p.is_absolute() else (base / p).resolve()


def build_inputs(*, manifest_path: str | Path, manifest_sha256: str,
                 audit_path: str | Path, audit_sha256: str,
                 fit_receipt_path: str | Path, fit_receipt_sha256: str,
                 fit_review_path: str | Path, fit_review_sha256: str,
                 projection_receipt_path: str | Path,
                 projection_receipt_sha256: str,
                 method: str, training_rows: int,
                 output_dir: str | Path) -> dict:
    manifest_path = Path(manifest_path).resolve()
    audit_path = Path(audit_path).resolve()
    fit_receipt_path = Path(fit_receipt_path).resolve()
    fit_review_path = Path(fit_review_path).resolve()
    projection_receipt_path = Path(projection_receipt_path).resolve()
    output_dir = Path(output_dir).resolve()
    if output_dir.exists():
        raise FileExistsError(f"UMAP score-input output already exists: {output_dir}")
    inputs = {
        "manifest": (manifest_path, manifest_sha256),
        "role_audit": (audit_path, audit_sha256),
        "fit_receipt": (fit_receipt_path, fit_receipt_sha256),
        "fit_review": (fit_review_path, fit_review_sha256),
        "projection_receipt": (projection_receipt_path, projection_receipt_sha256),
    }
    for label, (path, expected) in inputs.items():
        if not path.is_file() or _sha(path) != expected:
            raise ValueError(f"{label} file/SHA binding changed")
    manifest = json.loads(manifest_path.read_text())
    audit = json.loads(audit_path.read_text())
    fit = json.loads(fit_receipt_path.read_text())
    fit_review = json.loads(fit_review_path.read_text())
    projection = json.loads(projection_receipt_path.read_text())
    manifest_id = manifest.get("manifest_id")
    if (manifest.get("dataset_id") != "monet-dino-full"
            or manifest_id != "11dfa12c08d4177c5c75600c45af7eb9b2774c024cae91e35373d0449fc390ca"
            or audit.get("status") != "passed" or audit.get("failures")
            or audit.get("manifest_id") != manifest_id
            or audit.get("manifest_sha256") != manifest_sha256):
        raise ValueError("manifest or independent role audit differs from the registered DINO full roles")
    if (fit_review.get("status") != "passed" or fit_review.get("failures")
            or fit_review.get("schema") != "benchmark-manager-umap-fit-review-v1"
            or fit_review.get("dataset") != manifest["dataset_id"]
            or fit_review.get("method") != method
            or int(fit_review.get("training_size", -1)) != training_rows
            or int(fit_review.get("dimension", -1)) != 2
            or fit_review.get("sealed_test_values_read") is not False
            or fit_review.get("role_audit") != {"path": str(audit_path), "sha256": audit_sha256}
            or fit_review.get("fit_receipt") != {"path": str(fit_receipt_path),
                                                    "sha256": fit_receipt_sha256}):
        raise ValueError("UMAP fit review does not accept this exact public fit and role audit")
    fit_dimension = fit.get("dimension", fit.get("parameters", {}).get("dimension"))
    if (fit.get("status") != "complete" or fit.get("method") != method
            or int(fit.get("training_size", -1)) != training_rows
            or int(fit_dimension if fit_dimension is not None else -1) != 2
            or fit.get("role_manifest_id") != manifest_id
            or fit.get("role_manifest_sha256") != manifest_sha256):
        raise ValueError("UMAP fit receipt does not bind the exact registered model/manifest")
    if (projection.get("status") != "complete" or projection.get("projection_only") is not True
            or projection.get("method") != method
            or int(projection.get("training_size", -1)) != training_rows
            or projection.get("fit_receipt_path") != str(fit_receipt_path)
            or projection.get("fit_receipt_sha256") != fit_receipt_sha256
            or projection.get("role_manifest_id") != manifest_id
            or projection.get("role_manifest_sha256") != manifest_sha256):
        raise ValueError("UMAP projection receipt is not linked to the exact accepted fit")

    def role_input(role: str) -> tuple[Path, Path, np.ndarray]:
        selector_path = _resolve(manifest_path.parent, manifest["role_arrays"][role])
        ids_path = _resolve(manifest_path.parent, manifest["role_id_arrays"][role])
        selectors = np.load(selector_path, mmap_mode="r", allow_pickle=False)
        ids = np.load(ids_path, mmap_mode="r", allow_pickle=False)
        expected_rows = int(manifest["role_sizes"][role])
        if (len(selectors) != expected_rows or len(ids) != expected_rows
                or _sha(selector_path) != manifest["role_array_sha256"][role]
                or _sha(ids_path) != manifest["role_id_sha256"][role]):
            raise ValueError(f"role arrays/IDs differ from manifest for {role}")
        return selector_path, ids_path, ids

    train_coord = Path(fit["coordinates"]["train"]["path"]).resolve()
    projection_paths = {role: Path(record["path"]).resolve()
                        for role, record in projection["projection_roles"].items()}
    role_coords = {"train_512k": train_coord,
                   "dev_queries": projection_paths["dev_queries"],
                   "ref_heldout": projection_paths["ref_heldout"],
                   "proj_1m": projection_paths["projection"]}
    role_map = {"projection": "proj_1m"}
    for role, path in role_coords.items():
        arr = np.load(path, mmap_mode="r", allow_pickle=False)
        if (arr.dtype != np.float32 or arr.ndim != 2 or arr.shape[1] != 2
                or arr.shape[0] != int(manifest["role_sizes"][role])
                or not np.isfinite(arr).all()):
            raise ValueError(f"saved coordinate array is malformed for {role}")
        record = (fit.get("coordinates", {}).get("train") if role == "train_512k"
                  else projection["projection_roles"].get(next(
                      (key for key, value in role_map.items() if value == role), role)))
        if not isinstance(record, dict) or record.get("sha256") != _sha(path):
            raise ValueError(f"saved coordinate receipt does not bind {role}")

    output_dir.mkdir(parents=True)
    query_dir = output_dir / "queries"
    query_dir.mkdir()
    queries = {}
    for query_role in ("dev_queries", "fitted_train_prefix4096"):
        source_role = "train_512k" if query_role.startswith("fitted") else "dev_queries"
        selector_path, ids_path, ids = role_input(source_role)
        coord_path = train_coord if source_role == "train_512k" else role_coords[source_role]
        coordinates = np.load(coord_path, mmap_mode="r", allow_pickle=False)
        count = 4096 if query_role.startswith("fitted") else len(coordinates)
        dest_coords, dest_ids = query_dir / f"{query_role}.coordinates.f32.npy", query_dir / f"{query_role}.ids.i64.npy"
        np.save(dest_coords, np.asarray(coordinates[:count], dtype=np.float32), allow_pickle=False)
        np.save(dest_ids, np.asarray(ids[:count], dtype=np.int64), allow_pickle=False)
        queries[query_role] = {
            "source_role": source_role,
            "prefix_rows": count if query_role.startswith("fitted") else None,
            "coordinates": {"path": str(dest_coords), "sha256": _sha(dest_coords)},
            "ids": {"path": str(dest_ids), "sha256": _sha(dest_ids)},
            "selector": {"path": str(selector_path), "sha256": _sha(selector_path)},
            "source_ids": {"path": str(ids_path), "sha256": _sha(ids_path)},
            "source_coordinates": {"path": str(coord_path), "sha256": _sha(coord_path)},
        }

    panel_roles = {
        "ref-train-512k": ["train_512k"],
        "ref_heldout_1000000": ["ref_heldout"],
        "train_union_proj_3x": ["train_512k", "proj_1m"],
    }
    panels = {}
    for panel, roles in panel_roles.items():
        ref_dir = output_dir / "references" / panel
        ref_dir.mkdir(parents=True)
        coord_parts, id_parts, role_records = [], [], []
        for role in roles:
            selector_path, ids_path, ids = role_input(role)
            coord_path = role_coords[role]
            coord = np.load(coord_path, mmap_mode="r", allow_pickle=False)
            coord_parts.append(np.asarray(coord))
            id_parts.append(np.asarray(ids))
            role_records.append({"role": role,
                                 "coordinates": {"path": str(coord_path), "sha256": _sha(coord_path)},
                                 "selector": {"path": str(selector_path), "sha256": _sha(selector_path)},
                                 "ids": {"path": str(ids_path), "sha256": _sha(ids_path)}})
        ref_coords = np.concatenate(coord_parts, axis=0).astype(np.float32, copy=False)
        ref_ids = np.concatenate(id_parts)
        if len(np.unique(ref_ids)) != len(ref_ids):
            raise ValueError(f"duplicate reference IDs in {panel}")
        coord_out, ids_out = ref_dir / "reference.coordinates.f32.npy", ref_dir / "reference.ids.npy"
        np.save(coord_out, ref_coords, allow_pickle=False)
        np.save(ids_out, ref_ids, allow_pickle=False)
        panels[panel] = {"roles": roles, "rows": len(ref_ids), "inputs": role_records,
                         "coordinates": {"path": str(coord_out), "sha256": _sha(coord_out)},
                         "ids": {"path": str(ids_out), "sha256": _sha(ids_out)}}
    receipt = {
        "schema": "benchmark-umap-public-score-inputs-v1", "status": "complete",
        "dataset_id": manifest["dataset_id"], "method": method,
        "training_rows": training_rows, "dimension": 2,
        "role_manifest": {"path": str(manifest_path), "sha256": manifest_sha256,
                          "manifest_id": manifest_id},
        "role_audit": {"path": str(audit_path), "sha256": audit_sha256},
        "fit_receipt": {"path": str(fit_receipt_path), "sha256": fit_receipt_sha256},
        "fit_review": {"path": str(fit_review_path), "sha256": fit_review_sha256},
        "projection_receipt": {"path": str(projection_receipt_path), "sha256": projection_receipt_sha256},
        "queries": queries, "panels": panels,
        "test_values_opened": False,
    }
    receipt_path = output_dir / "input-derivation-receipt.json"
    receipt_path.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n")
    return receipt


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("manifest", "audit", "fit-receipt", "fit-review", "projection-receipt"):
        parser.add_argument(f"--{name}", required=True)
        parser.add_argument(f"--{name}-sha256", required=True)
    parser.add_argument("--method", required=True)
    parser.add_argument("--training-rows", type=int, required=True)
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()
    build_inputs(
        manifest_path=args.manifest, manifest_sha256=args.manifest_sha256,
        audit_path=args.audit, audit_sha256=args.audit_sha256,
        fit_receipt_path=args.fit_receipt, fit_receipt_sha256=args.fit_receipt_sha256,
        fit_review_path=args.fit_review, fit_review_sha256=args.fit_review_sha256,
        projection_receipt_path=args.projection_receipt,
        projection_receipt_sha256=args.projection_receipt_sha256,
        method=args.method, training_rows=args.training_rows,
        output_dir=args.output_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
