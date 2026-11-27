"""Native-receipt compatibility preflight for density-curve scoring.

This module does not change density truth or map-rank arithmetic. It derives
canonical native-fit metadata only when the original fit, fit specification,
fit binding, role manifest, and independent manager review agree byte-for-byte.
The returned adapter record is provenance for a later score bundle; it is not
itself a manager review or an authorization to score.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

from .density_curve_score import METHOD_DIMENSIONS


def _sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _canonical_sha(value: dict[str, Any]) -> str:
    raw = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def _bound(path: str | Path, expected_sha256: str, label: str) -> tuple[Path, dict[str, Any]]:
    target = Path(path).resolve()
    if not target.is_file() or _sha(target) != expected_sha256:
        raise ValueError(f"{label} path/SHA binding is invalid")
    try:
        value = json.loads(target.read_text())
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"{label} is not a JSON object") from exc
    if not isinstance(value, dict):
        raise ValueError(f"{label} is not a JSON object")
    return target, value


def derive_native_fit_binding(*, fit_receipt_path: str | Path,
                              fit_receipt_sha256: str,
                              fit_review_path: str | Path,
                              fit_review_sha256: str,
                              role_manifest_path: str | Path,
                              role_manifest_sha256: str,
                              role_audit_path: str | Path,
                              role_audit_sha256: str,
                              expected_method: str,
                              expected_training_rows: int,
                              expected_dimension: int = 2) -> dict[str, Any]:
    """Verify a reviewed native fit and derive its method/config metadata.

    Native receipts intentionally omit ``method`` and ``config_path``. The
    manager-reviewed immutable fit spec and adjacent fit_binding.json are the
    authority for those values. Every supplied path is checked against the
    corresponding review entry before any metadata is returned.
    """
    if expected_method not in METHOD_DIMENSIONS:
        raise ValueError("method is not registered for density scoring")
    if METHOD_DIMENSIONS[expected_method] != expected_dimension:
        raise ValueError("requested method and dimension disagree with registration")

    manifest_path, manifest = _bound(role_manifest_path, role_manifest_sha256,
                                     "role manifest")
    audit_path, audit = _bound(role_audit_path, role_audit_sha256, "role audit")
    fit_path, fit = _bound(fit_receipt_path, fit_receipt_sha256, "native fit receipt")
    review_path, review = _bound(fit_review_path, fit_review_sha256, "native fit review")

    if (manifest.get("dataset_id") != "openalex-denseon"
            or not manifest.get("manifest_id")
            or fit.get("schema") != "openalex-native-fit-v1"
            or fit.get("status") != "complete"):
        raise ValueError("native fit is outside the registered OA receipt contract")
    if (review.get("schema") != "benchmark-native-fit-manager-review-v1"
            or review.get("status") != "passed" or review.get("failures") != []
            or review.get("test_queries_opened") is not False):
        raise ValueError("native fit lacks a passed public-only manager review")
    if (review.get("fit_receipt") != {"path": str(fit_path), "sha256": fit_receipt_sha256}
            or review.get("role_audit") != {"path": str(audit_path), "sha256": role_audit_sha256}):
        raise ValueError("manager review does not bind this fit and exact role audit")
    fit_spec_entry = review.get("fit_spec")
    if not isinstance(fit_spec_entry, dict) or not {"path", "sha256"}.issubset(fit_spec_entry):
        raise ValueError("manager review lacks the immutable native fit-spec binding")
    fit_spec_path, fit_spec = _bound(fit_spec_entry["path"], fit_spec_entry["sha256"],
                                     "reviewed native fit spec")

    binding_path = fit_path.parent / "fit_binding.json"
    if not binding_path.is_file():
        raise ValueError("native fit_binding.json is missing beside the fit receipt")
    binding = json.loads(binding_path.read_text())
    binding_sha = _canonical_sha(binding)
    binding_file_sha = _sha(binding_path)
    if (fit.get("binding_sha256") != binding_sha
            or review.get("binding_sha256") != binding_sha):
        raise ValueError("native fit binding digest differs from receipt or manager review")

    expected_manifest = {"path": str(manifest_path), "sha256": role_manifest_sha256,
                         "manifest_id": manifest["manifest_id"]}
    for label, item in (("fit receipt", fit), ("fit specification", fit_spec),
                        ("fit binding", binding)):
        if (item.get("role_manifest_id") != manifest["manifest_id"]
                or item.get("role_manifest_sha256") != role_manifest_sha256):
            raise ValueError(f"{label} does not bind the exact audited role manifest")
        bound_path = item.get("role_manifest_path")
        if bound_path is not None and Path(bound_path).resolve() != manifest_path:
            raise ValueError(f"{label} role-manifest path differs from the audited manifest")
    if (audit.get("status") != "passed" or audit.get("failures") != []
            or audit.get("manifest_id") != manifest["manifest_id"]
            or audit.get("manifest_sha256") != role_manifest_sha256):
        raise ValueError("role audit does not pass for this exact role manifest")
    if (review.get("role_audit") != {"path": str(audit_path), "sha256": role_audit_sha256}
            or fit.get("role_manifest_path") != str(manifest_path)
            or fit_spec.get("role_manifest_path") != str(manifest_path)
            or binding.get("role_manifest_path") != str(manifest_path)):
        raise ValueError("fit lineage role-manifest paths are not canonical")

    rows = int(fit.get("rows", -1))
    dimension = int(fit.get("dimension", -1))
    derived_method = f"N{dimension}"
    if (rows != expected_training_rows or dimension != expected_dimension
            or derived_method != expected_method
            or int(fit_spec.get("dimension", -1)) != expected_dimension
            or fit_spec.get("dataset") != fit.get("dataset")
            or not str(fit_spec.get("dataset", "")).endswith(f"-{expected_method}")
            or review.get("expected_updates") != fit.get("target_updates")
            or not review.get("model_matches_terminal_checkpoint")
            or review.get("saved_model_state_sha256") != fit.get("model_state_sha256")):
        raise ValueError("native fit method, dose, dimension, or accepted model state differs")

    checked = review.get("checked_files")
    if not isinstance(checked, list):
        raise ValueError("native fit review checked-files inventory is malformed")
    checked_by_path = {str(Path(entry["path"]).resolve()): entry.get("sha256")
                       for entry in checked if isinstance(entry, dict) and "path" in entry}
    required_checked = {
        str(manifest_path): role_manifest_sha256,
        str(Path(fit["model_path"]).resolve()): fit["model_sha256"],
        str(Path(fit["checkpoint_path"]).resolve()): fit["checkpoint_sha256"],
    }
    if any(checked_by_path.get(path) != digest for path, digest in required_checked.items()):
        raise ValueError("manager review does not include exact native model/manifest artifacts")
    # The manager receipt proves what it reviewed; also prove those artifacts
    # still have the reviewed bytes at the time this adapter is run.
    if (_sha(Path(fit["model_path"])) != fit["model_sha256"]
            or _sha(Path(fit["checkpoint_path"])) != fit["checkpoint_sha256"]):
        raise ValueError("native model/checkpoint bytes differ from the reviewed fit receipt")
    if (binding.get("rows") != rows or binding.get("dimension") != dimension
            or binding.get("source_vector_store_identity") != fit.get("source_vector_store_identity")):
        raise ValueError("native fit binding metadata differs from terminal fit receipt")

    return {
        "schema": "benchmark-native-density-fit-binding-v1",
        "status": "validated_from_manager_review",
        "dataset_id": manifest["dataset_id"],
        "method": expected_method,
        "training_rows": rows,
        "dimension": dimension,
        "role_manifest": expected_manifest,
        "fit_receipt": {"path": str(fit_path), "sha256": fit_receipt_sha256},
        "fit_review": {"path": str(review_path), "sha256": fit_review_sha256},
        "fit_spec": {"path": str(fit_spec_path), "sha256": fit_spec_entry["sha256"]},
        "fit_binding": {"path": str(binding_path),
                         "sha256": binding_file_sha,
                         "canonical_binding_sha256": binding_sha},
        "model": {"path": str(Path(fit["model_path"]).resolve()),
                  "sha256": fit["model_sha256"],
                  "state_sha256": fit["model_state_sha256"]},
        "checkpoint": {"path": str(Path(fit["checkpoint_path"]).resolve()),
                       "sha256": fit["checkpoint_sha256"]},
        "derived_fields": ["method from N{fit.dimension}, cross-checked against expected method and reviewed dataset suffix",
                           "config_path from exact fit_spec path in the accepted manager review"],
        "numerical_producers_modified": False,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fit-receipt", required=True)
    parser.add_argument("--fit-review", required=True)
    parser.add_argument("--role-manifest", required=True)
    parser.add_argument("--role-audit", required=True)
    parser.add_argument("--method", required=True)
    parser.add_argument("--training-rows", type=int, required=True)
    parser.add_argument("--dimension", type=int, default=2)
    parser.add_argument("--out")
    args = parser.parse_args()
    result = derive_native_fit_binding(
        fit_receipt_path=args.fit_receipt, fit_receipt_sha256=_sha(Path(args.fit_receipt)),
        fit_review_path=args.fit_review, fit_review_sha256=_sha(Path(args.fit_review)),
        role_manifest_path=args.role_manifest, role_manifest_sha256=_sha(Path(args.role_manifest)),
        role_audit_path=args.role_audit, role_audit_sha256=_sha(Path(args.role_audit)),
        expected_method=args.method, expected_training_rows=args.training_rows,
        expected_dimension=args.dimension)
    output = json.dumps(result, indent=2, sort_keys=True) + "\n"
    if args.out:
        path = Path(args.out)
        if path.exists():
            raise FileExistsError(f"refusing to overwrite density fit preflight output: {path}")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(output)
    else:
        print(output, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
