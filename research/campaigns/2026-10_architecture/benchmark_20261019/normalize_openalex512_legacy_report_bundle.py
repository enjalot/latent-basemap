"""Bind the passed OA512 score-bundle review and exact legacy fit aliases.

This metadata-only adapter leaves score arrays and the frozen report adapter
unchanged. It accepts a legacy fit_complete_receipt field only when its exact
bytes match the fit artifact in the accepted fit-review receipt.
"""
from __future__ import annotations

import argparse
import copy
import datetime as dt
import hashlib
import json
from pathlib import Path


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(8 << 20), b""):
            h.update(block)
    return h.hexdigest()


def record(path: Path) -> dict:
    path = Path(path).resolve()
    if not path.is_file():
        raise FileNotFoundError(path)
    return {"path": str(path), "sha256": sha256(path), "bytes": path.stat().st_size}


def resolve(root: Path, value: str | Path) -> Path:
    path = Path(value)
    return (path if path.is_absolute() else root / path).resolve()


def accepted_fit_binding(root: Path, user: dict, panel: dict, summary_path: Path) -> dict:
    """Require exact bytes between summary-selected and accepted fit artifact."""
    if user.get("fit_receipt") is not None:
        path_field, sha_field = "fit_receipt", "fit_receipt_sha256"
    elif user.get("fit_complete_receipt") is not None:
        path_field, sha_field = "fit_complete_receipt", "fit_complete_receipt_sha256"
    else:
        raise ValueError(f"summary lacks bound fit receipt: {summary_path}")
    fit_path = resolve(root, user[path_field])
    fit_sha = user.get(sha_field)
    if not fit_sha or not fit_path.is_file() or sha256(fit_path) != fit_sha:
        raise ValueError(f"summary-selected fit receipt bytes mismatch: {summary_path}")

    fit_review_rec = panel.get("fit_review", {})
    fit_review_path = resolve(root, fit_review_rec.get("path", ""))
    if (not fit_review_path.is_file()
            or sha256(fit_review_path) != fit_review_rec.get("sha256")
            or fit_review_rec.get("sha256") != user.get("fit_review_sha256")):
        raise ValueError(f"accepted fit review bytes mismatch: {summary_path}")
    fit_review = json.loads(fit_review_path.read_text())
    accepted = fit_review.get("fit_receipt", {})
    accepted_path = resolve(root, accepted.get("path", ""))
    accepted_sha = accepted.get("sha256")
    if (fit_review.get("status") != "passed" or fit_review.get("failures")
            or not accepted_sha or not accepted_path.is_file()
            or sha256(accepted_path) != accepted_sha
            or accepted_sha != fit_sha
            or panel.get("fit_receipt", {}).get("sha256") != fit_sha
            or panel.get("fit_alias_sha256_equivalent") is not True):
        raise ValueError(f"fit receipt lacks exact accepted fit-review byte proof: {summary_path}")
    if (path_field == "fit_receipt"
            and resolve(root, panel["fit_receipt"]["path"]) != fit_path):
        raise ValueError("present primary fit receipt path was replaced by an alias")
    if (path_field == "fit_complete_receipt"
            and panel.get("legacy_fit_metadata_fields", {}).get("path_field") != path_field):
        raise ValueError("legacy fit-completion path field differs from staged proof")
    return {
        "path_field": path_field,
        "path": fit_path,
        "sha256": fit_sha,
        "fit_review_path": fit_review_path,
        "fit_review_sha256": fit_review_rec["sha256"],
        "accepted_path": accepted_path,
        "accepted_sha256": accepted_sha,
    }


def normalize_bundle(bundle_path: Path, review_path: Path, output_path: Path) -> dict:
    bundle_path, review_path, output_path = map(Path, (bundle_path, review_path, output_path))
    if output_path.exists():
        raise FileExistsError(f"refusing to overwrite report bundle: {output_path}")
    bundle = json.loads(bundle_path.read_text())
    if bundle.get("schema") != "benchmark-method-comparison-input-bundle-v1":
        raise ValueError("unsupported source input-bundle schema")
    root = Path(bundle["campaign_root"]).resolve()
    review = json.loads(review_path.read_text())
    if (review.get("schema") != "benchmark-manager-score-bundle-v2"
            or review.get("status") != "passed" or review.get("failures")):
        raise ValueError("score-bundle review is not a clean accepted arithmetic pass")
    consolidation_receipt_path = bundle_path.parent / "consolidation-receipt.json"
    consolidation_receipt = json.loads(consolidation_receipt_path.read_text())
    review_spec_record = consolidation_receipt.get("score_bundle_review_spec", {})
    review_spec_path = resolve(root, review_spec_record.get("path", ""))
    if (not review_spec_path.is_file()
            or sha256(review_spec_path) != review_spec_record.get("sha256")
            or review.get("spec", {}).get("path") != str(review_spec_path)
            or review.get("spec", {}).get("sha256") != review_spec_record.get("sha256")):
        raise ValueError("score-bundle review names another request specification")

    review_panels = {}
    for panel in review.get("panels", []):
        summary = panel.get("summary", {})
        summary_path = resolve(root, summary.get("path", ""))
        if summary_path in review_panels:
            raise ValueError(f"duplicate reviewed summary: {summary_path}")
        review_panels[summary_path] = panel
    expected_count = sum(len(cell.get("panels", [])) for cell in bundle["cells"])
    if expected_count != 18 or len(review_panels) != expected_count:
        raise ValueError("the input bundle and passed review must cover the same 18 panels")

    manifest_bindings = {}
    fit_proofs = []
    for cell in bundle["cells"]:
        manifest_rec = cell["role_manifest"]
        manifest_path = resolve(root, manifest_rec["path"])
        if not manifest_path.is_file() or sha256(manifest_path) != manifest_rec["sha256"]:
            raise ValueError("role manifest bytes changed")
        manifest = json.loads(manifest_path.read_text())
        if (manifest.get("manifest_id") != cell.get("manifest_id")
                or manifest.get("identity_status") != "verified"):
            raise ValueError("role manifest identity/status mismatch")
        manifest_bindings[cell["method"]] = manifest_rec
        for panel in cell["panels"]:
            summary_path = resolve(root, panel["summary"]["path"])
            if sha256(summary_path) != panel["summary"]["sha256"]:
                raise ValueError(f"score summary bytes changed: {summary_path}")
            summary = json.loads(summary_path.read_text())
            identity = summary.get("comparison_identity", {})
            user = summary.get("identity", {}).get("config", {}).get("user", {})
            role_identity = summary.get("source_role_identity", {})
            expected_manifest_path = resolve(root, role_identity.get("manifest_path", ""))
            if (user.get("dataset_id") != cell["dataset_id"]
                    or identity.get("method") != cell["method"]
                    or identity.get("query_role") != panel["query_role"]
                    or identity.get("reference_panel") != panel["source_reference_panel"]
                    or identity.get("training_rows") != cell["training_rows"]
                    or identity.get("map_dimensions") != 2
                    or role_identity.get("manifest_id") != cell["manifest_id"]
                    or expected_manifest_path != manifest_path
                    or role_identity.get("manifest_sha256") != manifest_rec["sha256"]):
                raise ValueError(f"score summary source role identity mismatch: {summary_path}")
            reviewed = review_panels.get(summary_path)
            if not reviewed or reviewed.get("summary", {}).get("sha256") != panel["summary"]["sha256"]:
                raise ValueError(f"score-bundle review does not bind summary: {summary_path}")

            fit_proof = accepted_fit_binding(root, user, panel, summary_path)
            fit_proofs.append({
                "method": cell["method"], "query_role": panel["query_role"],
                "reference_panel": panel["source_reference_panel"],
                "summary": record(summary_path),
                "fit_path_field": fit_proof["path_field"],
                "summary_fit_receipt": {"path": str(fit_proof["path"]), "sha256": fit_proof["sha256"]},
                "accepted_fit_review": record(fit_proof["fit_review_path"]),
                "manager_reviewed_fit_artifact": {"path": str(fit_proof["accepted_path"]), "sha256": fit_proof["accepted_sha256"]},
                "exact_byte_equivalence": True,
            })
            panel["bundle_review"] = record(review_path)

    if len(fit_proofs) != 18:
        raise ValueError("fit receipt proof is missing from one or more score panels")
    normalized = copy.deepcopy(bundle)
    # Apply the accepted review binding after validation, to every cell.
    for cell in normalized["cells"]:
        cell["bundle_review"] = record(review_path)
    normalized["status"] = "normalized_pending_report_job_admission"
    normalized["accepted_score_bundle_review"] = record(review_path)
    normalized["normalization_proof"] = {
        "schema": "openalex512-legacy-report-input-normalization-proof-v1",
        "source_bundle": record(bundle_path),
        "score_bundle_review": record(review_path),
        "role_manifest_bindings": manifest_bindings,
        "fit_receipt_byte_proofs": fit_proofs,
        "panel_count": 18,
        "score_arrays_recomputed": False,
        "report_math_changed": False,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(normalized, indent=2, sort_keys=True) + "\n")
    result = {
        "schema": "openalex512-legacy-report-input-normalization-receipt-v1",
        "status": "passed",
        "created_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "normalizer": record(Path(__file__)),
        "input_bundle": record(bundle_path),
        "accepted_score_bundle_review": record(review_path),
        "normalized_bundle": record(output_path),
        "fit_receipt_byte_proof_count": len(fit_proofs),
        "panel_count": expected_count,
        "score_arrays_or_report_values_recomputed": False,
    }
    receipt_path = output_path.with_name("normalization-receipt.json")
    receipt_path.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-bundle", required=True)
    parser.add_argument("--score-bundle-review", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    print(json.dumps(normalize_bundle(Path(args.input_bundle),
                                     Path(args.score_bundle_review),
                                     Path(args.output)), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
