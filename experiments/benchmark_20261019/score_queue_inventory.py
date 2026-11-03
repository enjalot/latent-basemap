"""Build a path- and review-bound inventory of frozen 512K benchmark cells.

This reports fit admission separately from score presence and manager score
review. It never treats an output file alone as an accepted result.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(8 << 20), b""):
            h.update(block)
    return h.hexdigest()


def binding(path: Path) -> dict:
    p = path.resolve()
    return {"path": str(p), "sha256": sha256(p)}


def _panel(label):
    return {
        "ref_train_512k": "ref-train-512k",
        "ref-heldout": "ref_heldout_1000000",
        "3x-train-512k": "train_union_proj_3x",
    }.get(label, label)


def _query(label):
    return {"fitted": "fitted_train_prefix4096"}.get(label, label)


def _review_identity(review_path: Path, review: dict, root: Path):
    audit_binding = review.get("role_audit")
    if not isinstance(audit_binding, dict):
        return None
    audit_path = Path(audit_binding["path"]).resolve()
    if sha256(audit_path) != audit_binding.get("sha256"):
        return None
    audit = json.loads(audit_path.read_text())
    if audit.get("status") != "passed" or audit.get("failures"):
        return None
    manifest_path = Path(audit.get("manifest_path", "")).resolve()
    if not manifest_path.is_file() or sha256(manifest_path) != audit.get("manifest_sha256"):
        return None
    manifest = json.loads(manifest_path.read_text())
    if manifest.get("manifest_id") != audit.get("manifest_id"):
        return None
    fit_binding = review.get("fit_receipt")
    if not isinstance(fit_binding, dict):
        return None
    fit_path = Path(fit_binding["path"]).resolve()
    if not fit_path.is_file() or sha256(fit_path) != fit_binding.get("sha256"):
        return None
    fit = json.loads(fit_path.read_text())
    dataset = review.get("dataset") or manifest.get("dataset_id")
    method = review.get("method")
    if not method:
        parts = fit_path.parts
        method = next((x for x in parts if x in {"N2", "N3", "U2-d", "U2-n60", "U3-d"}), None)
        if not method:
            dataset_receipt = fit.get("dataset") or fit.get("binding", {}).get("dataset", "")
            method = next((m for m in ("N2", "N3", "U2-d", "U2-n60", "U3-d")
                           if str(dataset_receipt).endswith("-" + m)), None)
    rows = review.get("training_size") or review.get("training_rows")
    if not rows:
        rows = fit.get("training_rows") or fit.get("training_size") or fit.get("rows")
    if not rows:
        rows = fit.get("binding", {}).get("recipe", {}).get("dataset_rows")
    if not rows:
        rows = 524288 if "512k" in str(fit_path).lower() else None
    return {
        "dataset": dataset,
        "method": method,
        "training_size": int(rows) if rows else None,
        "review_path": str(review_path.resolve()),
        "review_sha256": sha256(review_path),
        "fit_receipt": {"path": str(fit_path), "sha256": fit_binding["sha256"]},
        "role_audit": {"path": str(audit_path), "sha256": audit_binding["sha256"]},
        "role_manifest": {"path": str(manifest_path), "sha256": audit["manifest_sha256"],
                          "manifest_id": manifest["manifest_id"]},
        "status": review.get("status"),
        "failures": review.get("failures", []),
    }


def build(root: Path, freeze_path: Path, output: Path):
    if output.exists():
        raise FileExistsError(output)
    freeze = json.loads(freeze_path.read_text())
    if sha256(freeze_path) != "794ea32814debe4713223d4cbd1243ae501900826d30d8354aa374db124dab09":
        raise ValueError("unexpected evaluation freeze digest")
    reviews = []
    for path in (root / "reports").glob("**/*fit-review*.json"):
        try:
            review = json.loads(path.read_text())
            identity = _review_identity(path, review, root)
        except (KeyError, ValueError, OSError, json.JSONDecodeError):
            continue
        if identity:
            reviews.append(identity)

    summaries = []
    for parent in root.glob("scores-rowwise-v*"):
        if not parent.is_dir():
            continue
        for path in parent.glob("**/summary.json"):
            try:
                summary = json.loads(path.read_text())
                user = summary.get("identity", {}).get("config", {}).get("user", {})
                if not user:
                    continue
                summaries.append((path.resolve(), summary, user))
            except (OSError, json.JSONDecodeError):
                continue

    cells = []
    for cell in freeze["cells"]:
        if int(cell["training_size"]) != 524288:
            continue
        candidates = [r for r in reviews if (r["dataset"], r["method"], r["training_size"])
                      == (cell["dataset"], cell["method"], cell["training_size"])]
        candidates.sort(key=lambda x: (x["status"] == "passed", x["review_path"]))
        accepted = [r for r in candidates if r["status"] == "passed" and not r["failures"]]
        selected = accepted[-1] if accepted else None
        panels = []
        stale = []
        if selected:
            expected_manifest = selected["role_manifest"]
            for path, summary, user in summaries:
                if (user.get("dataset_id") != cell["dataset"]
                        or user.get("method") != cell["method"]
                        or int(user.get("training_rows", -1)) != 524288):
                    continue
                record = {"query_role": _query(user.get("query_role")),
                          "reference_panel": _panel(user.get("reference_panel")),
                          "summary": {"path": str(path), "sha256": sha256(path)}}
                identity = summary.get("identity", {})
                input_manifest_sha = identity.get("input_sha256", {}).get(expected_manifest["path"])
                source_manifest_sha = identity.get("source_role_identity", {}).get("manifest_sha256")
                observed_manifest_sha = (user.get("role_manifest_sha256") or input_manifest_sha
                                         or source_manifest_sha)
                if (user.get("role_manifest_id") == expected_manifest["manifest_id"]
                        and observed_manifest_sha == expected_manifest["sha256"]):
                    panels.append(record)
                else:
                    stale.append(record)
        panel_keys = {(x["query_role"], x["reference_panel"]) for x in panels}
        expected_keys = {(q, p) for q in ("dev_queries", "fitted_train_prefix4096")
                         for p in ("ref-train-512k", "ref_heldout_1000000", "train_union_proj_3x")}
        missing = sorted(expected_keys - panel_keys)
        cells.append({
            **cell,
            "accepted_fit_review_count": len(accepted),
            "selected_fit_review": selected,
            "public_score_summaries_exact_manifest": sorted(panels, key=lambda x:(x["query_role"],x["reference_panel"])),
            "superseded_or_other_manifest_summaries": sorted(stale, key=lambda x:(x["query_role"],x["reference_panel"])),
            "missing_public_score_panels": [{"query_role":q,"reference_panel":p} for q,p in missing],
            "state": ("fit_not_reviewed" if not selected else
                      "public_scores_complete_review_pending" if not missing else
                      "public_score_queue_incomplete"),
        })
    result = {
        "schema": "benchmark-512k-score-queue-gap-inventory-v2",
        "captured_utc": datetime.now(timezone.utc).isoformat(),
        "freeze": binding(freeze_path),
        "scope": "All 512K cells in the frozen matrix. Passed fit reviews are joined through their exact fit receipt and independently passed role audit/manifest. Score presence is joined by dataset, method, size, and exact manifest identity; no output file alone implies acceptance.",
        "cells": cells,
        "counts": {
            "frozen_512k_cells": len(cells),
            "cells_with_accepted_fit_review": sum(bool(x["selected_fit_review"]) for x in cells),
            "cells_with_all_six_public_score_summaries": sum(bool(x["selected_fit_review"]) and not x["missing_public_score_panels"] for x in cells),
            "cells_fit_not_reviewed": sum(x["state"] == "fit_not_reviewed" for x in cells),
        },
        "supersedes": [
            {"path": str(root / "reports/score-queue-gap-inventory-v1.json"),
             "reason": "v1 missed N2 fit reviews whose review schema binds fit_receipt and role_audit without top-level dataset/method fields."},
            {"path": str(root / "reports/score-queue-gap-inventory-v2.json"),
             "reason": "v2 required role_manifest_sha256 in legacy score user config and therefore misclassified summary inputs that bind the manifest SHA in identity.input_sha256."},
        ],
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--freeze", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    print(json.dumps(build(a.root.resolve(), a.freeze.resolve(), a.output.resolve()), indent=2))


if __name__ == "__main__":
    main()
