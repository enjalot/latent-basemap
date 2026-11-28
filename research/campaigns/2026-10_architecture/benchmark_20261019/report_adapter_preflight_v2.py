"""Metadata-only preflight for a reviewed six-panel method report input set."""
from __future__ import annotations

import argparse
import datetime as dt
import json
from pathlib import Path

try:
    from .method_comparison_report_adapter_v2 import file_sha256, preflight_score_metadata
except ImportError:
    from method_comparison_report_adapter_v2 import file_sha256, preflight_score_metadata


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--campaign-root", required=True)
    p.add_argument("--output", required=True)
    args = p.parse_args()
    root = Path(args.campaign_root).resolve()
    output = Path(args.output)
    if output.exists():
        raise FileExistsError(f"refusing to overwrite preflight receipt: {output}")
    registration_path = root / "registrations/reporting-v1.json"
    bundle_path = root / "reports/score-reviews/openalex-rowwise2m-N2-dev-fitted-bundle-review-v2.json"
    execution_path = root / "reports/score-reviews/openalex-rowwise2m-N2-public-score-manager-execution-closure-v2.json"
    base = root / "scores-rowwise-v2/openalex-denseon/2m/N2-v2"
    summaries = [base / q / panel / "summary.json"
                 for q in ("dev_queries", "fitted_train_prefix4096")
                 for panel in ("ref_train_2m", "ref_heldout_1000000", "train_union_proj_3x_2m")]
    registration = json.loads(registration_path.read_text())
    panels = preflight_score_metadata(summaries, bundle_review_path=bundle_path,
                                      execution_review_path=execution_path,
                                      registration=registration)
    receipt = {
        "schema": "benchmark-report-adapter-input-metadata-preflight-v1",
        "status": "passed",
        "created_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "scope": "public accepted N2 score metadata and .npy headers only; no score values materialized",
        "registration": {"path": str(registration_path), "sha256": file_sha256(registration_path)},
        "bundle_review": {"path": str(bundle_path), "sha256": file_sha256(bundle_path)},
        "execution_review": {"path": str(execution_path), "sha256": file_sha256(execution_path)},
        "panels": panels,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
