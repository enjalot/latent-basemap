"""Stage the registered PCA 2M sealed pooled report inputs.

Metadata only: this reuses the qualified FineWeb/Wikipedia 2M staging adapter
with PCA's audited paired-cache role/cohort receipts and accepted method reviews.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from experiments.benchmark_20261019.stage_fineweb_wiki_2m_test_reports_v1 import stage

ROOT = Path("/data2/latent-basemap-research/benchmark-20261019")


def main() -> None:
    config = {
        "manifest": "datasets/monet-dino-pca768/roles-paired-cache-v3/manifest.json",
        "audit": "reports/monet-dino-pca768-paired-role-derivative-manager-audit-v1.json",
        "cohort": "datasets/monet-dino-pca768/cohorts-paired-v3/cohort-receipt.json",
        "reviews": {
            "N2": "reports/score-reviews/manager-pca2m-N2-sealed-review-v1/manager-execution-review.json",
            "U2-d": "reports/score-reviews/larger-sealed-method-reviews-v4/monet-dino-pca768-2000000-U2-d-test-manager-execution-review.json",
            "U2-n60": "reports/score-reviews/pca2m-U2n60-sealed-review-v1/monet-dino-pca768-2000000-U2-n60-test-manager-execution-review.json",
        },
        "axes": {"source collection": "source_collection"},
        "cohort_sha256": "48706053d09ac9c7c28af60d5fa6994bed6741a75c0c9451b60759886f0bf9a3",
    }
    result = stage("monet-dino-pca768", config)
    out = ROOT / "reports/test-reports/monet-dino-pca768-2m-pooled-v1/staging-receipt.json"
    if out.exists():
        raise FileExistsError(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(out)


if __name__ == "__main__":
    main()
