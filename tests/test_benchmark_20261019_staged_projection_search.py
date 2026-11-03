import hashlib
import json

import pytest

from experiments.benchmark_20261019.staged_projection_search import _verify_cache_manager_review


def _sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_cache_review_rejects_substituted_review_file(tmp_path):
    stage = tmp_path / "stage_receipt.json"
    stage.write_text("{}\n")
    review = tmp_path / "review.json"
    review.write_text(json.dumps({
        "schema": "benchmark-manager-public-source-cache-review-v1",
        "status": "passed",
        "test_role_values_read": False,
        "stage_receipt": {"path": str(stage.resolve()), "sha256": "stage-sha"},
    }))
    spec = {
        "cache_manager_review_path": str(review),
        "cache_manager_review_sha256": _sha(review),
        "stage_receipt_sha256": "stage-sha",
    }
    assert _verify_cache_manager_review(spec, stage)[1]["status"] == "passed"

    substituted = dict(spec, cache_manager_review_sha256="0" * 64)
    with pytest.raises(ValueError, match="review SHA mismatch"):
        _verify_cache_manager_review(substituted, stage)


def test_cache_review_rejects_other_stage_receipt(tmp_path):
    stage = tmp_path / "stage_receipt.json"
    stage.write_text("{}\n")
    other_stage = tmp_path / "other_stage_receipt.json"
    other_stage.write_text("{}\n")
    review = tmp_path / "review.json"
    review.write_text(json.dumps({
        "schema": "benchmark-manager-public-source-cache-review-v1",
        "status": "passed",
        "test_role_values_read": False,
        "stage_receipt": {"path": str(other_stage.resolve()), "sha256": "stage-sha"},
    }))
    spec = {
        "cache_manager_review_path": str(review),
        "cache_manager_review_sha256": _sha(review),
        "stage_receipt_sha256": "stage-sha",
    }
    with pytest.raises(ValueError, match="exact public source cache"):
        _verify_cache_manager_review(spec, stage)
