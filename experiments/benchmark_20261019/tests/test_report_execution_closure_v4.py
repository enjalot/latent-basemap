from __future__ import annotations

import json
from pathlib import Path

import pytest

from experiments.benchmark_20261019.review_report_execution_closure_v4 import (
    read,
    verify_parent_audit_slice,
)


ROOT = Path("/data2/latent-basemap-research/benchmark-20261019")


def _real_openalex_slice():
    request = read(ROOT / "reports/score-reviews/openalex512-test-report-execution-closure-v2.inputs.json")
    report_ref = next(ref for ref in request["numerical_reviews"]
                      if "report-review-slice" in ref["path"])
    review = read(report_ref["path"])
    outputs = {}
    for item in request["executions"]:
        receipt = read(item["receipt"]["path"])
        for path in receipt["expected_outputs"]:
            outputs[path] = receipt
    return request, review, outputs


def test_real_openalex_slice_matches_passed_executed_parent_dataset_subset():
    request, review, outputs = _real_openalex_slice()
    verify_parent_audit_slice(review, dataset=request["dataset"], execution_outputs=outputs)


def test_real_openalex_slice_rejects_tampered_parent_hash():
    request, review, outputs = _real_openalex_slice()
    review["normalized_parent_review"]["sha256"] = "0" * 64
    with pytest.raises(AssertionError, match="parent audit SHA mismatch"):
        verify_parent_audit_slice(review, dataset=request["dataset"], execution_outputs=outputs)


def test_real_openalex_slice_rejects_missing_or_changed_selected_record():
    request, review, outputs = _real_openalex_slice()
    review["reports"] = []
    with pytest.raises(AssertionError, match="exact parent subset"):
        verify_parent_audit_slice(review, dataset=request["dataset"], execution_outputs=outputs)


def test_real_openalex_slice_rejects_parent_not_in_execution_chain():
    request, review, _ = _real_openalex_slice()
    with pytest.raises(AssertionError, match="not an executed output"):
        verify_parent_audit_slice(review, dataset=request["dataset"], execution_outputs={})
