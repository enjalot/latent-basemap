from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from experiments.benchmark_20261019.review_report_execution_closure_v3 import (
    read,
    sha,
    verify_historical_dependency,
)


def _ref(path: Path, value: dict):
    path.write_text(json.dumps(value, sort_keys=True, separators=(",", ":")) + "\n")
    return {"path": str(path.resolve()), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


def test_exact_historical_source_and_passed_review_compatibility(tmp_path):
    relative = "experiments/benchmark_20261019/report.py"
    historical = b"historical source snapshot"
    current = b"current source revision"
    retained = tmp_path / "retained.py"
    retained.write_bytes(historical)
    current_sha = hashlib.sha256(current).hexdigest()
    old_sha = hashlib.sha256(historical).hexdigest()
    expected_output = str((tmp_path / "completion.json").resolve())
    review_ref = _ref(tmp_path / "review.json", {
        "status": "passed", "failures": [],
        "reports": [{"status": "passed", "completion": {"path": expected_output}}],
    })
    allow = {
        "relative_path": relative, "historical_sha256": old_sha,
        "current_sha256": current_sha, "reason": "retained job source version",
        "evidence_mode": "review_binds_completion_output",
        "evidence_review": review_ref, "evidence_reviews": [review_ref],
    }
    verify_historical_dependency(relative=relative, historical_sha=old_sha,
        current_sha=current_sha, before=old_sha, after=old_sha,
        retained_path=retained, allowlist=allow, evidence=review_ref,
        expected_outputs=[expected_output], allowed_evidence=[review_ref])


def test_historical_allowlist_rejects_tampered_current_sha(tmp_path):
    relative = "experiments/benchmark_20261019/batch_report.py"
    historical = b"historical source"
    retained = tmp_path / "retained.py"
    retained.write_bytes(historical)
    old_sha = hashlib.sha256(historical).hexdigest()
    review_ref = _ref(tmp_path / "review.json", {"status": "passed", "failures": [],
        "reports": [{"status": "passed", "completion": {"path": "/tmp/completion.json"}}]})
    allow = {"relative_path": relative, "historical_sha256": old_sha,
        "current_sha256": "0" * 64, "reason": "test", "evidence_mode": "review_binds_completion_output",
        "evidence_review": review_ref, "evidence_reviews": [review_ref]}
    with pytest.raises(AssertionError):
        verify_historical_dependency(relative=relative, historical_sha=old_sha,
            current_sha="1" * 64, before=old_sha, after=old_sha, retained_path=retained,
            allowlist=allow, evidence=review_ref, expected_outputs=["/tmp/completion.json"],
            allowed_evidence=[review_ref])


def test_historical_allowlist_rejects_changed_execution_snapshot(tmp_path):
    historical = b"historical source"
    retained = tmp_path / "retained.py"
    retained.write_bytes(historical)
    old_sha = hashlib.sha256(historical).hexdigest()
    current = "f" * 64
    review_ref = _ref(tmp_path / "review.json", {"status": "passed", "failures": [],
        "reports": [{"status": "passed", "completion": {"path": "/tmp/completion.json"}}]})
    allow = {"relative_path": "x.py", "historical_sha256": old_sha,
        "current_sha256": current, "reason": "test", "evidence_mode": "review_binds_completion_output",
        "evidence_review": review_ref, "evidence_reviews": [review_ref]}
    with pytest.raises(AssertionError, match="historical snapshots differ"):
        verify_historical_dependency(relative="x.py", historical_sha=old_sha,
            current_sha=current, before=old_sha, after="0" * 64, retained_path=retained,
            allowlist=allow, evidence=review_ref, expected_outputs=["/tmp/completion.json"],
            allowed_evidence=[review_ref])


def test_real_openalex_and_clip_requests_bind_retained_snapshots_and_reviews():
    root = Path("/data2/latent-basemap-research/benchmark-20261019")
    repo = Path("/home/enjalot/code/latent-basemap")
    requests = {
        root / "reports/score-reviews/openalex512-test-report-execution-closure-v2.inputs.json":
            "72d1edc3b37d3b3aca29db8accdd80f9742d1550bab6bb4c3b3f051673be6f1c",
        root / "reports/score-reviews/monet-clip512-test-report-execution-closure-v2.inputs.json":
            "3342fe174b294c6d7cbede67b8798920feb1c9e050b202d1177dbd5ad73a7e3c",
    }
    verified = 0
    for request_path, expected_request_sha in requests.items():
        assert sha(request_path) == expected_request_sha
        request = read(request_path)
        allowed_evidence = request["numerical_reviews"]
        for item in request["executions"]:
            job = read(item["receipt"]["path"])
            before = read(job["source_snapshot_before"]["path"])["files"]
            after = read(job["source_snapshot_after"]["path"])["files"]
            for relative, allow in item.get("historical_dependencies", {}).items():
                historical = item["dependencies"][relative]
                assert sha(repo / relative) == allow["current_sha256"]
                verify_historical_dependency(
                    relative=relative, historical_sha=historical,
                    current_sha=allow["current_sha256"], before=before[relative],
                    after=after[relative], retained_path=root / "code/objects" / historical,
                    allowlist=allow, evidence=allow["evidence_review"],
                    expected_outputs=job["expected_outputs"], allowed_evidence=allowed_evidence)
                verified += 1
    assert verified == 6
