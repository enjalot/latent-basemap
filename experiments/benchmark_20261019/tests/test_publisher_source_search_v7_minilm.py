"""Contract tests against the retained MiniLM v2 public-cache execution receipt."""
from copy import deepcopy
import json
from pathlib import Path

import pytest

from experiments.benchmark_20261019 import publish_source_search_gate_v7 as publisher
from experiments.benchmark_20261019.projection_search import audit_manifest, derive_source_search_gate_artifacts


ROOT = Path("/data2/latent-basemap-research/benchmark-20261019")
REQUEST_PATH = ROOT / "jobs/specs/minilm-mix-rowwise-v5-512k-v2-test-source-search-request-v1.json"


def _request():
    if not REQUEST_PATH.is_file():
        pytest.skip("campaign DINO public-cache evidence is not mounted")
    return json.loads(REQUEST_PATH.read_text())


def test_real_minilm_execution_binding_passes_metadata_validation():
    request = _request()
    result = publisher.verify_verified_cache_execution(ROOT, request, {})
    assert result["scheduler_receipt"]["status"] == "complete"
    assert result["wrapper_receipt"]["source_calls"] == {
        "open_calls": 2, "read_calls": 16421, "requested_rows": 2053056,
    }


def test_real_minilm_public_manifest_and_source_artifacts_preflight():
    request = _request()
    base_spec = json.loads(Path(request["base_search_spec"]["path"]).read_text())
    audit = audit_manifest(base_spec)
    artifacts = derive_source_search_gate_artifacts(base_spec)
    assert audit["role_manifest_id"] == base_spec["role_manifest_id"]
    assert set(artifacts) == {
        "graph_receipt", "gather_receipt", "source_store_verification_receipt",
    }


def test_full_publisher_metadata_preflight_stops_before_output_creation():
    request = _request()
    output = ROOT / "tmp/minilm-source-search-v7-no-output-preflight"
    if output.exists():
        pytest.fail("preflight test output path must be fresh")
    result = publisher.publish(ROOT, REQUEST_PATH, output, preflight_only=True)
    assert result["status"] == "preflight_passed"
    assert result["test_query_vectors_read"] is False
    assert result["output_created"] is False
    assert not output.exists()


def test_real_minilm_rejects_substituted_scheduler_receipt_binding():
    request = deepcopy(_request())
    request["base_search_job"] = dict(request["base_search_job"], sha256="0" * 64)
    with pytest.raises(ValueError, match="base search job differs"):
        publisher.verify_verified_cache_execution(ROOT, request, {})


def test_real_minilm_rejects_substituted_canonical_scheduler_spec():
    request = deepcopy(_request())
    request["base_search_job_spec"] = dict(
        request["base_search_spec"])
    with pytest.raises(ValueError):
        publisher.verify_verified_cache_execution(ROOT, request, {})


def test_real_minilm_rejects_inexact_source_row_counters(monkeypatch):
    request = _request()
    receipt_path = Path(request["verified_cache_execution"]["wrapper_receipt"]["path"]).resolve()
    real_read = publisher.read

    def changed_read(path):
        value = real_read(path)
        if Path(path).resolve() == receipt_path:
            value = deepcopy(value)
            value["source_calls"]["requested_rows"] += 1
        return value

    monkeypatch.setattr(publisher, "read", changed_read)
    with pytest.raises(ValueError, match="source access counters"):
        publisher.verify_verified_cache_execution(ROOT, request, {})
