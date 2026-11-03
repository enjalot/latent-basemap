"""Metadata-only publication checks for the Full DINO 2M cache protocol."""
from copy import deepcopy
import json
from pathlib import Path

import pytest

from experiments.benchmark_20261019 import publish_source_search_gate_v9 as publisher


ROOT = Path("/data2/latent-basemap-research/benchmark-20261019")
FULL_REQUEST = ROOT / "jobs/drafts/monet-dino-full-rowwise2m-sealed-source-search-request-v3.json"
JINA_REQUEST = ROOT / "jobs/drafts/jina-multilingual-rowwise2m-sealed-source-search-request-v2.json"


def _preflight(request_path, output):
    return publisher.publish(ROOT, request_path, output, preflight_only=True)


def _full_request():
    if not FULL_REQUEST.is_file():
        pytest.skip("campaign Full DINO v3 request is not mounted")
    return json.loads(FULL_REQUEST.read_text())


def test_real_jina_request_preflights_without_test_values(tmp_path):
    if not JINA_REQUEST.is_file():
        pytest.skip("campaign Jina request is not mounted")
    result = _preflight(JINA_REQUEST, tmp_path / "jina-output")
    assert result["status"] == "preflight_passed"
    assert result["reference_count"] == 2_000_000
    assert result["test_query_vectors_read"] is False
    assert result["output_created"] is False
    assert not (tmp_path / "jina-output").exists()


def test_real_full_request_preflights_without_test_values(tmp_path):
    result = _preflight(FULL_REQUEST, tmp_path / "full-output")
    assert result["status"] == "preflight_passed"
    assert result["reference_count"] == 2_000_000
    assert result["test_query_vectors_read"] is False
    assert result["output_created"] is False
    assert not (tmp_path / "full-output").exists()


def test_full_request_rejects_substituted_original_job_binding(tmp_path):
    request = _full_request()
    original = request["verified_cache_execution"]["admitted_job_spec"]
    original_path = Path(original["path"])
    substituted_path = tmp_path / "substituted-job.json"
    substituted_path.write_bytes(original_path.read_bytes())
    request["verified_cache_execution"]["admitted_job_spec"] = {
        "path": str(substituted_path),
        "sha256": publisher.sha(substituted_path),
    }
    request_path = tmp_path / "substituted-binding-request.json"
    request_path.write_text(json.dumps(request, sort_keys=True) + "\n")
    with pytest.raises(ValueError, match="exact wrapper/job packet"):
        _preflight(request_path, tmp_path / "bad-binding-output")
    assert not (tmp_path / "bad-binding-output").exists()


def test_full_request_rejects_original_job_content_drift(tmp_path, monkeypatch):
    request = _full_request()
    admitted_path = Path(request["verified_cache_execution"]["admitted_job_spec"]["path"]).resolve()
    real_read = publisher.read

    def changed_read(path):
        value = real_read(path)
        if Path(path).resolve() == admitted_path:
            value = deepcopy(value)
            value["seconds"] += 1
        return value

    monkeypatch.setattr(publisher, "read", changed_read)
    request_path = tmp_path / "content-drift-request.json"
    request_path.write_text(json.dumps(request, sort_keys=True) + "\n")
    with pytest.raises(ValueError, match="admitted Full DINO job content differs"):
        _preflight(request_path, tmp_path / "bad-content-output")
    assert not (tmp_path / "bad-content-output").exists()
