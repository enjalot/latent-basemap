"""Metadata-only publication checks for the Full DINO 2M cache protocol."""
from copy import deepcopy
import json
from pathlib import Path

import pytest

from experiments.benchmark_20261019 import publish_source_search_gate_v8 as publisher


ROOT = Path("/data2/latent-basemap-research/benchmark-20261019")
FULL_REQUEST = ROOT / "jobs/drafts/monet-dino-full-rowwise2m-sealed-source-search-request-v2.json"
JINA_REQUEST = ROOT / "jobs/drafts/jina-multilingual-rowwise2m-sealed-source-search-request-v2.json"


def _preflight(request_path, output):
    return publisher.publish(ROOT, request_path, output, preflight_only=True)


def test_real_jina_request_preflights_without_test_values(tmp_path):
    if not JINA_REQUEST.is_file():
        pytest.skip("campaign Jina request is not mounted")
    result = _preflight(JINA_REQUEST, tmp_path / "jina-output")
    assert result["status"] == "preflight_passed"
    assert result["reference_count"] == 2_000_000
    assert result["test_query_vectors_read"] is False
    assert result["output_created"] is False
    assert not (tmp_path / "jina-output").exists()


def test_real_full_request_preflights_with_full_manager_schema(tmp_path):
    if not FULL_REQUEST.is_file():
        pytest.skip("campaign Full DINO request is not mounted")
    result = _preflight(FULL_REQUEST, tmp_path / "full-output")
    assert result["status"] == "preflight_passed"
    assert result["reference_count"] == 2_000_000
    assert result["test_query_vectors_read"] is False
    assert result["output_created"] is False
    assert not (tmp_path / "full-output").exists()


def test_full_request_rejects_substituted_wrapper_admission(tmp_path):
    if not FULL_REQUEST.is_file():
        pytest.skip("campaign Full DINO request is not mounted")
    request = json.loads(FULL_REQUEST.read_text())
    admission_item = request["verified_cache_execution"]["cache_admission"]
    admission_path = Path(admission_item["path"])
    admission = json.loads(admission_path.read_text())
    admission["wrapper"] = {"path": str(tmp_path / "substituted-wrapper.json"), "sha256": "0" * 64}
    substituted_admission = tmp_path / "substituted-admission.json"
    substituted_admission.write_text(json.dumps(admission, sort_keys=True) + "\n")
    admission_item["path"] = str(substituted_admission)
    admission_item["sha256"] = publisher.sha(substituted_admission)
    request_path = tmp_path / "substituted-request.json"
    request_path.write_text(json.dumps(request, sort_keys=True) + "\n")
    with pytest.raises(ValueError, match="exact wrapper/job packet"):
        _preflight(request_path, tmp_path / "should-not-exist")
    assert not (tmp_path / "should-not-exist").exists()
