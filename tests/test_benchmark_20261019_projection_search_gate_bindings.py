import hashlib
import json

import pytest

from experiments.benchmark_20261019.projection_search import (
    derive_source_search_gate_artifacts,
)


def _sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_source_search_gate_artifacts_derive_from_consumed_files(tmp_path):
    graph = tmp_path / "graph.json"
    gather = tmp_path / "gather.json"
    source_receipt = tmp_path / "source-receipt.json"
    graph.write_text("{}")
    gather.write_text("{}")
    source_receipt.write_text("{}")
    spec = {
        "graph_receipt_path": str(graph), "graph_receipt_sha256": _sha(graph),
        "gather_receipt_path": str(gather), "gather_receipt_sha256": _sha(gather),
        "inputs": {"source_vector_store": str(tmp_path / "vectors.npy")},
        "source_vector_store_identity": {
            "verification_receipt_path": str(source_receipt),
            "verification_receipt_sha256": _sha(source_receipt),
        },
    }
    assert derive_source_search_gate_artifacts(spec) == {
        "graph_receipt": str(graph.resolve()),
        "gather_receipt": str(gather.resolve()),
        "source_store_verification_receipt": str(source_receipt.resolve()),
    }


def test_source_search_gate_rejects_substituted_artifact_declaration(tmp_path):
    graph = tmp_path / "graph.json"
    gather = tmp_path / "gather.json"
    source_receipt = tmp_path / "source-receipt.json"
    substitute = tmp_path / "unrelated.json"
    for path in (graph, gather, source_receipt, substitute):
        path.write_text("{}")
    spec = {
        "graph_receipt_path": str(graph), "graph_receipt_sha256": _sha(graph),
        "gather_receipt_path": str(gather), "gather_receipt_sha256": _sha(gather),
        "inputs": {"source_vector_store": str(tmp_path / "vectors.npy")},
        "source_vector_store_identity": {
            "verification_receipt_path": str(source_receipt),
            "verification_receipt_sha256": _sha(source_receipt),
        },
        "test_gate_artifacts": {
            "graph_receipt": str(substitute),
            "gather_receipt": str(gather),
            "source_store_verification_receipt": str(source_receipt),
        },
    }
    with pytest.raises(ValueError, match="substitute"):
        derive_source_search_gate_artifacts(spec)


def test_source_search_gate_requires_all_sharded_source_bindings(tmp_path):
    graph = tmp_path / "graph.json"
    gather = tmp_path / "gather.json"
    source_receipt = tmp_path / "source-receipt.json"
    for path in (graph, gather, source_receipt):
        path.write_text("{}")
    partial_source = {
        "vector_receipt_path": str(source_receipt),
        "vector_receipt_sha256": _sha(source_receipt),
    }
    spec = {
        "graph_receipt_path": str(graph), "graph_receipt_sha256": _sha(graph),
        "gather_receipt_path": str(gather), "gather_receipt_sha256": _sha(gather),
        "inputs": {"source_vector_store_manifest": partial_source},
        "source_vector_store_identity": partial_source,
    }
    with pytest.raises(ValueError, match="source identity"):
        derive_source_search_gate_artifacts(spec)
