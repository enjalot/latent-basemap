import hashlib
import json
from pathlib import Path

import pytest

from experiments.benchmark_20261019.density_native_fit_binding_v3 import (
    _canonical_sha,
    _sha,
    derive_native_fit_binding,
)


def _write_json(path: Path, value: dict) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, sort_keys=True, separators=(",", ":")) + "\n")
    return path


def _fixture(tmp_path: Path):
    manifest_path = _write_json(tmp_path / "manifest.json", {
        "dataset_id": "openalex-denseon", "manifest_id": "manifest-2m",
    })
    manifest_sha = _sha(manifest_path)
    audit_path = _write_json(tmp_path / "audit.json", {
        "status": "passed", "failures": [], "manifest_id": "manifest-2m",
        "manifest_sha256": manifest_sha,
    })
    audit_sha = _sha(audit_path)
    model_path = tmp_path / "model.pt"
    model_path.write_bytes(b"synthetic model")
    checkpoint_path = tmp_path / "checkpoint.pt"
    checkpoint_path.write_bytes(b"synthetic checkpoint")
    model_sha, checkpoint_sha = _sha(model_path), _sha(checkpoint_path)
    state_sha = hashlib.sha256(b"state").hexdigest()
    source_identity = {"path": "/source.npy", "sha256": "source-sha"}
    binding = {
        "role_manifest_path": str(manifest_path),
        "role_manifest_sha256": manifest_sha,
        "role_manifest_id": "manifest-2m",
        "rows": 2_000_000, "dimension": 2,
        "source_vector_store_identity": source_identity,
    }
    binding_path = _write_json(tmp_path / "fit_binding.json", binding)
    binding_sha = _canonical_sha(binding)
    fit_spec = {
        "dataset": "openalex-denseon-rowwise-2m-N2", "dimension": 2,
        "role_manifest_path": str(manifest_path),
        "role_manifest_sha256": manifest_sha,
        "role_manifest_id": "manifest-2m",
    }
    fit_spec_path = _write_json(tmp_path / "N2.json", fit_spec)
    fit_path = _write_json(tmp_path / "fit_receipt.json", {
        "schema": "openalex-native-fit-v1", "status": "complete",
        "dataset": fit_spec["dataset"], "rows": 2_000_000, "dimension": 2,
        "role_manifest_path": str(manifest_path), "role_manifest_sha256": manifest_sha,
        "role_manifest_id": "manifest-2m", "source_vector_store_identity": source_identity,
        "binding_sha256": binding_sha, "model_path": str(model_path),
        "model_sha256": model_sha, "model_state_sha256": state_sha,
        "checkpoint_path": str(checkpoint_path), "checkpoint_sha256": checkpoint_sha,
        "target_updates": 15_000,
    })
    fit_sha = _sha(fit_path)
    review = {
        "schema": "benchmark-native-fit-manager-review-v1", "status": "passed",
        "failures": [], "test_queries_opened": False,
        "fit_receipt": {"path": str(fit_path), "sha256": fit_sha},
        "fit_spec": {"path": str(fit_spec_path), "sha256": _sha(fit_spec_path)},
        "role_audit": {"path": str(audit_path), "sha256": audit_sha},
        "binding_sha256": binding_sha, "expected_updates": 15_000,
        "model_matches_terminal_checkpoint": True, "saved_model_state_sha256": state_sha,
        "checked_files": [
            {"path": str(manifest_path), "sha256": manifest_sha},
            {"path": str(fit_spec_path), "sha256": _sha(fit_spec_path)},
            {"path": str(model_path), "sha256": model_sha},
            {"path": str(checkpoint_path), "sha256": checkpoint_sha},
        ],
    }
    review_path = _write_json(tmp_path / "fit_review.json", review)
    return {
        "fit_receipt_path": fit_path, "fit_receipt_sha256": fit_sha,
        "fit_review_path": review_path, "fit_review_sha256": _sha(review_path),
        "role_manifest_path": manifest_path, "role_manifest_sha256": manifest_sha,
        "role_audit_path": audit_path, "role_audit_sha256": audit_sha,
        "expected_method": "N2", "expected_training_rows": 2_000_000,
        "expected_dimension": 2,
    }, fit_spec_path


def test_native_fit_metadata_derives_method_and_spec_from_reviewed_binding(tmp_path):
    kwargs, _ = _fixture(tmp_path)
    result = derive_native_fit_binding(**kwargs)
    assert result["status"] == "validated_from_manager_review"
    assert result["method"] == "N2"
    assert result["training_rows"] == 2_000_000
    assert result["fit_spec"]["path"].endswith("N2.json")
    assert result["fit_binding"]["sha256"] == _sha(Path(result["fit_binding"]["path"]))
    assert result["fit_binding"]["canonical_binding_sha256"]
    assert result["numerical_producers_modified"] is False


@pytest.mark.parametrize("override", [
    {"expected_method": "N3"},
    {"expected_training_rows": 4_000_000},
    {"expected_dimension": 3},
])
def test_native_fit_rejects_method_size_or_dimension_substitution(tmp_path, override):
    kwargs, _ = _fixture(tmp_path)
    kwargs.update(override)
    with pytest.raises(ValueError):
        derive_native_fit_binding(**kwargs)


def test_native_fit_rejects_fit_spec_changed_after_manager_review(tmp_path):
    kwargs, fit_spec_path = _fixture(tmp_path)
    spec = json.loads(fit_spec_path.read_text())
    spec["role_manifest_path"] = "/substituted/manifest.json"
    fit_spec_path.write_text(json.dumps(spec, sort_keys=True, separators=(",", ":")) + "\n")
    with pytest.raises(ValueError, match="reviewed native fit spec path/SHA binding"):
        derive_native_fit_binding(**kwargs)


def test_native_fit_rejects_forged_fit_receipt_digest(tmp_path):
    kwargs, _ = _fixture(tmp_path)
    kwargs["fit_receipt_sha256"] = "0" * 64
    with pytest.raises(ValueError, match="native fit receipt path/SHA binding"):
        derive_native_fit_binding(**kwargs)


@pytest.mark.parametrize("artifact", ["model_path", "checkpoint_path"])
def test_native_fit_rejects_current_artifact_byte_drift(tmp_path, artifact):
    kwargs, _ = _fixture(tmp_path)
    fit = json.loads(Path(kwargs["fit_receipt_path"]).read_text())
    Path(fit[artifact]).write_bytes(b"changed after fit review")
    with pytest.raises(ValueError, match="bytes differ from the reviewed fit receipt"):
        derive_native_fit_binding(**kwargs)
