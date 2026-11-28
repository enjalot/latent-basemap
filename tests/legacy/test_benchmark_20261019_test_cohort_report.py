import json

import numpy as np
import pytest

from experiments.benchmark_20261019.test_cohort_report import validate_metadata_binding


def test_metadata_binding_requires_exact_test_role_and_upstream_metadata_receipt(tmp_path):
    manifest_path = tmp_path / "manifest.json"
    ids_path = tmp_path / "test_ids.npy"
    rows_path = tmp_path / "test_rows.npy"
    labels_path = tmp_path / "labels.npy"
    np.save(ids_path, np.array([11, 12], dtype=np.int64))
    np.save(rows_path, np.array([101, 102], dtype=np.int64))
    np.save(labels_path, np.array(["a", "b"], dtype="U4"))
    manifest = {"dataset_id": "toy", "manifest_id": "m1"}
    manifest_path.write_text(json.dumps(manifest))
    dimension = {"labels": {"path": str(labels_path), "sha256": __import__("hashlib").sha256(labels_path.read_bytes()).hexdigest(),
                              "shape": [2], "dtype": "<U4"}}
    source_receipt_path = tmp_path / "source-cohorts.json"
    source_receipt = {
        "schema": "toy-cohorts-v1", "status": "complete", "dataset_id": "toy",
        "role_manifest": {"manifest_id": "m1", "path": str(manifest_path), "sha256": __import__("hashlib").sha256(manifest_path.read_bytes()).hexdigest()},
        "roles": {"dev_queries": {}, "test_queries": {"dimensions": {"topic": dimension}}},
        "checks": {"dev_and_test_query_roles_only": True, "embedding_values_opened": False,
                    "model_outputs_opened": False, "scores_or_outcomes_opened": False},
    }
    source_receipt_path.write_text(json.dumps(source_receipt))
    import hashlib
    binding = {
        "source_cohort_receipt": {"path": str(source_receipt_path), "sha256": hashlib.sha256(source_receipt_path.read_bytes()).hexdigest()},
        "dev_role_path": str(rows_path), "dev_role_sha256": hashlib.sha256(rows_path.read_bytes()).hexdigest(),
        "ordered_ids_path": str(ids_path), "ordered_ids_sha256": hashlib.sha256(ids_path.read_bytes()).hexdigest(),
        "labels": dimension["labels"],
    }
    checked = validate_metadata_binding(binding, dataset_id="toy", dimension="topic", manifest=manifest,
                                        manifest_path=manifest_path.resolve(),
                                        manifest_sha=hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
                                        rows_path=rows_path.resolve(), ids_path=ids_path.resolve())
    assert checked["source_metadata_only_checks"]["scores_or_outcomes_opened"] is False

    source_receipt["checks"]["scores_or_outcomes_opened"] = True
    source_receipt_path.write_text(json.dumps(source_receipt))
    binding["source_cohort_receipt"]["sha256"] = hashlib.sha256(source_receipt_path.read_bytes()).hexdigest()
    with pytest.raises(ValueError, match="metadata-only"):
        validate_metadata_binding(binding, dataset_id="toy", dimension="topic", manifest=manifest,
                                  manifest_path=manifest_path.resolve(),
                                  manifest_sha=hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
                                  rows_path=rows_path.resolve(), ids_path=ids_path.resolve())
