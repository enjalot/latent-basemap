import json
from pathlib import Path

import numpy as np
import pytest

from experiments.benchmark_20261019.cohort_report_adapter import bind_labels, sha


def _json(path: Path, value):
    path.write_text(json.dumps(value, sort_keys=True) + "\n")
    return path


def _fixture(tmp_path):
    rows = tmp_path / "dev.rows.npy"
    ids = tmp_path / "dev.ids.npy"
    labels = tmp_path / "dev.field.npy"
    np.save(rows, np.array([4, 9, 12], dtype=np.int64))
    np.save(ids, np.array([401, 902, 1203], dtype=np.uint32))
    np.save(labels, np.array(["a", "__unknown__", "b"], dtype="<U16"))
    manifest = _json(tmp_path / "manifest.json", {
        "dataset_id": "synthetic", "manifest_id": "m1",
        "role_arrays": {"dev_queries": rows.name},
        "role_id_arrays": {"dev_queries": ids.name},
        "role_array_sha256": {"dev_queries": sha(rows)},
        "role_id_sha256": {"dev_queries": sha(ids)},
        "source_store_identity": {"verification_receipt_sha256": "v" * 64},
    })
    audit = _json(tmp_path / "audit.json", {
        "status": "passed", "failures": [], "manifest_id": "m1",
        "manifest_sha256": sha(manifest), "manifest_path": str(manifest.resolve()),
    })
    cohort = _json(tmp_path / "cohort.json", {
        "schema": "benchmark-source-reporting-cohorts-v1", "status": "complete",
        "dataset_id": "synthetic",
        "role_manifest": {"path": str(manifest.resolve()), "sha256": sha(manifest),
                           "manifest_id": "m1"},
        "roles": {"dev_queries": {
            "ordered_source_rows": {"path": str(rows.resolve()), "sha256": sha(rows)},
            "ordered_stable_ids": {"path": str(ids.resolve()), "sha256": sha(ids)},
            "dimensions": {"field": {
                "labels": {"path": str(labels.resolve()), "sha256": sha(labels)},
                "raw_counts": {"a": 1, "b": 1, "__unknown__": 1},
                "minimum_queries": 30, "missing_label": "__unknown__",
                "unsupported_cohorts_are_missing": True,
            }},
        }},
        "field_policy": "raw labels", "membership_policy": "metadata only",
        "checks": {"embedding_values_opened": False, "model_outputs_opened": False,
                   "scores_or_outcomes_opened": False},
    })
    return cohort, manifest, audit, labels, rows


def test_binds_role_axis_labels_and_preserves_unknown_as_missing(tmp_path):
    cohort, manifest, audit, labels, rows = _fixture(tmp_path)
    output = tmp_path / "binding.json"
    value = bind_labels(cohort_receipt_path=cohort, role_manifest_path=manifest,
                        role_audit_path=audit, role="dev_queries", dimension="field",
                        output_path=output)
    assert value["status"] == "complete"
    assert value["labels"]["path"] == str(labels.resolve())
    assert value["dev_role_path"] == str(rows.resolve())
    assert value["missing_label"] == "__unknown__"
    assert value["outcomes_opened"] is False
    assert value["outputs"][labels.name]["sha256"] == sha(labels)
    with pytest.raises(FileExistsError):
        bind_labels(cohort_receipt_path=cohort, role_manifest_path=manifest,
                    role_audit_path=audit, role="dev_queries", dimension="field",
                    output_path=output)


def test_rejects_labels_extracted_from_different_ordered_role(tmp_path):
    cohort, manifest, audit, _, rows = _fixture(tmp_path)
    # Same values/set but changed ordering and bytes: the role binding must fail.
    np.save(rows, np.array([9, 4, 12], dtype=np.int64))
    with pytest.raises(ValueError, match="selector or stable IDs|different ordered role"):
        bind_labels(cohort_receipt_path=cohort, role_manifest_path=manifest,
                    role_audit_path=audit, role="dev_queries", dimension="field",
                    output_path=tmp_path / "bad.json")


def test_rejects_unknown_dimensions_and_failed_audit(tmp_path):
    cohort, manifest, audit, _, _ = _fixture(tmp_path)
    with pytest.raises(ValueError, match="no dimension"):
        bind_labels(cohort_receipt_path=cohort, role_manifest_path=manifest,
                    role_audit_path=audit, role="dev_queries", dimension="year",
                    output_path=tmp_path / "unknown.json")
    failed = _json(tmp_path / "failed-audit.json", {
        "status": "failed", "failures": ["bad"], "manifest_id": "m1",
        "manifest_sha256": sha(manifest), "manifest_path": str(manifest.resolve()),
    })
    with pytest.raises(ValueError, match="role audit"):
        bind_labels(cohort_receipt_path=cohort, role_manifest_path=manifest,
                    role_audit_path=failed, role="dev_queries", dimension="field",
                    output_path=tmp_path / "failed.json")
