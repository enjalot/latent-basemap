from __future__ import annotations

import hashlib
import json
from pathlib import Path

from experiments.benchmark_20261019.audit_wiki_fineweb2m_completion_v3 import (
    diagnostics_binding,
    reviewed_panel_identities,
)


def put(path: Path, value: dict) -> dict[str, str]:
    path.write_text(json.dumps(value, sort_keys=True) + "\n")
    return {"path": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


def test_cell_level_execution_closure_binds_diagnostic_and_reviewer(tmp_path: Path):
    dataset, method, rows = "minilm-wikipedia-en", "U2-n60", 2_000_000
    output_ref = put(tmp_path / "diagnostic.json", {
        "status": "complete", "dataset_id": dataset, "method": method,
        "training_rows": rows,
    })
    producer_ref = put(tmp_path / "producer-receipt.json", {
        "status": "complete", "returncode": 0, "expected_outputs": [output_ref["path"]],
    })
    producer_spec = put(tmp_path / "producer-spec.json", {
        "id": "test-producer", "argv": ["--spec", "/tmp/input.json"],
    })
    review = put(tmp_path / "independent-review.json", {
        "status": "passed", "failures": [], "reviews": [{
            "dataset_id": dataset, "method": method, "training_rows": rows,
            "input": output_ref,
            "execution_review": {"job": producer_ref, "job_spec": producer_spec},
        }],
    })
    closure = put(tmp_path / "closure.json", {
        "status": "passed", "failures": [], "cells": [{
            "dataset_id": dataset, "method": method, "training_rows": rows,
            "diagnostic_output": output_ref,
            "independent_review": review,
            "producer_execution_receipt": producer_ref,
        }],
    })
    result = diagnostics_binding({
        "diagnostics_review": review["path"],
        "diagnostics_execution_review": closure["path"],
    }, method, dataset)
    assert result["passed"]


def test_cell_closure_rejects_different_independent_review(tmp_path: Path):
    dataset, method = "jina-fineweb-en", "N2"
    output_ref = put(tmp_path / "diagnostic.json", {
        "status": "complete", "dataset_id": dataset, "method": method,
        "training_rows": 2_000_000,
    })
    producer_ref = put(tmp_path / "producer-receipt.json", {"status": "complete"})
    producer_spec = put(tmp_path / "producer-spec.json", {"id": "test"})
    review = put(tmp_path / "review.json", {
        "status": "passed", "failures": [], "reviews": [{
            "dataset_id": dataset, "method": method, "training_rows": 2_000_000,
            "input": output_ref,
            "execution_review": {"job": producer_ref, "job_spec": producer_spec},
        }],
    })
    other_review = put(tmp_path / "other-review.json", {"status": "passed", "failures": []})
    closure = put(tmp_path / "closure.json", {
        "status": "passed", "failures": [], "cells": [{
            "dataset_id": dataset, "method": method,
            "diagnostic_output": output_ref,
            "independent_review": other_review,
            "producer_execution_receipt": producer_ref,
        }],
    })
    result = diagnostics_binding({
        "diagnostics_review": review["path"],
        "diagnostics_execution_review": closure["path"],
    }, method, dataset)
    assert not result["passed"]
    assert "closure_does_not_bind_independent_review" in result["failures"]


def test_source_role_manifest_hash_is_required_and_config_hash_is_optional(tmp_path: Path):
    dataset, method = "minilm-wikipedia-en", "N2"
    manifest = put(tmp_path / "manifest.json", {
        "dataset_id": dataset, "manifest_id": "m-123",
    })
    fit = put(tmp_path / "fit-receipt.json", {"status": "complete", "training_rows": 2_000_000})
    counts = {
        "ref_train_2m": 2_000_000,
        "ref_heldout_1000000": 1_000_000,
        "train_union_proj_3x_2m": 6_000_000,
    }
    panels = []
    for role in ("dev_queries", "fitted_train_prefix4096"):
        for panel, count in counts.items():
            summary = {
                "identity": {"config": {"user": {
                    "dataset_id": dataset, "method": method, "training_rows": 2_000_000,
                    "dimension": 2, "role_manifest_id": "m-123",
                    "fit_receipt": fit["path"], "fit_receipt_sha256": fit["sha256"],
                }}},
                "source_role_identity": {
                    "manifest_path": manifest["path"], "manifest_sha256": manifest["sha256"],
                    "manifest_id": "m-123",
                },
                "comparison_identity": {
                    "method": method, "training_rows": 2_000_000, "map_dimensions": 2,
                    "query_role": role, "reference_panel": panel, "reference_count": count,
                },
            }
            summary_ref = put(tmp_path / f"{role}-{panel}.json", summary)
            panels.append({"summary": summary_ref})
    review = put(tmp_path / "bundle-review.json", {"status": "passed", "failures": [], "panels": panels})
    expected_manifest = manifest
    result = reviewed_panel_identities(
        review["path"], review["sha256"], method=method, panel_kind="public",
        expected_dataset=dataset, expected_manifest=expected_manifest,
        expected_fit_receipt=fit,
    )
    assert result["passed"]
    summary_path = Path(panels[0]["summary"]["path"])
    summary = json.loads(summary_path.read_text())
    summary["identity"]["config"]["user"]["role_manifest_sha256"] = "0" * 64
    summary_path.write_text(json.dumps(summary, sort_keys=True) + "\n")
    panels[0]["summary"]["sha256"] = hashlib.sha256(summary_path.read_bytes()).hexdigest()
    bad_review = put(tmp_path / "bad-bundle-review.json", {
        "status": "passed", "failures": [], "panels": panels,
    })
    rejected = reviewed_panel_identities(
        bad_review["path"], bad_review["sha256"], method=method, panel_kind="public",
        expected_dataset=dataset, expected_manifest=expected_manifest,
        expected_fit_receipt=fit,
    )
    assert not rejected["passed"]
    assert any(not x["manifest_identity_passed"] for x in rejected["identities"])


def test_diagnostic_closure_rejects_wrong_output_and_producer_bindings(tmp_path: Path):
    dataset, method = "jina-fineweb-en", "U2-d"
    output_ref = put(tmp_path / "diagnostic.json", {
        "status": "complete", "dataset_id": dataset, "method": method,
        "training_rows": 2_000_000,
    })
    other_output = put(tmp_path / "other-diagnostic.json", {
        "status": "complete", "dataset_id": dataset, "method": method,
        "training_rows": 2_000_000,
    })
    producer_ref = put(tmp_path / "producer-receipt.json", {"status": "complete"})
    other_producer = put(tmp_path / "other-producer-receipt.json", {"status": "complete"})
    producer_spec = put(tmp_path / "producer-spec.json", {"id": "test"})
    review = put(tmp_path / "review.json", {
        "status": "passed", "failures": [], "reviews": [{
            "dataset_id": dataset, "method": method, "training_rows": 2_000_000,
            "input": output_ref,
            "execution_review": {"job": producer_ref, "job_spec": producer_spec},
        }],
    })
    for suffix, cell_output, cell_producer in (
        ("wrong-output", other_output, producer_ref),
        ("wrong-producer", output_ref, other_producer),
    ):
        closure = put(tmp_path / f"{suffix}.json", {
            "status": "passed", "failures": [], "cells": [{
                "dataset_id": dataset, "method": method, "training_rows": 2_000_000,
                "diagnostic_output": cell_output,
                "independent_review": review,
                "producer_execution_receipt": cell_producer,
            }],
        })
        result = diagnostics_binding({
            "diagnostics_review": review["path"],
            "diagnostics_execution_review": closure["path"],
        }, method, dataset)
        assert not result["passed"]
        assert "producer_output_not_linked_by_execution_closure" in result["failures"]


def test_panel_identity_rejects_missing_dataset_512k_and_mismatched_fit(tmp_path: Path):
    dataset, method = "minilm-wikipedia-en", "N2"
    manifest = put(tmp_path / "manifest.json", {"dataset_id": dataset, "manifest_id": "m-1"})
    fit = put(tmp_path / "fit.json", {"status": "complete", "training_rows": 2_000_000})
    bad_fit = put(tmp_path / "bad-fit.json", {"status": "complete", "training_rows": 2_000_000})
    counts = {
        "ref_train_2m": 2_000_000,
        "ref_heldout_1000000": 1_000_000,
        "train_union_proj_3x_2m": 6_000_000,
    }
    for case in ("missing_dataset", "wrong_dataset", "wrong_training_rows", "wrong_fit_receipt"):
        panel_refs = []
        for role in ("dev_queries", "fitted_train_prefix4096"):
            for panel, count in counts.items():
                user = {
                    "dataset_id": dataset, "method": method, "training_rows": 2_000_000,
                    "dimension": 2, "role_manifest_id": "m-1",
                    "fit_receipt": fit["path"], "fit_receipt_sha256": fit["sha256"],
                }
                comparison = {
                    "method": method, "training_rows": 2_000_000, "map_dimensions": 2,
                    "query_role": role, "reference_panel": panel, "reference_count": count,
                }
                if case == "missing_dataset":
                    user.pop("dataset_id")
                elif case == "wrong_dataset":
                    user["dataset_id"] = "jina-fineweb-en"
                elif case == "wrong_training_rows":
                    user["training_rows"] = 524_288
                    comparison["training_rows"] = 524_288
                elif case == "wrong_fit_receipt":
                    user["fit_receipt"] = bad_fit["path"]
                    user["fit_receipt_sha256"] = bad_fit["sha256"]
                summary = {
                    "identity": {"config": {"user": user}},
                    "source_role_identity": {
                        "manifest_path": manifest["path"], "manifest_sha256": manifest["sha256"],
                        "manifest_id": "m-1",
                    },
                    "comparison_identity": comparison,
                }
                summary_ref = put(tmp_path / f"{case}-{role}-{panel}.json", summary)
                panel_refs.append({"summary": summary_ref})
        review = put(tmp_path / f"{case}-review.json", {
            "status": "passed", "failures": [], "panels": panel_refs,
        })
        result = reviewed_panel_identities(
            review["path"], review["sha256"], method=method, panel_kind="public",
            expected_dataset=dataset, expected_manifest=manifest,
            expected_fit_receipt=fit,
        )
        assert not result["passed"], case
