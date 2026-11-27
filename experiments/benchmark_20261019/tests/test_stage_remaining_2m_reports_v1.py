from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from experiments.benchmark_20261019.stage_remaining_2m_reports_v1 import (
    PUBLIC_REFERENCES,
    PUBLIC_QUERY_ROLES,
    TEST_REFERENCES,
    validate_dimensions,
    validate_public_cell,
    validate_test_cell,
)


def _write(path: Path, obj) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, sort_keys=True) + "\n")
    return path


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _bind(path: Path) -> dict[str, str]:
    return {"path": str(path.resolve()), "sha256": _sha(path)}


def _public_fixture(tmp_path: Path, *, method="U2-d", rows=2_000_000,
                    manifest_sha_override=None, panel_count=6):
    dataset = "monet-clip"
    manifest_path = _write(tmp_path / "manifest.json", {"manifest_id": "m-clip"})
    manifest_sha = _sha(manifest_path)
    fit_path = _write(tmp_path / "fit.json", {"status": "complete"})
    review_panels, execution_panels = [], []
    keys = [(role, ref) for role in sorted(PUBLIC_QUERY_ROLES)
            for ref in sorted(PUBLIC_REFERENCES)][:panel_count]
    for index, (role, ref) in enumerate(keys):
        summary_path = tmp_path / "scores" / str(index) / "summary.json"
        source_sha = manifest_sha if manifest_sha_override is None else manifest_sha_override
        summary = {
            "comparison_identity": {"training_rows": rows, "method": method,
                                    "query_role": role, "reference_panel": ref},
            "identity": {"config": {"user": {"dataset_id": dataset,
                "fit_receipt": str(fit_path), "fit_receipt_sha256": _sha(fit_path)}}},
            "source_role_identity": {"manifest_id": "m-clip",
                                     "manifest_path": str(manifest_path),
                                     "manifest_sha256": source_sha},
        }
        _write(summary_path, summary)
        array_path = _write(summary_path.parent / "recall.npy", {"synthetic": True})
        summary_binding = _bind(summary_path)
        review_panels.append({"summary": summary_binding})
        execution_panels.append({"summary": summary_binding,
            "output_arrays": {"recall": _bind(array_path)}})
    review_path = _write(tmp_path / "bundle-review.json",
                         {"status": "passed", "failures": [], "panels": review_panels})
    execution_path = _write(tmp_path / "execution-review.json",
                            {"status": "passed", "failures": [], "panels": execution_panels})
    cell = {"dataset": dataset, "method": method, "size": 2_000_000,
            "accepted_public_panels": 6, "public_review": str(review_path),
            "public_execution_review": str(execution_path)}
    manifest = {"manifest_id": "m-clip"}
    return dataset, cell, manifest, manifest_path, manifest_sha


@pytest.mark.parametrize("dataset,axes,dimensions", [
    ("jina-multilingual", ["language", "original corpus source"],
     {"language": {}, "original_corpus": {}}),
    ("jina-multilingual", ["language", "original corpus source"],
     {"language": {}, "original_corpus": {}, "source_register": {}}),
])
def test_required_axes_accept_registered_jina_axes_and_optional_source_register(dataset, axes, dimensions):
    freeze = {"cohorts": {"fields": {dataset: axes}}}
    cohort = {"roles": {"dev_queries": {"dimensions": dimensions}}}
    assert validate_dimensions(dataset, freeze, cohort) == {
        "language": "language", "original corpus source": "original_corpus"}


@pytest.mark.parametrize("axes,dimensions", [
    (["language"], {"language": {}, "original_corpus": {}}),
    (["language", "language"], {"language": {}, "original_corpus": {}}),
    (["language", "original corpus source"], {"language": {}, "source_register": {}}),
    (["language", "original corpus source"], {"language": {}, "original_corpus": {}, "other": {}}),
])
def test_missing_duplicate_or_unknown_jina_axis_rejected(axes, dimensions):
    freeze = {"cohorts": {"fields": {"jina-multilingual": axes}}}
    cohort = {"roles": {"dev_queries": {"dimensions": dimensions}}}
    with pytest.raises(ValueError):
        validate_dimensions("jina-multilingual", freeze, cohort)


def test_public_grid_accepts_exact_reviewed_method_and_manifest(tmp_path):
    dataset, cell, manifest, manifest_path, manifest_sha = _public_fixture(tmp_path)
    review, summaries = validate_public_cell(dataset, "U2-d", cell, manifest,
                                             manifest_path, manifest_sha)
    assert len(summaries) == 6
    assert len({(x["query_role"], x["reference_panel"]) for x in summaries}) == 6


@pytest.mark.parametrize("field,value,match", [
    ("method", "N2", "method/training size mismatch"),
    ("size", 524_288, "method/training size mismatch"),
])
def test_public_wrong_method_or_size_rejected(tmp_path, field, value, match):
    dataset, cell, manifest, manifest_path, manifest_sha = _public_fixture(tmp_path)
    cell[field] = value
    with pytest.raises(ValueError, match=match):
        validate_public_cell(dataset, "U2-d", cell, manifest, manifest_path, manifest_sha)


def test_public_manifest_sha_mismatch_rejected(tmp_path):
    dataset, cell, manifest, manifest_path, manifest_sha = _public_fixture(
        tmp_path, manifest_sha_override="f" * 64)
    with pytest.raises(ValueError, match="public score identity mismatch"):
        validate_public_cell(dataset, "U2-d", cell, manifest, manifest_path, manifest_sha)


def test_public_incomplete_panel_set_rejected(tmp_path):
    dataset, cell, manifest, manifest_path, manifest_sha = _public_fixture(tmp_path, panel_count=5)
    cell["accepted_public_panels"] = 5
    with pytest.raises(ValueError, match="public panels incomplete"):
        validate_public_cell(dataset, "U2-d", cell, manifest, manifest_path, manifest_sha)


def _test_closure_fixture(tmp_path: Path, *, method="U2-d", size="2m", panel_count=3):
    dataset = "monet-clip"
    panel_names = sorted(TEST_REFERENCES)[:panel_count]
    bundle_panels, execution_panels = [], []
    for index, panel in enumerate(panel_names):
        # The deliberately invalid summary bytes prove the stager uses only
        # accepted closure metadata and never opens sealed score summaries.
        summary_path = tmp_path / "scores-test-v2" / dataset / size / method / panel / "summary.json"
        summary_path.parent.mkdir(parents=True, exist_ok=True)
        summary_path.write_text("sealed payload must remain unopened\n")
        summary_bind = {"path": str(summary_path.resolve()), "sha256": hashlib.sha256(b"sealed").hexdigest()}
        array_path = summary_path.parent / "recall.npy"
        array_bind = {"path": str(array_path.resolve()), "sha256": hashlib.sha256(b"score array").hexdigest()}
        bundle_panels.append({"summary": summary_bind})
        execution_panels.append({"summary": summary_bind, "output_arrays": {"recall": array_bind}})
    review_path = _write(tmp_path / "test-bundle-review.json",
                         {"status": "passed", "failures": [], "panels": bundle_panels})
    execution_path = _write(tmp_path / "test-execution-review.json",
                            {"status": "passed", "failures": [], "panels": execution_panels})
    return dataset, {"dataset": dataset, "method": method, "size": 2_000_000,
        "accepted_test_panels": 3, "test_review": str(review_path),
        "test_execution_review": str(execution_path)}


def test_test_closure_staging_uses_metadata_without_opening_sealed_summaries(tmp_path):
    dataset, cell = _test_closure_fixture(tmp_path)
    path, _, panels = validate_test_cell(dataset, "U2-d", cell)
    assert path.name == "test-execution-review.json"
    assert len(panels) == 3
    assert {p["reference_panel"] for p in panels} == TEST_REFERENCES


@pytest.mark.parametrize("method,size,accepted,match", [
    ("N2", "2m", 3, "board cell dataset/method/training size mismatch"),
    ("U2-d", "512k", 3, "path identity mismatch"),
    ("U2-d", "2m", 2, "expected exactly 3 reviewed panels"),
])
def test_test_closure_wrong_method_size_or_incomplete_panels_rejected(tmp_path, method, size, accepted, match):
    dataset, cell = _test_closure_fixture(tmp_path, method=method, size=size, panel_count=accepted)
    with pytest.raises(ValueError, match=match):
        validate_test_cell(dataset, "U2-d", cell)
