from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from experiments.benchmark_20261019.stage_remaining_2m_reports_v3 import (
    DATASETS,
    FREEZE,
    METHODS,
    ROOT,
    SIZE,
    PUBLIC_REFERENCES,
    PUBLIC_QUERY_ROLES,
    TEST_REFERENCES,
    dataset_config,
    read,
    reference_count,
    validate_lineage,
    validate_dimensions,
    validate_public_cell,
    validate_test_cell,
    build_public_cell_record,
    build_public_bundle_document,
    stage_test_request,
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
    review_panels, coordinate_panels, execution_panels = [], [], []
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
        coordinate_panels.append({"summary": summary_binding,
            "role_manifest": _bind(manifest_path), "fit": _bind(fit_path)})
        execution_panels.append({"summary": summary_binding,
            "output_arrays": {"recall": _bind(array_path)}})
    review_path = _write(tmp_path / "bundle-review.json",
                         {"status": "passed", "failures": [], "panels": review_panels})
    coordinate_path = _write(tmp_path / "coordinate-review.json",
                         {"status": "passed", "failures": [], "panels": coordinate_panels})
    for execution_panel in execution_panels:
        execution_panel["coordinate_review"] = _bind(coordinate_path)
        execution_panel["arithmetic_review"] = _bind(review_path)
    execution_path = _write(tmp_path / "execution-review.json",
                            {"status": "passed", "failures": [], "panels": execution_panels})
    cell = {"dataset": dataset, "method": method, "size": 2_000_000,
            "accepted_public_panels": 6, "public_review": str(review_path),
            "coordinate_review": str(coordinate_path),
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


def test_public_missing_coordinate_review_rejected(tmp_path):
    dataset, cell, manifest, manifest_path, manifest_sha = _public_fixture(tmp_path)
    cell.pop("coordinate_review")
    with pytest.raises(ValueError, match="arithmetic/coordinate/execution"):
        validate_public_cell(dataset, "U2-d", cell, manifest, manifest_path, manifest_sha)


def _test_closure_fixture(tmp_path: Path, *, method="U2-d", size="2m", panel_count=3,
                         bound_manifest_path: Path | None = None):
    dataset = "monet-clip"
    if bound_manifest_path is None:
        manifest_path = _write(tmp_path / "source-manifest.json", {"dataset_id": dataset,
            "manifest_id": "clip-manifest-v2"})
        manifest = {"dataset_id": dataset, "manifest_id": "clip-manifest-v2"}
    else:
        manifest_path = bound_manifest_path.resolve()
        manifest = read(manifest_path)
    panel_names = sorted(TEST_REFERENCES)[:panel_count]
    bundle_panels, execution_panels = [], []
    for index, panel in enumerate(panel_names):
        # The deliberately invalid summary bytes prove the stager uses only
        # accepted closure metadata and never opens sealed score summaries.
        summary_path = tmp_path / "sealed-opaque" / f"panel-{index}.json"
        summary_path.parent.mkdir(parents=True, exist_ok=True)
        summary_path.write_text("sealed payload must remain unopened\n")
        summary_bind = {"path": str(summary_path.resolve()), "sha256": hashlib.sha256(b"sealed").hexdigest()}
        array_path = summary_path.parent / "recall.npy"
        array_bind = {"path": str(array_path.resolve()), "sha256": hashlib.sha256(b"score array").hexdigest()}
        bundle_panels.append({"summary": summary_bind})
        config = {"dataset_id": dataset, "method": method,
            "training_rows": 2_000_000 if size == "2m" else 524_288,
            "query_role": "test_queries", "reference_panel": panel,
            "role_manifest_id": manifest["manifest_id"]}
        spec_obj = {"argv": [
            "python", "-m", "metrics", "--config", json.dumps(config),
            "--role-manifest", str(manifest_path.resolve())]}
        spec = _write(tmp_path / "specs" / f"panel-{index}.json", spec_obj)
        canonical_spec_sha = hashlib.sha256(json.dumps(spec_obj, sort_keys=True).encode()).hexdigest()
        receipt = _write(tmp_path / "receipts" / f"panel-{index}.json",
                         {"status": "complete", "returncode": 0, "spec_sha256": canonical_spec_sha})
        execution_panels.append({"summary": summary_bind, "output_arrays": {"recall": array_bind},
            "executions": [{"kind": "score", "spec": _bind(spec), "receipt": _bind(receipt)}]})
    review_path = _write(tmp_path / "test-bundle-review.json",
                         {"status": "passed", "failures": [], "panels": bundle_panels})
    coordinate_path = _write(tmp_path / "test-coordinate-review.json",
        {"status": "passed", "failures": [], "dataset": dataset, "method": method,
         "training_size": 2_000_000, "checked_files": {str(manifest_path.resolve()): _sha(manifest_path)},
         "panels": [{"panel": name} for name in panel_names]})
    for panel in execution_panels:
        panel["coordinate_review"] = _bind(coordinate_path)
        panel["arithmetic_review"] = _bind(review_path)
    execution_path = _write(tmp_path / "test-execution-review.json",
                            {"status": "passed", "failures": [], "panels": execution_panels})
    return dataset, {"dataset": dataset, "method": method, "size": 2_000_000,
        "accepted_test_panels": 3, "test_review": str(review_path),
        "test_execution_review": str(execution_path)}, manifest, manifest_path


def test_test_closure_staging_uses_metadata_without_opening_sealed_summaries(tmp_path):
    dataset, cell, manifest, manifest_path = _test_closure_fixture(tmp_path)
    path, _, panels = validate_test_cell(dataset, "U2-d", cell, manifest, manifest_path)
    assert path.name == "test-execution-review.json"
    assert len(panels) == 3
    assert {p["reference_panel"] for p in panels} == TEST_REFERENCES


@pytest.mark.parametrize("method,size,accepted,match", [
    ("N2", "2m", 3, "board cell dataset/method/training size mismatch"),
    ("U2-d", "512k", 3, "test score execution spec identity"),
    ("U2-d", "2m", 2, "expected exactly 3 reviewed panels"),
])
def test_test_closure_wrong_method_size_or_incomplete_panels_rejected(tmp_path, method, size, accepted, match):
    dataset, cell, manifest, manifest_path = _test_closure_fixture(tmp_path, method=method, size=size, panel_count=accepted)
    with pytest.raises(ValueError, match=match):
        validate_test_cell(dataset, "U2-d", cell, manifest, manifest_path)


def test_production_test_request_builder_emits_exact_cli_and_never_opens_sealed_payloads(tmp_path):
    dataset = "monet-clip"
    manifest_path = dataset_config(dataset)["manifest"].resolve()
    manifest = read(manifest_path)
    cells = []
    opaque_payloads = []
    for method in METHODS:
        ds, cell, returned_manifest, _, = _test_closure_fixture(
            tmp_path / method, method=method, bound_manifest_path=manifest_path)
        assert ds == dataset and returned_manifest["manifest_id"] == manifest["manifest_id"]
        cells.append(cell)
        opaque_payloads.extend((tmp_path / method).glob("sealed-opaque/*.json"))
    board = {"cells": cells}
    result = stage_test_request(dataset, board, tmp_path / "staged")
    spec = read(Path(result["report_spec"]["path"]))
    job = read(Path(result["scheduler_spec"]["path"]))
    request = read(Path(result["request"]["path"]))
    assert len(spec["scores"]) == 9
    assert {(x["method"], x["reference_panel"]) for x in spec["scores"]} == {
        (method, panel) for method in METHODS for panel in TEST_REFERENCES}
    assert job["argv"][-2] == "--spec"
    assert Path(job["argv"][-1]).resolve() == Path(result["report_spec"]["path"]).resolve()
    assert any("test_report_v2" in arg for arg in job["argv"])
    assert request["numerical_report_run"] is False
    assert result["sealed_summaries_or_arrays_opened"] is False
    assert all(path.read_text() == "sealed payload must remain unopened\n" for path in opaque_payloads)


def test_production_cohort_stager_cli_emits_frozen_consumer_binding(tmp_path, monkeypatch, capsys):
    from experiments.benchmark_20261019 import stage_remaining_2m_reports_v3 as stager
    from experiments.benchmark_20261019.test_cohort_report_v2 import validate_metadata_binding

    dataset = "monet-clip"
    paths = dataset_config(dataset)
    freeze = read(FREEZE)
    manifest, _, _, manifest_sha = validate_lineage(
        dataset, paths["manifest"], paths["audit"], paths["cohort"], freeze)
    base_spec_path = _write(tmp_path / "base-test-spec.json", {"schema": "fixture"})
    completion_path = _write(tmp_path / "base-completion.json", {
        "schema": "benchmark-test-report-completion-v1", "status": "complete",
        "dataset_id": dataset, "training_rows": SIZE,
        "role_manifest_path": str(paths["manifest"]), "role_manifest_sha256": manifest_sha,
        "role_audit_path": str(paths["audit"]), "role_audit_sha256": _sha(paths["audit"]),
        "cohort_axes": {axis: "pending_metadata_labels" for axis in freeze["cohorts"]["fields"][dataset]},
        "spec_path": str(base_spec_path), "spec_sha256": _sha(base_spec_path)})
    review_path = _write(tmp_path / "base-review.json", {
        "status": "passed", "failures": [], "reports": [{
            "dataset": dataset, "completion": _bind(completion_path),
            "status": "passed", "method_panels": 9}]})
    output_root = tmp_path / "cohort-stage"
    monkeypatch.setattr("sys.argv", ["stage_remaining_2m_reports_v3.py", "--dataset", dataset,
        "--output-root", str(output_root), "--stage-cohort-reports",
        "--base-completion", str(completion_path), "--base-review", str(review_path)])
    stager.main()
    result = json.loads(capsys.readouterr().out)[0]["cohorts"]
    assert len(result) == 1
    record = result[0]
    binding = read(Path(record["binding"]["path"]))
    spec = read(Path(record["report_spec"]["path"]))
    job = read(Path(record["scheduler_spec"]["path"]))
    request = read(Path(record["request"]["path"]))
    assert request["numerical_cohort_report_run"] is False
    assert job["argv"][-2] == "--spec"
    assert any("test_cohort_report_v2" in arg for arg in job["argv"])
    assert Path(job["argv"][-1]).resolve() == Path(record["report_spec"]["path"]).resolve()
    role_rows = Path(manifest["role_arrays"]["test_queries"])
    role_ids = Path(manifest["role_id_arrays"]["test_queries"])
    if not role_rows.is_absolute(): role_rows = paths["manifest"].parent / role_rows
    if not role_ids.is_absolute(): role_ids = paths["manifest"].parent / role_ids
    label_dimension = record["dimension"]
    label_binding = binding
    label_binding["labels"] = binding["labels"]
    checked = validate_metadata_binding(label_binding, dataset_id=dataset,
        dimension=label_dimension, manifest=manifest, manifest_path=paths["manifest"].resolve(),
        manifest_sha=manifest_sha, rows_path=role_rows.resolve(), ids_path=role_ids.resolve())
    assert checked["source_metadata_only_checks"]["scores_or_outcomes_opened"] is False
    assert spec["test_report_completion_path"] == str(completion_path.resolve())


def _captured_real_cells():
    path = ROOT / "reports/remaining-2m-report-staging-v2/fixtures/accepted-u2d-cells-v2.json"
    fixture = json.loads(path.read_text())
    assert fixture["schema"] == "accepted-u2d-2m-report-staging-fixture-v2"
    assert fixture["sealed_score_payloads_included"] is False
    return {item["dataset"]: item for item in fixture["cells"]}


@pytest.mark.parametrize("dataset", ["jina-multilingual", "monet-clip", "minilm-mix", "monet-dino-full"])
def test_real_accepted_u2d_public_reviews_bind_coordinate_arithmetic_execution_and_consumer(dataset, tmp_path):
    from experiments.benchmark_20261019 import run_method_comparison_report_v3 as consumer

    cell = _captured_real_cells()[dataset]
    paths = dataset_config(dataset)
    freeze = read(FREEZE)
    manifest, audit, cohort, manifest_sha = validate_lineage(
        dataset, paths["manifest"], paths["audit"], paths["cohort"], freeze)
    review, summaries = validate_public_cell(dataset, "U2-d", cell, manifest,
                                             paths["manifest"], manifest_sha)
    assert len(summaries) == 6
    cohort_axes = validate_dimensions(dataset, freeze, cohort)
    report_cell = build_public_cell_record(dataset, "U2-d", manifest, audit, cohort,
        paths["manifest"], paths["audit"], paths["cohort"], manifest_sha,
        cohort_axes, review, summaries)
    assert len(report_cell["panels"]) == 6
    report_bundle = build_public_bundle_document(dataset, manifest, paths["manifest"],
        [report_cell], set(TEST_REFERENCES))
    bundle_path = _write(tmp_path / f"{dataset}-u2d-production-bundle.json", report_bundle)
    registration = read(ROOT / "registrations/reporting-v1.json")
    checked_bundle, checked_registration, checked_cells = consumer.validate_bundle(bundle_path, load_values=False)
    assert checked_bundle["dataset_id"] == dataset
    assert checked_registration == registration
    checked = checked_cells[0]
    assert checked["cell"]["method"] == "U2-d"
    assert len(checked["panels"]) == 6
    assert {p["reference_panel"] for p in checked["cell"]["panels"]} == set(TEST_REFERENCES)


@pytest.mark.parametrize("dataset", ["jina-multilingual", "minilm-mix", "monet-dino-full"])
def test_real_accepted_test_closures_are_staged_from_execution_metadata_without_opening_payloads(dataset):
    cell = _captured_real_cells()[dataset]
    paths = dataset_config(dataset)
    manifest = read(paths["manifest"])
    execution_path, execution, panels = validate_test_cell(
        dataset, "U2-d", cell, manifest, paths["manifest"])
    assert len(panels) == 3
    assert {p["reference_panel"] for p in panels} == TEST_REFERENCES
    assert all(p["method"] == "U2-d" and p["summary_sha256"] for p in panels)
    assert execution_path.is_file() and execution["status"] == "passed"


@pytest.mark.parametrize("dataset", ["jina-multilingual", "monet-clip", "minilm-mix", "monet-dino-full"])
def test_real_cohort_receipts_match_frozen_cohort_consumer(dataset):
    from experiments.benchmark_20261019.test_cohort_report_v2 import validate_metadata_binding

    paths = dataset_config(dataset)
    freeze = read(FREEZE)
    manifest, _, cohort, manifest_sha = validate_lineage(
        dataset, paths["manifest"], paths["audit"], paths["cohort"], freeze)
    test_role = cohort["roles"]["test_queries"]
    manifest_path = paths["manifest"].resolve()
    rows_path = Path(manifest["role_arrays"]["test_queries"])
    ids_path = Path(manifest["role_id_arrays"]["test_queries"])
    if not rows_path.is_absolute():
        rows_path = manifest_path.parent / rows_path
    if not ids_path.is_absolute():
        ids_path = manifest_path.parent / ids_path
    rows_path, ids_path = rows_path.resolve(), ids_path.resolve()
    cohort_binding = {"source_cohort_receipt": {"path": str(paths["cohort"]),
                      "sha256": hashlib.sha256(paths["cohort"].read_bytes()).hexdigest()},
        "dev_role_path": str(rows_path), "dev_role_sha256": hashlib.sha256(rows_path.read_bytes()).hexdigest(),
        "ordered_ids_path": str(ids_path), "ordered_ids_sha256": hashlib.sha256(ids_path.read_bytes()).hexdigest()}
    for _, dimension in DATASETS[dataset]["dimensions"].items():
        cohort_binding["labels"] = test_role["dimensions"][dimension]["labels"]
        result = validate_metadata_binding(cohort_binding, dataset_id=dataset,
            dimension=dimension, manifest=manifest, manifest_path=manifest_path,
            manifest_sha=manifest_sha, rows_path=rows_path, ids_path=ids_path)
        assert result["source_metadata_only_checks"]["scores_or_outcomes_opened"] is False
