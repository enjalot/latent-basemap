from __future__ import annotations

import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import pytest

from experiments.benchmark_20261019.plot_accepted_results_v4 import (
    DATASETS,
    METHODS,
    REFERENCES,
    _view_figure,
    build_lookup,
    load_admitted_export,
)


def _write(path: Path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, sort_keys=True, separators=(",", ":")) + "\n")
    return {"path": str(path.resolve()), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


def test_fixed_registered_layout_includes_unavailable_dataset_and_method_cells():
    row = {"dataset": "openalex-denseon", "training_rows": 2_000_000, "method": "N2",
           "panel_kind": "public", "query_role": "dev_queries", "reference_panel": "ref-train-2m",
           "reference_count": 2_000_000, "budget_label": "B250", "budget_value": 250,
           "dimension": 2, "mean_recall": 0.12}
    interval = {"dataset": "openalex-denseon", "training_rows": 2_000_000, "method": "N2",
                "query_role": "dev_queries", "reference_panel": "ref_train_2m",
                "reference_count": 2_000_000, "budget_label": "B250", "metric": "absolute_mean_recall",
                "cohort_dimension": "pooled", "cohort": "__all__", "lower": 0.08, "upper": 0.19,
                "report_sha256": "a" * 64}
    rows, intervals, aliases = build_lookup({"score_rows": [row], "accepted_report_intervals": [interval]})
    key = ("development", "openalex-denseon", "ref_train_2m", "N2")
    assert rows[key]["mean_recall"] == 0.12
    assert intervals[key][:2] == (0.08, 0.19)
    assert aliases["score_row_count"] == aliases["interval_count"] == 1
    fig = _view_figure("development", rows, intervals, "2026-10-20")
    assert len(fig.axes) == len(DATASETS) * len(REFERENCES)
    unavailable = [text.get_text() for text in fig.axes[0].texts
                   if text.get_text() == "unavailable"]
    assert len(unavailable) == 2
    assert METHODS == ("N2", "U2-d", "U2-n60")
    assert len(REFERENCES) == 3


def test_conflicting_reference_alias_scores_fail_closed():
    base = {"dataset": "openalex-denseon", "training_rows": 2_000_000, "method": "N2",
            "panel_kind": "public", "query_role": "dev_queries", "reference_count": 2_000_000,
            "budget_label": "B250", "budget_value": 250, "dimension": 2}
    rows = [dict(base, reference_panel="ref-train-2m", mean_recall=0.1),
            dict(base, reference_panel="ref_train_2m", mean_recall=0.2)]
    with pytest.raises(ValueError, match="conflicting score aliases"):
        build_lookup({"score_rows": rows, "accepted_report_intervals": []})


def test_conflicting_interval_aliases_fail_closed():
    base = {"dataset": "openalex-denseon", "training_rows": 2_000_000, "method": "N2",
            "query_role": "dev_queries", "reference_count": 2_000_000, "budget_label": "B250",
            "metric": "absolute_mean_recall", "cohort_dimension": "pooled", "cohort": "__all__"}
    score = dict(base, panel_kind="public", reference_panel="ref_train_2m", mean_recall=0.1,
                 budget_value=250, dimension=2)
    ci_a = dict(base, reference_panel="ref-train-2m", lower=0.05, upper=0.2, report_sha256="a")
    ci_b = dict(base, reference_panel="ref_train_2m", lower=0.06, upper=0.2, report_sha256="b")
    with pytest.raises(ValueError, match="conflicting accepted interval aliases"):
        build_lookup({"score_rows": [score], "accepted_report_intervals": [ci_a, ci_b]})


def _make_admission(tmp_path, export_schema):
    export_path = tmp_path / "accepted-results.json"
    export = _write(export_path, {"schema": export_schema,
        "source_snapshot": {"sha256": "s"}, "registration": {"registered_cells": 88},
        "score_rows": [], "accepted_report_intervals": []})
    copy = _write(tmp_path / "copy-review.json", {"status": "passed"})
    admission_path = tmp_path / "admission.json"
    _write(admission_path, {
        "schema": "manager-accepted-export-publication-admission-v1", "status": "passed",
        "failures": [], "copy_review": copy,
        "source_snapshot": {"sha256": "s"}, "artifacts": [export]})
    return export_path, admission_path


@pytest.mark.parametrize("schema", [
    "latent-basemap-accepted-results-export-v7",
    "latent-basemap-accepted-results-export-v8",
])
def test_admitted_v7_and_v8_sources_load(schema, tmp_path):
    export_path, admission_path = _make_admission(tmp_path, schema)
    loaded, _ = load_admitted_export(export_path, admission_path)
    assert loaded["schema"] == schema


def test_unknown_schema_and_snapshot_mismatch_rejected(tmp_path):
    export_path, admission_path = _make_admission(
        tmp_path, "latent-basemap-accepted-results-export-v9")
    with pytest.raises(ValueError, match="unsupported admitted export schema"):
        load_admitted_export(export_path, admission_path)
    export_path.write_text(json.dumps({
        "schema": "latent-basemap-accepted-results-export-v8",
        "source_snapshot": {"sha256": "different"},
        "registration": {"registered_cells": 88},
    }))
    # Rebind the changed export bytes in the admission so the snapshot check is the failing gate.
    admission = json.loads(admission_path.read_text())
    admission["artifacts"] = [_write(export_path, json.loads(export_path.read_text()))]
    _write(admission_path, admission)
    with pytest.raises(ValueError, match="board snapshot differs"):
        load_admitted_export(export_path, admission_path)


def test_conflicting_export_path_or_failed_copy_review_rejected(tmp_path):
    export_path, admission_path = _make_admission(
        tmp_path, "latent-basemap-accepted-results-export-v8")
    admission = json.loads(admission_path.read_text())
    admission["artifacts"].append(admission["artifacts"][0])
    _write(admission_path, admission)
    with pytest.raises(ValueError, match="not uniquely listed"):
        load_admitted_export(export_path, admission_path)


def test_failed_copy_review_is_rejected(tmp_path):
    export_path, admission_path = _make_admission(
        tmp_path, "latent-basemap-accepted-results-export-v8")
    admission = json.loads(admission_path.read_text())
    copy_ref = admission["copy_review"]
    copy_path = Path(copy_ref["path"])
    copy_ref.update(_write(copy_path, {"status": "failed", "failures": ["mismatch"]}))
    _write(admission_path, admission)
    with pytest.raises(ValueError, match="copy review did not pass"):
        load_admitted_export(export_path, admission_path)


def test_plot_numeric_functions_are_unchanged_from_v3():
    import ast
    from pathlib import Path
    base = Path(__file__).resolve().parents[1]
    def selected(path):
        tree = ast.parse(path.read_text())
        names = {"canonical_reference", "_same_value", "build_lookup", "_view_figure"}
        return {node.name: ast.dump(node, include_attributes=False)
                for node in tree.body if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
                and node.name in names}
    assert selected(base / "plot_accepted_results_v3.py") == selected(base / "plot_accepted_results_v4.py")
