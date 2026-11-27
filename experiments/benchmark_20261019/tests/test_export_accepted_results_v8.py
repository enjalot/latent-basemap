from __future__ import annotations

import csv
import copy
import hashlib
import json
from pathlib import Path

import pytest

from experiments.benchmark_20261019.export_accepted_results_v8 import (
    SCORE_LABELS,
    _accepted_report_intervals,
    build_export,
    write_export,
)


def _json(path: Path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    path.write_bytes(payload)
    return {"path": str(path), "sha256": hashlib.sha256(payload).hexdigest()}


def _summary(root: Path, *, method: str, query_role: str, ref_panel: str,
             dataset: str, size: int, manifest_ref: dict, test_refs=None):
    canonical = {
        "ref-train-512k": [({"role": "train_512k", "rows": size})],
        "ref-heldout-1m": [({"role": "ref_heldout", "rows": 1_000_000})],
        "train-union-proj-3x": [({"role": "train_512k", "rows": size}),
                                 ({"role": "proj_1m", "rows": 1_048_576})],
    }[ref_panel]
    ref_count = sum(role["rows"] for role in canonical)
    summary = {
        "comparison_identity": {
            "map_dimensions": 2,
            "method": method,
            "training_rows": size,
            "query_role": query_role,
            "reference_panel": ref_panel,
            "reference_count": ref_count,
            "truth_identity_sha256": f"truth-{method}-{query_role}-{ref_panel}",
        },
        "identity": {"config": {"user": {
            "dataset_id": dataset,
            "method": method,
            "training_rows": size,
            "query_role": query_role,
            "reference_panel": ref_panel,
        }}},
        "source_role_identity": {
            "manifest_path": manifest_ref["path"],
            "manifest_sha256": manifest_ref["sha256"],
            "reference_roles": canonical,
        },
        "score": {
            "queries": 4096,
            "mean_coverage": 0.9,
            "mean_excluded_mass": 0.05,
            "budgets": {label: {
                "mean_recall": 0.3,
                "mean_conditional_recall_query_mean": 0.4,
                "mean_conditional_recall_mass_weighted": 0.5,
                "mean_requested_B_over_full_reference_count": 0.1,
                "mean_actual_B_over_eligible_reference_count": 0.2,
            } for label in SCORE_LABELS},
        },
        "arrays": {"recall": "recall.npy", "rank_min_one_based": "rank_min_one_based.npy"},
    }
    if test_refs:
        summary["test_gate"] = test_refs["gate_ref"]
        summary["test_inference_receipt"] = test_refs["inference_ref"]
    return _json(root / f"summary-{method}-{query_role}-{ref_panel}.json", summary)


def _panel(root: Path, summary_ref: dict, *, is_test=False):
    coordinate = _json(root / f"coord-{Path(summary_ref['path']).stem}.json", {"status": "passed", "failures": []})
    arithmetic = _json(root / f"arith-{Path(summary_ref['path']).stem}.json", {"status": "passed", "failures": []})
    panel = {
        "summary": summary_ref,
        "coordinate_review": coordinate,
        "arithmetic_review": arithmetic,
        "output_arrays": {"recall": {"path": str(root / "scores.npy"), "sha256": "a" * 64}},
        "executions": [],
    }
    if is_test:
        witness = _json(root / f"witness-{Path(summary_ref['path']).stem}.json", {
            "status": "passed", "score_summary_path": summary_ref["path"],
            "score_summary_sha256": summary_ref["sha256"],
        })
        panel.pop("output_arrays")
        panel["witness"] = witness
    return panel


def _fixture(tmp_path: Path):
    root = tmp_path / "evidence"
    dataset, target, other, size = "fixture-dataset", "N2", "U2-d", 524_288
    registration_cells = [{"dataset": dataset, "method": target, "training_size": size}]
    review_cells = [{"dataset": dataset, "method": target, "size": size,
                     "status": "dev_checked", "note": "accepted evidence present"}]
    for i in range(87):
        ds, method, n = f"pending-{i}", f"M{i}", 2_000_000
        registration_cells.append({"dataset": ds, "method": method, "training_size": n})
        review_cells.append({"dataset": ds, "method": method, "size": n, "status": "planned"})

    manifest_ref = _json(root / "manifest.json", {
        "dataset_id": dataset,
        "role_sizes": {"train_512k": size},
    })
    ref_names = ("ref-train-512k", "ref-heldout-1m", "train-union-proj-3x")
    public_panels, test_panels = [], []
    for method in (target, other):
        for role in ("dev_queries", "fitted_train_prefix4096"):
            for ref_panel in ref_names:
                summary_ref = _summary(root, method=method, query_role=role,
                                       ref_panel=ref_panel, dataset=dataset, size=size,
                                       manifest_ref=manifest_ref)
                public_panels.append(_panel(root, summary_ref))
        for ref_panel in ref_names:
            grant_id = f"grant-{method}-{ref_panel}"
            context = {"method": method, "reference_panel": ref_panel, "training_size": size}
            gate_path = root / f"gate-{grant_id}.json"
            inference_path = root / f"inference-{grant_id}.json"
            query_ids = f"ids-{grant_id}"
            selector = f"selector-{grant_id}"
            inference_ref = _json(inference_path, {
                "status": "complete", "dataset": dataset, "method": method,
                "training_size": size,
            })
            grant = {
                "id": grant_id, "dataset": dataset, "context": context, "purpose": "score",
                "role_manifest": manifest_ref,
                "query_ids": {"sha256": query_ids},
                "query_selector": {"sha256": selector},
                "artifacts": {"coordinate_receipt": inference_ref},
            }
            gate_ref = _json(gate_path, {"status": "authorized", "grants": [grant]})
            # Summary gate refs carry their own explicit values and hashes, as
            # the production score summary does.
            gate_ref.update({
                "grant_id": grant_id, "dataset": dataset, "purpose": "score",
                "context": context, "role_manifest_sha256": manifest_ref["sha256"],
                "test_query_ids_sha256": query_ids,
                "test_query_selector_sha256": selector,
            })
            summary_ref = _summary(root, method=method, query_role="test_queries",
                                   ref_panel=ref_panel, dataset=dataset, size=size,
                                   manifest_ref=manifest_ref,
                                   test_refs={"gate_ref": gate_ref, "inference_ref": inference_ref})
            test_panels.append(_panel(root, summary_ref, is_test=True))

    # An accepted development report uses the real nested report schema and
    # provides absolute plus paired interval rows across the six budgets.
    result = {
        "candidate": target,
        "control": other,
        "query_role": "dev_queries",
        "reference_panel": ref_names[0],
        "cohort_dimension": "source_collection",
        "cohort": "fixture",
        "report": {
            "method_a_absolute": {"budgets": {label: {
                "absolute_mean_ci95_percentile": [0.2, 0.4]} for label in SCORE_LABELS}},
            "method_b_absolute": {"budgets": {label: {
                "absolute_mean_ci95_percentile": [0.1, 0.3]} for label in SCORE_LABELS}},
            "paired_comparisons": [{
                "method_a": target, "method_b": other,
                "registered_budget": {"score_label": label},
                "comparison_identity": {"query_ids_sha256": "queries"},
                "paired_difference_percentage_points": {"ci95_percentile": [-1.0, 2.0]},
                "cohort_comparisons": [{
                    "status": "scored", "cohort": "fixture",
                    "effect": {"paired_difference_percentage_points": {"ci95_percentile": [-2.0, 3.0]}},
                }],
            } for label in SCORE_LABELS],
        },
    }
    duplicate_pooled = copy.deepcopy(result)
    duplicate_pooled["cohort_dimension"] = "source_register"
    duplicate_pooled["cohort"] = "another-cohort"
    report_ref = _json(root / "report.json", {"comparison_results": [result, duplicate_pooled]})
    report_review_ref = _json(root / "report-review.json", {"status": "passed", "failures": [], "report": report_ref})
    test_closure_ref = _json(root / "test-closure.json", {"status": "passed", "failures": [], "panels": test_panels})
    public_closure_ref = _json(root / "public-shared-closure.json", {"status": "passed", "failures": [],
                                                                      "panels": public_panels})
    review_cells[0].update({
        "public_execution_review": public_closure_ref["path"],
        "test_review": test_closure_ref["path"],
        "development_report_review": report_review_ref["path"],
    })
    reviews_path = root / "reviews.json"
    registration_path = root / "registration.json"
    _json(reviews_path, {"cells": review_cells, "review_receipts": []})
    _json(registration_path, {"cells": registration_cells})
    return (json.loads(reviews_path.read_text()), json.loads(registration_path.read_text()),
            reviews_path, registration_path)


def _build(tmp_path):
    reviews, registration, reviews_path, registration_path = _fixture(tmp_path)
    return build_export(
        reviews, registration, reviews_path=reviews_path,
        reviews_sha256=hashlib.sha256(reviews_path.read_bytes()).hexdigest(),
        registration_path=registration_path,
        registration_sha256=hashlib.sha256(registration_path.read_bytes()).hexdigest(),
    )


def test_filters_shared_closures_and_preserves_all_intervals(tmp_path):
    result = _build(tmp_path)
    assert result["matrix"]["registered_cell_count"] == 88
    assert len(result["score_rows"]) == (6 + 3) * len(SCORE_LABELS)
    assert {row["panel_kind"] for row in result["score_rows"]} == {"public", "test"}
    assert len(result["accepted_report_intervals"]) == 24
    assert any(row.get("comparison_method_a") == "N2" for row in result["accepted_report_intervals"])
    absolute = [r for r in result["accepted_report_intervals"] if r["metric"] == "absolute_mean_recall"]
    assert all(r["cohort_dimension"] == "pooled" and r["cohort"] == "__all__" for r in absolute)
    assert len(absolute) == 6
    paired = [r for r in result["accepted_report_intervals"]
              if r["metric"] == "paired_difference_percentage_points"]
    assert len([r for r in paired if r["cohort"] == "__all__"]) == 6
    assert all(row["claim_scope"] == "pilot_only" for row in result["score_rows"])


def test_rejects_missing_explicit_dataset_identity(tmp_path):
    with pytest.raises(ValueError, match="dataset identity is absent"):
        _build_from_existing(tmp_path)


def _build_from_existing(tmp_path):
    # Rebuild fixture then mutate the first summary before its closure is
    # re-bound. This helper is intentionally narrow and makes the failure path
    # independent of stale-hash rejection.
    reviews, registration, rp, mp = _fixture(tmp_path)
    cell = reviews["cells"][0]
    closure_path = Path(cell["public_execution_review"])
    closure = json.loads(closure_path.read_text())
    panel = closure["panels"][0]
    summary_path = Path(panel["summary"]["path"])
    summary = json.loads(summary_path.read_text())
    del summary["identity"]["config"]["user"]["dataset_id"]
    summary_path.write_text(json.dumps(summary, sort_keys=True, separators=(",", ":")))
    panel["summary"]["sha256"] = hashlib.sha256(summary_path.read_bytes()).hexdigest()
    closure_path.write_text(json.dumps(closure, sort_keys=True, separators=(",", ":")))
    reviews_path = rp
    return build_export(reviews, registration, reviews_path=reviews_path,
                        reviews_sha256=hashlib.sha256(rp.read_bytes()).hexdigest(),
                        registration_path=mp,
                        registration_sha256=hashlib.sha256(mp.read_bytes()).hexdigest())


def test_rejects_duplicate_matrix_rows(tmp_path):
    reviews, registration, rp, mp = _fixture(tmp_path)
    registration["cells"][1] = registration["cells"][0]
    with pytest.raises(ValueError, match="one-to-one"):
        build_export(reviews, registration, reviews_path=rp,
                     reviews_sha256=hashlib.sha256(rp.read_bytes()).hexdigest(),
                     registration_path=mp,
                     registration_sha256=hashlib.sha256(mp.read_bytes()).hexdigest())


def test_rejects_unmatched_test_gate_context(tmp_path):
    reviews, registration, rp, mp = _fixture(tmp_path)
    closure = json.loads(Path(reviews["cells"][0]["test_review"]).read_text())
    summary_path = Path(closure["panels"][0]["summary"]["path"])
    summary = json.loads(summary_path.read_text())
    summary["test_gate"]["context"]["method"] = "other"
    summary_path.write_text(json.dumps(summary, sort_keys=True, separators=(",", ":")))
    closure["panels"][0]["summary"]["sha256"] = hashlib.sha256(summary_path.read_bytes()).hexdigest()
    Path(reviews["cells"][0]["test_review"]).write_text(json.dumps(closure, sort_keys=True, separators=(",", ":")))
    with pytest.raises(ValueError, match="grant purpose/context"):
        build_export(reviews, registration, reviews_path=rp,
                     reviews_sha256=hashlib.sha256(rp.read_bytes()).hexdigest(),
                     registration_path=mp,
                     registration_sha256=hashlib.sha256(mp.read_bytes()).hexdigest())


def test_csv_uses_union_schema_and_keeps_paired_columns(tmp_path):
    result = _build(tmp_path)
    out = tmp_path / "out"
    write_export(result, out, reviews_source=Path(result["source_snapshot"]["path"]),
                 reviews_start_sha=result["source_snapshot"]["sha256"])
    with (out / "accepted-report-intervals.csv").open(newline="", encoding="utf-8") as stream:
        fields = next(csv.reader(stream))
    assert "comparison_method_a" in fields
    assert "comparison_method_b" in fields
    assert "root_review_path" in fields


def test_copied_production_json_shapes_are_present():
    fixture_path = Path(__file__).parent / "fixtures" / "accepted-results-real-shapes-v2.json"
    fixture = json.loads(fixture_path.read_text(encoding="utf-8"))
    assert fixture["provenance"]["copied_without_score_array_payloads"] is True
    assert len(fixture["shared_public_examples"]) == 2
    assert {x["comparison_identity"]["method"] for x in fixture["shared_public_examples"]} == {"N2", "U2-d"}
    gate = fixture["sealed_gate_example"]["gate_file"]
    assert gate["status"] == "authorized" and len(gate["grants"]) == 1
    report = fixture["accepted_report_example"]["comparison_result"]["report"]
    assert "budgets" in report["method_a_absolute"]
    assert "paired_difference_percentage_points" in report["paired_comparisons"][0]


def test_output_dir_is_never_overwritten(tmp_path):
    result = _build(tmp_path)
    out = tmp_path / "out"
    out.mkdir()
    with pytest.raises(FileExistsError):
        write_export(result, out, reviews_source=Path(result["source_snapshot"]["path"]),
                     reviews_start_sha=result["source_snapshot"]["sha256"])


def test_legacy_accepted_bundle_exports_summary_without_claiming_array_hashes(tmp_path):
    result = _build(tmp_path)
    test_panels = [row for row in result["evidence_inventory"] if row["panel_kind"] == "test"]
    assert len(test_panels) == 3
    array_evidence = [entry for panel in test_panels
                      for entry in panel["coordinate_arithmetic_and_array_bindings"]
                      if entry["kind"] == "score_array_inventory"]
    assert len(array_evidence) == 3
    assert all(item["availability"] == "unavailable" and "array_names_from_summary" in item
               for item in array_evidence)
    assert all(any(x["kind"] == "scalar_witness" for x in panel["coordinate_arithmetic_and_array_bindings"])
               for panel in test_panels)


def test_legacy_bundle_without_summary_bound_witness_is_rejected(tmp_path):
    reviews, registration, rp, mp = _fixture(tmp_path)
    closure_path = Path(reviews["cells"][0]["test_review"])
    closure = json.loads(closure_path.read_text())
    closure["panels"][0].pop("witness")
    closure_path.write_text(json.dumps(closure, sort_keys=True, separators=(",", ":")))
    with pytest.raises(ValueError, match="lacks bound scalar witness"):
        build_export(reviews, registration, reviews_path=rp,
                     reviews_sha256=hashlib.sha256(rp.read_bytes()).hexdigest(),
                     registration_path=mp,
                     registration_sha256=hashlib.sha256(mp.read_bytes()).hexdigest())


def test_execution_panel_uses_exact_nested_bundle_and_score_receipt(tmp_path):
    reviews, registration, rp, mp = _fixture(tmp_path)
    cell = reviews["cells"][0]
    closure_path = Path(cell["test_review"])
    closure = json.loads(closure_path.read_text())
    panel = closure["panels"][0]
    summary_ref = panel["summary"]
    arithmetic_ref = panel["arithmetic_review"]
    witness_ref = panel["witness"]
    arrays = {"recall": {"path": str(tmp_path / "scores.npy"), "sha256": "b" * 64}}
    bundle_ref = _json(tmp_path / "combined-bundle.json", {
        "status": "passed", "failures": [],
        "panels": [{"summary": summary_ref, "arithmetic": arithmetic_ref,
                    "witness": witness_ref, "score_array_files": arrays}],
    })
    receipt_ref = _json(tmp_path / "score-receipt.json", {
        "status": "complete", "returncode": 0, "expected_outputs": [summary_ref["path"]],
    })
    spec_ref = _json(tmp_path / "score-spec.json", {"argv": ["fixture"]})
    panel.pop("arithmetic_review")
    panel.pop("coordinate_review")
    panel.pop("witness")
    panel.pop("output_arrays", None)
    panel["arithmetic_and_witness_review"] = bundle_ref
    panel["score_execution"] = {"receipt": receipt_ref, "spec": spec_ref}
    closure_path.write_text(json.dumps(closure, sort_keys=True, separators=(",", ":")))
    result = build_export(reviews, registration, reviews_path=rp,
                          reviews_sha256=hashlib.sha256(rp.read_bytes()).hexdigest(),
                          registration_path=mp,
                          registration_sha256=hashlib.sha256(mp.read_bytes()).hexdigest())
    exported = next(panel for panel in result["evidence_inventory"]
                    if panel["panel_kind"] == "test" and panel["reference_panel"] == "ref-train-512k")
    kinds = {item["kind"] for item in exported["coordinate_arithmetic_and_array_bindings"]}
    assert "accepted_arithmetic_witness_bundle" in kinds
    assert "score_execution_receipt" in kinds
    assert "score_array:recall" in kinds


def test_paired_effect_is_emitted_only_for_candidate(tmp_path):
    reviews, _, _, _ = _fixture(tmp_path)
    target = reviews["cells"][0]
    candidate = _accepted_report_intervals(target, ("fixture-dataset", 524_288, "N2"))
    control = _accepted_report_intervals(target, ("fixture-dataset", 524_288, "U2-d"))
    candidate_paired = [r for r in candidate if r["metric"] == "paired_difference_percentage_points"]
    control_paired = [r for r in control if r["metric"] == "paired_difference_percentage_points"]
    assert len(candidate_paired) == 24
    assert not control_paired
    assert {(r["comparison_method_a"], r["comparison_method_b"]) for r in candidate_paired} == {("N2", "U2-d")}


def test_rejects_reference_count_mismatch(tmp_path):
    reviews, registration, rp, mp = _fixture(tmp_path)
    closure_path = Path(reviews["cells"][0]["public_execution_review"])
    closure = json.loads(closure_path.read_text())
    summary_path = Path(closure["panels"][0]["summary"]["path"])
    summary = json.loads(summary_path.read_text())
    summary["comparison_identity"]["reference_count"] += 1
    summary_path.write_text(json.dumps(summary, sort_keys=True, separators=(",", ":")))
    closure["panels"][0]["summary"]["sha256"] = hashlib.sha256(summary_path.read_bytes()).hexdigest()
    closure_path.write_text(json.dumps(closure, sort_keys=True, separators=(",", ":")))
    with pytest.raises(ValueError, match="does not match source reference role rows"):
        build_export(reviews, registration, reviews_path=rp,
                     reviews_sha256=hashlib.sha256(rp.read_bytes()).hexdigest(),
                     registration_path=mp,
                     registration_sha256=hashlib.sha256(mp.read_bytes()).hexdigest())


def test_rejects_invalid_query_role_reference_panel_pair(tmp_path):
    reviews, registration, rp, mp = _fixture(tmp_path)
    closure_path = Path(reviews["cells"][0]["public_execution_review"])
    closure = json.loads(closure_path.read_text())
    summary_path = Path(closure["panels"][0]["summary"]["path"])
    summary = json.loads(summary_path.read_text())
    summary["comparison_identity"]["query_role"] = "test_queries"
    summary["identity"]["config"]["user"]["query_role"] = "test_queries"
    summary_path.write_text(json.dumps(summary, sort_keys=True, separators=(",", ":")))
    closure["panels"][0]["summary"]["sha256"] = hashlib.sha256(summary_path.read_bytes()).hexdigest()
    closure_path.write_text(json.dumps(closure, sort_keys=True, separators=(",", ":")))
    with pytest.raises(ValueError, match="public execution closure contains test queries"):
        build_export(reviews, registration, reviews_path=rp,
                     reviews_sha256=hashlib.sha256(rp.read_bytes()).hexdigest(),
                     registration_path=mp,
                     registration_sha256=hashlib.sha256(mp.read_bytes()).hexdigest())


def test_combined_witness_requires_exact_summary_path_and_hash(tmp_path):
    reviews, registration, rp, mp = _fixture(tmp_path)
    cell = reviews["cells"][0]
    closure_path = Path(cell["test_review"])
    closure = json.loads(closure_path.read_text())
    panel = closure["panels"][0]
    summary_ref = panel["summary"]
    summary = json.loads(Path(summary_ref["path"]).read_text())
    summary["evidence_variant"] = "same-comparison-identity-different-summary-bytes"
    other_summary_ref = _json(tmp_path / "different-summary.json", summary)
    witness_ref = _json(tmp_path / "identity-only-witness.json", {
        "status": "passed",
        "comparison_identity": summary["comparison_identity"],
        "inputs": {"score_summary": other_summary_ref},
    })
    arithmetic_ref = panel.pop("arithmetic_review")
    panel.pop("coordinate_review")
    panel.pop("witness")
    panel.pop("output_arrays", None)
    arrays = {"recall": {"path": str(tmp_path / "scores.npy"), "sha256": "c" * 64}}
    bundle_ref = _json(tmp_path / "combined-bundle.json", {
        "status": "passed", "failures": [],
        "panels": [{"summary": summary_ref, "arithmetic": arithmetic_ref,
                    "witness": witness_ref, "score_array_files": arrays}],
    })
    receipt_ref = _json(tmp_path / "score-receipt.json", {
        "status": "complete", "returncode": 0, "expected_outputs": [summary_ref["path"]],
    })
    spec_ref = _json(tmp_path / "score-spec.json", {"argv": ["fixture"]})
    panel["arithmetic_and_witness_review"] = bundle_ref
    panel["score_execution"] = {"receipt": receipt_ref, "spec": spec_ref}
    closure_path.write_text(json.dumps(closure, sort_keys=True, separators=(",", ":")))
    with pytest.raises(ValueError, match="exact accepted summary bytes"):
        build_export(reviews, registration, reviews_path=rp,
                     reviews_sha256=hashlib.sha256(rp.read_bytes()).hexdigest(),
                     registration_path=mp,
                     registration_sha256=hashlib.sha256(mp.read_bytes()).hexdigest())


def test_combined_witness_input_summary_exact_binding_passes(tmp_path):
    reviews, registration, rp, mp = _fixture(tmp_path)
    cell = reviews["cells"][0]
    closure_path = Path(cell["test_review"])
    closure = json.loads(closure_path.read_text())
    panel = closure["panels"][0]
    summary_ref = panel["summary"]
    summary = json.loads(Path(summary_ref["path"]).read_text())
    witness_ref = _json(tmp_path / "input-bound-witness.json", {
        "status": "passed",
        "comparison_identity": summary["comparison_identity"],
        "inputs": {"score_summary": summary_ref},
    })
    arithmetic_ref = panel.pop("arithmetic_review")
    panel.pop("coordinate_review")
    panel.pop("witness")
    panel.pop("output_arrays", None)
    arrays = {"recall": {"path": str(tmp_path / "scores.npy"), "sha256": "d" * 64}}
    bundle_ref = _json(tmp_path / "combined-bundle.json", {
        "status": "passed", "failures": [],
        "panels": [{"summary": summary_ref, "arithmetic": arithmetic_ref,
                    "witness": witness_ref, "score_array_files": arrays}],
    })
    receipt_ref = _json(tmp_path / "score-receipt.json", {
        "status": "complete", "returncode": 0, "expected_outputs": [summary_ref["path"]],
    })
    spec_ref = _json(tmp_path / "score-spec.json", {"argv": ["fixture"]})
    panel["arithmetic_and_witness_review"] = bundle_ref
    panel["score_execution"] = {"receipt": receipt_ref, "spec": spec_ref}
    closure_path.write_text(json.dumps(closure, sort_keys=True, separators=(",", ":")))
    result = build_export(reviews, registration, reviews_path=rp,
                          reviews_sha256=hashlib.sha256(rp.read_bytes()).hexdigest(),
                          registration_path=mp,
                          registration_sha256=hashlib.sha256(mp.read_bytes()).hexdigest())
    assert len(result["score_rows"]) == 9 * len(SCORE_LABELS)


def test_historical_completions_and_numerical_reviews_join_exactly(tmp_path):
    reviews, registration, rp, mp = _fixture(tmp_path)
    cell = reviews["cells"][0]
    manifest = _json(tmp_path / "manifest-history.json", {"dataset_id": "fixture-dataset"})
    methods = ("N2", "U2-d", "U2-n60")
    intervals = {label: {"absolute_recall_ci95_family_bootstrap": [0.1, 0.2]}
                 for label in SCORE_LABELS}
    pooled_scores, cohort_scores = {}, {}
    pooled_pairs, cohort_pairs = [], []
    for method in methods:
        pooled_scores[method] = _json(tmp_path / f"pooled-{method}.json", {
            "dataset_id": "fixture-dataset", "training_rows": 524_288,
            "method": method, "query_role": "test_queries",
            "reference_panel": "ref-train-512k", "budgets": intervals,
        })
        cohort_scores[method] = _json(tmp_path / f"cohort-{method}.json", {
            "dataset_id": "fixture-dataset", "training_rows": 524_288,
            "method": method, "query_role": "test_queries",
            "reference_panel": "ref-train-512k", "cohort_dimension": "source_register",
            "cohorts": [{"status": "scored", "cohort": "fixture",
                         "absolute_recall_ci95_family_bootstrap": {
                             label: [0.1, 0.2] for label in SCORE_LABELS}}],
        })
        for label in SCORE_LABELS:
            budget = {"B15": 15, "B250": 250, "B2000": 2000,
                      "fraction_0.01pct": 0.0001, "fraction_0.1pct": 0.001,
                      "fraction_1pct": 0.01}[label]
            pooled_pairs.append({"method_a": "N2", "method_b": "U2-d", "budget": budget,
                "query_role": "test_queries", "reference_panel": "ref-train-512k",
                "paired_difference_percentage_points": {"ci95_percentile": [-1.0, 1.0]}})
            cohort_pairs.append({"method_a": "N2", "method_b": "U2-d", "budget": budget,
                "query_role": "test_queries", "reference_panel": "ref-train-512k",
                "cohort_comparisons": [{"status": "scored", "cohort": "fixture",
                    "effect": {"paired_difference_percentage_points": {"ci95_percentile": [-2.0, 2.0]}}}]})
    pooled_pairs_ref = _json(tmp_path / "pooled-pairs.json", pooled_pairs)
    cohort_pairs_ref = _json(tmp_path / "cohort-pairs.json", cohort_pairs)
    pooled_completion_ref = _json(tmp_path / "pooled-completion.json", {
        "schema": "benchmark-test-report-completion-v1", "status": "complete",
        "dataset_id": "fixture-dataset", "training_rows": 524_288,
        "role_manifest_path": manifest["path"], "role_manifest_sha256": manifest["sha256"],
        "paired_comparisons_path": pooled_pairs_ref["path"],
        "paired_comparisons_sha256": pooled_pairs_ref["sha256"], "scores": pooled_scores})
    cohort_completion_ref = _json(tmp_path / "cohort-completion.json", {
        "schema": "benchmark-test-cohort-report-completion-v1", "status": "complete",
        "dataset_id": "fixture-dataset", "training_rows": 524_288,
        "cohort_dimension": "source_register", "reports": cohort_scores,
        "paired_cohort_comparisons": cohort_pairs_ref})
    pooled_review_ref = _json(tmp_path / "pooled-numerical-review.json", {
        "schema": "manager-test-report-review-v1", "status": "passed", "failures": [],
        "reports": [{"status": "passed", "completion": pooled_completion_ref}]})
    cohort_review_ref = _json(tmp_path / "cohort-numerical-review.json", {
        "schema": "manager-test-cohort-report-review-v1", "status": "passed", "failures": [],
        "reports": [{"status": "passed", "completion": cohort_completion_ref}]})
    closure_ref = _json(tmp_path / "historical-completion-closure.json", {
        "schema": "manager-test-report-execution-closure-v1", "status": "passed",
        "failures": [], "dataset": "fixture-dataset", "training_rows": 524_288,
        "completions": [pooled_completion_ref, cohort_completion_ref],
        "numerical_reviews": [pooled_review_ref, cohort_review_ref]})
    cell["test_report_execution_review"] = closure_ref["path"]
    result = build_export(reviews, registration, reviews_path=rp,
                          reviews_sha256=hashlib.sha256(rp.read_bytes()).hexdigest(),
                          registration_path=mp,
                          registration_sha256=hashlib.sha256(mp.read_bytes()).hexdigest())
    rows = [row for row in result["accepted_report_intervals"]
            if row["source"].startswith("accepted_test") and row["dataset"] == "fixture-dataset"
            and row["training_rows"] == 524_288 and row["method"] == "N2"]
    assert len(rows) == 24
    assert {row["metric"] for row in rows} == {
        "absolute_mean_recall", "paired_difference_percentage_points"}
    assert {row["source"] for row in rows} == {
        "accepted_test_report", "accepted_test_cohort_report"}
    assert all(row["root_review_path"] == closure_ref["path"] for row in rows)
    assert len({(r["metric"], r["cohort_dimension"], r["cohort"], r["budget_label"])
                for r in rows}) == len(rows)
