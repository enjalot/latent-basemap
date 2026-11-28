import hashlib
import json
from pathlib import Path

import pytest

from experiments.benchmark_20261019.export_accepted_results_v1 import (
    SCORE_LABELS,
    build_export,
    write_export,
)


def _put_json(path: Path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, sort_keys=True) + "\n", encoding="utf-8")
    return {"path": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


def _fixture(tmp_path: Path):
    root = tmp_path / "evidence"
    reg_cells = []
    rev_cells = []
    for i in range(88):
        ds, method, size = f"d{i // 11}", f"M{i % 11}", 524288 if i < 44 else 2000000
        cell = {"dataset": ds, "method": method, "training_size": size}
        reg_cells.append(cell)
        rev_cells.append({"dataset": ds, "method": method, "size": size,
                          "status": "planned", "note": "pending"})

    key = ("d0", 524288, "M0")
    summary = {
        "comparison_identity": {"dataset": key[0], "method": key[2], "training_rows": key[1],
                                "map_dimensions": 2, "query_role": "dev_queries",
                                "reference_panel": "ref_train", "reference_count": 524288},
        "identity": {"dataset_id": key[0]},
        "score": {"queries": 4096, "mean_coverage": 0.75, "mean_excluded_mass": 0.1,
                  "budgets": {label: {"mean_recall": ix / 10,
                                      "mean_conditional_recall_query_mean": ix / 10,
                                      "mean_conditional_recall_mass_weighted": ix / 10,
                                      "mean_requested_B_over_full_reference_count": ix / 100,
                                      "mean_actual_B_over_eligible_reference_count": ix / 100}
                              for ix, label in enumerate(SCORE_LABELS)}}
    }
    summary_ref = _put_json(root / "summary.json", summary)
    coord_ref = _put_json(root / "coordinate.json", {"status": "passed", "failures": []})
    arith_ref = _put_json(root / "arithmetic.json", {"status": "passed", "failures": []})
    array = root / "scores.npy"
    array.write_bytes(b"reviewed-array-placeholder")
    array_ref = {"path": str(array), "sha256": hashlib.sha256(array.read_bytes()).hexdigest()}
    panel = {"summary": summary_ref, "coordinate_review": coord_ref,
             "arithmetic_review": arith_ref,
             "output_arrays": {"recall": array_ref},
             "executions": []}
    closure_ref = _put_json(root / "public-closure.json", {"status": "passed", "failures": [],
                                                          "panels": [panel]})
    rev_cells[0].update({"status": "dev_checked", "note": "passed",
                         "public_execution_review": closure_ref["path"]})
    reviews = {"cells": rev_cells, "review_receipts": []}
    registration = {"cells": reg_cells}
    reviews_path = root / "reviews.json"
    registration_path = root / "registration.json"
    _put_json(reviews_path, reviews)
    _put_json(registration_path, registration)
    return reviews, registration, reviews_path, registration_path, root / "summary.json"


def test_exports_only_reviewed_panel_and_six_budgets(tmp_path):
    reviews, registration, rp, mp, _ = _fixture(tmp_path)
    result = build_export(reviews, registration, reviews_path=rp,
                          reviews_sha256=hashlib.sha256(rp.read_bytes()).hexdigest(),
                          registration_path=mp,
                          registration_sha256=hashlib.sha256(mp.read_bytes()).hexdigest())
    assert result["matrix"]["registered_cell_count"] == 88
    assert len(result["score_rows"]) == 6
    assert all(row["claim_scope"] == "pilot_only" for row in result["score_rows"])
    assert all(row["accepted_interval_available"] is False for row in result["score_rows"])
    assert result["accepted_report_intervals"] == []
    assert all(row["budget_label"] in SCORE_LABELS for row in result["score_rows"])


def test_refuses_mismatched_matrix(tmp_path):
    reviews, registration, rp, mp, _ = _fixture(tmp_path)
    registration["cells"].pop()
    with pytest.raises(ValueError, match="88 cells"):
        build_export(reviews, registration, reviews_path=rp,
                     reviews_sha256=hashlib.sha256(rp.read_bytes()).hexdigest(),
                     registration_path=mp,
                     registration_sha256=hashlib.sha256(mp.read_bytes()).hexdigest())


def test_refuses_summary_hash_mismatch(tmp_path):
    reviews, registration, rp, mp, summary_path = _fixture(tmp_path)
    summary_path.write_text(summary_path.read_text(encoding="utf-8") + " ", encoding="utf-8")
    with pytest.raises(ValueError, match="SHA256 mismatch"):
        build_export(reviews, registration, reviews_path=rp,
                     reviews_sha256=hashlib.sha256(rp.read_bytes()).hexdigest(),
                     registration_path=mp,
                     registration_sha256=hashlib.sha256(mp.read_bytes()).hexdigest())


def test_output_dir_is_never_overwritten(tmp_path):
    reviews, registration, rp, mp, _ = _fixture(tmp_path)
    result = build_export(reviews, registration, reviews_path=rp,
                          reviews_sha256=hashlib.sha256(rp.read_bytes()).hexdigest(),
                          registration_path=mp,
                          registration_sha256=hashlib.sha256(mp.read_bytes()).hexdigest())
    out = tmp_path / "out"
    out.mkdir()
    with pytest.raises(FileExistsError):
        write_export(result, out, reviews_source=rp,
                     reviews_start_sha=hashlib.sha256(rp.read_bytes()).hexdigest())
