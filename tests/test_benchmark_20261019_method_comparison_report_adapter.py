import numpy as np
import pytest

from experiments.benchmark_20261019.method_comparison_report_adapter_v1 import (
    compare_six_budgets, fitted_vs_dev_descriptive_gap,
    registered_budget_columns, report_pair,
)


REG = {
    "schema": "benchmark-development-reporting-v1",
    "primary_budgets": [15, 250, 2000],
    "fraction_budgets": [0.0001, 0.001, 0.01],
    "uncertainty": {"bootstrap_replicates": 2000, "seed": 20261019, "paired": True},
    "cohorts": {"minimum_queries": 30},
}
LABELS = np.asarray(["B15", "B250", "B2000", "fraction_0.01pct",
                     "fraction_0.1pct", "fraction_1pct"])


def _result(method, values):
    values = np.asarray(values, dtype=np.float64)
    n, nb = values.shape
    coverage = np.full(n, 0.8)
    identity = {
        "method": method, "query_ids_sha256": "q", "reference_ids_set_sha256": "r",
        "truth_identity_sha256": "t", "map_dimensions": 2, "reference_count": 10000,
        "training_rows": 2000000, "reference_panel": "ref_train_2m",
        "query_role": "dev_queries",
    }
    return {
        "budget_labels": LABELS.copy(), "budgets": np.asarray([15, 250, 2000]),
        "recall": values, "coverage": coverage,
        "conditional_recall": values / coverage[:, None],
        "excluded_mass": 1.0 - coverage,
        "eligible_but_missed": coverage[:, None] - values,
        "rank_min_one_based": np.zeros((n, 4), dtype=np.int64),
        "rank_max_one_based": np.ones((n, 4), dtype=np.int64),
        "categories_15_250_2000_beyond_excluded": np.tile([.1, .2, .2, .3, .2], (n, 1)),
        "requested_budget_over_full_reference_count": np.full((n, nb), .01),
        "actual_budget_over_eligible_reference_count": np.full((n, nb), .01),
        "comparison_identity": identity,
    }


def test_registration_maps_primary_and_fraction_columns_without_rederiving_counts():
    mapped = registered_budget_columns(REG, LABELS)
    assert [x["score_label"] for x in mapped] == LABELS.tolist()
    assert [x["column"] for x in mapped] == list(range(6))
    assert [x["registration_value"] for x in mapped[3:]] == [0.0001, 0.001, 0.01]
    with pytest.raises(ValueError, match="differ from registration"):
        registered_budget_columns(REG, LABELS[[1, 0, 2, 3, 4, 5]])


def test_six_budget_comparison_uses_frozen_family_group_bootstrap():
    a = _result("N2", np.tile([.1, .2, .3, .15, .25, .35], (6, 1)))
    b = _result("U2-d", np.tile([.08, .18, .28, .13, .23, .33], (6, 1)))
    groups = np.asarray([10, 10, 20, 20, 30, 30])
    first = compare_six_budgets(a, b, REG, groups=groups)
    second = compare_six_budgets(a, b, REG, groups=groups)
    assert len(first) == 6
    assert [x["registered_budget"]["score_label"] for x in first] == LABELS.tolist()
    assert all(x["uncertainty"]["resampling_unit"] == "family" for x in first)
    assert all(x["uncertainty"]["bootstrap_replicates"] == 2000 for x in first)
    assert [x["paired_difference"]["ci95_percentile"] for x in first] == [
        x["paired_difference"]["ci95_percentile"] for x in second]
    assert all(x["paired_difference_percentage_points"]["mean_difference"] == pytest.approx(2.0)
               for x in first)


def test_pair_report_includes_absolute_summaries_and_no_winner_claim():
    a = _result("N2", np.tile([.1, .2, .3, .15, .25, .35], (4, 1)))
    b = _result("U2-d", np.tile([.08, .18, .28, .13, .23, .33], (4, 1)))
    report = report_pair(a, b, REG, groups=np.asarray([1, 1, 2, 2]))
    assert set(report["method_a_absolute"]["budgets"]) == set(LABELS.tolist())
    assert len(report["paired_comparisons"]) == 6
    assert report["claims"]["winner_selection"] is False
    assert "conditional on trained models and fixed references" in report["claims"]["interval"]


def test_fitted_vs_dev_gap_is_explicitly_descriptive():
    dev = _result("N2", np.tile([.1, .2, .3, .15, .25, .35], (4, 1)))
    fitted = _result("N2", np.tile([.2, .3, .4, .25, .35, .45], (3, 1)))
    dev["comparison_identity"]["query_role"] = "dev_queries"
    fitted["comparison_identity"]["query_role"] = "fitted_train_prefix4096"
    rows = fitted_vs_dev_descriptive_gap(dev, fitted)
    assert len(rows) == 6
    assert all(row["interpretation"] == "descriptive_only; distinct query populations" for row in rows)
    assert rows[0]["fitted_minus_dev_percentage_points"] == pytest.approx(10.0)
