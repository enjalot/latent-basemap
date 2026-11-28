from pathlib import Path

import numpy as np
import pytest

from experiments.benchmark_20261019.method_comparison_report_adapter_v2 import (
    compare_six_budgets, fitted_vs_dev_descriptive_gap, preflight_score_metadata,
    report_pair,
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


def _result(method, values, role="dev_queries", truth_suffix="dev"):
    values = np.asarray(values, dtype=np.float64)
    n, nb = values.shape
    coverage = np.full(n, 0.8)
    identity = {
        "method": method, "query_ids_sha256": "query-" + role,
        "reference_ids_set_sha256": "ref", "truth_identity_sha256": "truth-" + truth_suffix,
        "map_dimensions": 2, "reference_count": 10000, "training_rows": 2000000,
        "reference_panel": "ref_train_2m", "query_role": role,
    }
    m = n * 15
    return {
        "dataset_id": "openalex-denseon", "model_identity_sha256": "a" * 64,
        "budget_labels": LABELS.copy(), "budgets": np.asarray([15, 250, 2000]),
        "recall": values, "coverage": coverage,
        "conditional_recall": values / coverage[:, None],
        "excluded_mass": 1.0 - coverage,
        "eligible_but_missed": coverage[:, None] - values,
        "rank_min_one_based": np.zeros(m, dtype=np.int64),
        "rank_max_one_based": np.ones(m, dtype=np.int64),
        "truth_offsets": np.arange(n + 1, dtype=np.int64) * 15,
        "truth_ids": np.arange(m, dtype=np.int64),
        "truth_weights": np.ones(m, dtype=np.float64),
        "categories_15_250_2000_beyond_excluded": np.tile([.1, .2, .2, .3, .2], (n, 1)),
        "requested_budget_over_full_reference_count": np.full((n, nb), .01),
        "actual_budget_over_eligible_reference_count": np.full((n, nb), .01),
        "comparison_identity": identity,
    }


def test_ragged_truth_members_are_not_mistaken_for_query_rows():
    a = _result("N2", np.tile([.1, .2, .3, .15, .25, .35], (4, 1)))
    b = _result("U2-d", np.tile([.08, .18, .28, .13, .23, .33], (4, 1)))
    assert len(compare_six_budgets(a, b, REG, groups=np.asarray([1, 1, 2, 2]))) == 6
    a["rank_min_one_based"] = np.zeros(5)
    with pytest.raises(ValueError, match="ragged truth members"):
        compare_six_budgets(a, b, REG)


def test_distinct_truth_identities_are_allowed_for_fitted_descriptive_gap():
    dev = _result("N2", np.tile([.1, .2, .3, .15, .25, .35], (4, 1)), truth_suffix="dev")
    fitted = _result("N2", np.tile([.2, .3, .4, .25, .35, .45], (3, 1)),
                     role="fitted_train_prefix4096", truth_suffix="fitted")
    rows = fitted_vs_dev_descriptive_gap(dev, fitted)
    assert len(rows) == 6
    assert rows[0]["fitted_minus_dev_percentage_points"] == pytest.approx(10.0)
    fitted["model_identity_sha256"] = "different-model"
    with pytest.raises(ValueError, match="model identity"):
        fitted_vs_dev_descriptive_gap(dev, fitted)
    dev["model_identity_sha256"] = fitted["model_identity_sha256"] = None
    with pytest.raises(ValueError, match="nonempty model_identity_sha256"):
        fitted_vs_dev_descriptive_gap(dev, fitted)
    dev["model_identity_sha256"] = fitted["model_identity_sha256"] = "a" * 64
    dev["dataset_id"] = fitted["dataset_id"] = ""
    with pytest.raises(ValueError, match="dataset_id"):
        fitted_vs_dev_descriptive_gap(dev, fitted)


def test_absolute_intervals_use_frozen_bootstrap_and_supported_cohorts():
    a = _result("N2", np.tile([.1, .2, .3, .15, .25, .35], (60, 1)))
    b = _result("U2-d", np.tile([.08, .18, .28, .13, .23, .33], (60, 1)))
    groups = np.repeat(np.arange(20), 3)
    cohorts = np.asarray(["a"] * 30 + ["b"] * 30)
    pair = report_pair(a, b, REG, groups=groups, cohort_labels=cohorts)
    first = pair["method_a_absolute"]["budgets"]["B15"]
    assert first["absolute_bootstrap"]["resampling_unit"] == "family"
    assert len(first["absolute_mean_ci95_percentile"]) == 2
    cohort = pair["method_a_absolute"]["cohorts"]
    assert {x["cohort"] for x in cohort} == {"a", "b"}
    assert all(len(x["absolute_budget_intervals"]) == 6 for x in cohort)
    assert all(x["absolute_budget_intervals"]["B15"]["resampling_unit"] == "family" for x in cohort)


def test_real_accepted_openalex_n2_headers_match_ragged_schema():
    root = Path("/data2/latent-basemap-research/benchmark-20261019")
    base = root / "scores-rowwise-v2/openalex-denseon/2m/N2-v2"
    paths = [base / q / panel / "summary.json"
             for q in ("dev_queries", "fitted_train_prefix4096")
             for panel in ("ref_train_2m", "ref_heldout_1000000", "train_union_proj_3x_2m")]
    got = preflight_score_metadata(
        paths,
        bundle_review_path=root / "reports/score-reviews/openalex-rowwise2m-N2-dev-fitted-bundle-review-v2.json",
        execution_review_path=root / "reports/score-reviews/openalex-rowwise2m-N2-public-score-manager-execution-closure-v2.json",
        registration=REG,
    )
    assert len(got) == 6
    assert all(x["query_count"] == 4096 for x in got)
    assert all(x["array_headers"]["truth_offsets"]["shape"] == [4097] for x in got)
    assert all(x["array_headers"]["rank_min_one_based"]["shape"] == [61440] for x in got[:5])
    assert got[-1]["array_headers"]["rank_min_one_based"]["shape"] == [61441]
