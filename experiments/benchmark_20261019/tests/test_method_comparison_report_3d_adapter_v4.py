import numpy as np
import pytest

from experiments.benchmark_20261019.method_comparison_report_3d_adapter_v4 import (
    validate_pair_identity,
    validate_registered_bundle,
)
from experiments.benchmark_20261019.run_method_comparison_report_3d_v5 import (
    validate_report_shape,
)


def result(
    method,
    dims=3,
    *,
    train=2_000_000,
    query_role="dev_queries",
    query_sha="q",
    truth_sha="truth",
    panel="ref_train_2m",
):
    n = 4
    budgets = 6
    identity = {
        "method": method,
        "map_dimensions": dims,
        "training_rows": train,
        "query_role": query_role,
        "query_ids_sha256": query_sha,
        "reference_panel": panel,
        "reference_count": 2_000_000,
        "reference_ids_set_sha256": "refs",
        "truth_identity_sha256": truth_sha,
    }
    return {
        "dataset_id": "openalex-denseon",
        "comparison_identity": identity,
        "budget_labels": np.asarray(
            [
                "B15",
                "B250",
                "B2000",
                "fraction_0.01pct",
                "fraction_0.1pct",
                "fraction_1pct",
            ]
        ),
        "budgets": np.asarray([15, 250, 2000, 1, 2, 3]),
        "recall": np.zeros((n, budgets)),
        "coverage": np.ones(n),
        "conditional_recall": np.zeros((n, budgets)),
        "excluded_mass": np.zeros((n, budgets)),
        "eligible_but_missed": np.zeros((n, budgets)),
        "rank_min_one_based": np.ones(n, dtype=np.int32),
        "rank_max_one_based": np.ones(n, dtype=np.int32),
        "truth_offsets": np.arange(n + 1, dtype=np.int64),
        "truth_ids": np.arange(n, dtype=np.int64),
        "truth_weights": np.ones(n),
        "categories_15_250_2000_beyond_excluded": np.zeros((n, 4), dtype=np.int64),
    }


def test_accepts_exact_registered_three_dimensional_method_pair():
    assert validate_pair_identity(result("N3"), result("U3-d"))


@pytest.mark.parametrize("dims", [2, 4, None])
def test_rejects_non_three_dimensional_scores(dims):
    with pytest.raises(ValueError, match="dimension must be 3"):
        validate_pair_identity(result("N3", dims), result("U3-d"))


def test_rejects_wrong_method_pair_and_reversed_order():
    with pytest.raises(ValueError, match="pair order"):
        validate_pair_identity(result("U3-d"), result("N3"))
    with pytest.raises(ValueError, match="pair order"):
        validate_pair_identity(result("N2"), result("U3-d"))


def test_rejects_mismatched_training_size_or_query_population():
    with pytest.raises(ValueError, match="training dose"):
        validate_pair_identity(result("N3"), result("U3-d", train=4_000_000))
    with pytest.raises(ValueError, match="query_ids_sha256"):
        validate_pair_identity(result("N3"), result("U3-d", query_sha="other"))


def test_metadata_only_bundle_rejects_2d_summary(tmp_path):
    import json

    summaries = []
    refs = ["ref_heldout_1000000", "ref_train_2m", "train_union_proj_3x_2m"]
    roles = ["dev_queries", "fitted_train_prefix4096"]
    for method, dims in [("N3", 2), ("U3-d", 3)]:
        panels = []
        for role in roles:
            for ref in refs:
                p = tmp_path / f"{method}-{role}-{ref}.json"
                p.write_text(
                    json.dumps(
                        {
                            "comparison_identity": {
                                "map_dimensions": dims,
                                "method": method,
                                "training_rows": 2_000_000,
                                "query_role": role,
                                "reference_panel": ref,
                            }
                        }
                    )
                )
                panels.append(
                    {
                        "query_role": role,
                        "reference_panel": ref,
                        "source_reference_panel": ref,
                        "summary": {"path": str(p)},
                    }
                )
        summaries.append(
            {
                "dataset_id": "openalex-denseon",
                "training_rows": 2_000_000,
                "method": method,
                "panels": panels,
            }
        )
    cells = [{"cell": x, "loaded": {}, "panels": {}} for x in summaries]
    bundle = {
        "dataset_id": "openalex-denseon",
        "training_rows": 2_000_000,
        "reference_panels": [
            "ref_heldout_1000000",
            "ref_train_2m",
            "train_union_proj_3x_2m",
        ],
    }
    with pytest.raises(ValueError, match="not a 3D score panel"):
        validate_registered_bundle(bundle, cells)


def test_generated_report_schema_requires_six_budget_and_six_gap_cross_products():
    panels = {
        f"{role}::{ref}": {}
        for role in ("dev_queries", "fitted_train_prefix4096")
        for ref in ("ref_heldout_1000000", "ref_train_2m", "train_union_proj_3x_2m")
    }
    inputs = [
        {"dataset_id": "openalex-denseon", "method": m, "panels": panels}
        for m in ("N3", "U3-d")
    ]
    comparisons = []
    labels = [
        "B15",
        "B250",
        "B2000",
        "fraction_0.01pct",
        "fraction_0.1pct",
        "fraction_1pct",
    ]
    for ref in ("ref_heldout_1000000", "ref_train_2m", "train_union_proj_3x_2m"):
        comparisons.append(
            {
                "candidate": "N3",
                "control": "U3-d",
                "reference_panel": ref,
                "query_role": "dev_queries",
                "cohort_dimension": "field",
                "report": {
                    "paired_comparisons": [
                        {"registered_budget": {"score_label": x}} for x in labels
                    ]
                },
            }
        )
    gaps = [
        {"method": m, "reference_panel": ref, "budgets": [{} for _ in range(6)]}
        for m in ("N3", "U3-d")
        for ref in ("ref_heldout_1000000", "ref_train_2m", "train_union_proj_3x_2m")
    ]
    report = {
        "schema": "benchmark-oa-3d-method-comparison-report-v5",
        "validated_inputs": inputs,
        "comparison_results": comparisons,
        "fitted_vs_dev_descriptive_gaps": gaps,
        "cohort_dimensions": ["field"],
    }
    assert validate_report_shape(report)
    report["comparison_results"][0]["report"]["paired_comparisons"].pop()
    with pytest.raises(ValueError, match="six unique registered budgets"):
        validate_report_shape(report)


def test_build_report_emits_reviewer_schema_with_six_budgets_and_six_gaps(
    monkeypatch, tmp_path
):
    from experiments.benchmark_20261019 import (
        run_method_comparison_report_3d_v5 as runner,
    )

    refs = list(runner.adapter.EXPECTED_PANELS)
    roles = ("dev_queries", "fitted_train_prefix4096")
    cells = []
    for method in ("N3", "U3-d"):
        panel_bindings = {}
        loaded = {}
        for role in roles:
            for ref in refs:
                key = f"{role}::{ref}"
                panel_bindings[key] = {"query_role": role, "reference_panel": ref}
                loaded[key] = {
                    "groups": np.arange(4, dtype=np.int32),
                    "cohorts": {"field": np.asarray(["a", "a", "b", "b"])},
                    "result": {"method": method, "panel": ref, "role": role},
                }
        cells.append(
            {
                "cell": {
                    "dataset_id": "openalex-denseon",
                    "method": method,
                    "manifest_id": f"manifest-{method}",
                    "cohorts": {"field": {}},
                },
                "panels": panel_bindings,
                "loaded": loaded,
            }
        )
    bundle = {
        "reference_panels": refs,
        "reporting_registration": {"fixture": True},
    }
    monkeypatch.setattr(
        runner,
        "validate_bundle",
        lambda *_args, **_kwargs: (bundle, {"fixture": True}, cells),
    )

    def paired_report(*_args, **_kwargs):
        labels = [
            "B15",
            "B250",
            "B2000",
            "fraction_0.01pct",
            "fraction_0.1pct",
            "fraction_1pct",
        ]
        return {
            "paired_comparisons": [
                {"registered_budget": {"score_label": label}} for label in labels
            ]
        }

    monkeypatch.setattr(runner.adapter, "paired_report", paired_report)
    monkeypatch.setattr(
        runner.six_budget,
        "fitted_vs_dev_descriptive_gap",
        lambda *_args, **_kwargs: [
            {"score_label": label}
            for label in (
                "B15",
                "B250",
                "B2000",
                "fraction_0.01pct",
                "fraction_0.1pct",
                "fraction_1pct",
            )
        ],
    )

    input_bundle = tmp_path / "input-bundle.json"
    input_bundle.write_text("{}\n")
    output = tmp_path / "report.json"
    report = runner.build_report(input_bundle, output)
    assert output.is_file()
    assert "validated_inputs" in report
    assert "methods" not in report
    assert len(report["validated_inputs"]) == 2
    assert len(report["comparison_results"]) == 3
    assert all(
        len(x["report"]["paired_comparisons"]) == 6
        for x in report["comparison_results"]
    )
    assert len(report["fitted_vs_dev_descriptive_gaps"]) == 6
    assert all(len(x["budgets"]) == 6 for x in report["fitted_vs_dev_descriptive_gaps"])
