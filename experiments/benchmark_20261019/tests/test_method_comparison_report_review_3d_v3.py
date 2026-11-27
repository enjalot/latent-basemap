import pytest

from experiments.benchmark_20261019.review_method_comparison_report_output_3d_v3 import (
    normalize_panel_identity,
)


def test_legacy_panel_alias_only_when_roles_match():
    source = {"reference_panel": "ref-train-512k", "query_role": "dev_queries"}
    normalized = normalize_panel_identity(source, "ref_train_512k")
    assert normalized["reference_panel"] == "ref_train_512k"
    assert source["reference_panel"] == "ref-train-512k"


def test_alias_that_changes_registered_population_is_rejected():
    with pytest.raises(ValueError, match="ordered source population"):
        normalize_panel_identity(
            {"reference_panel": "ref_heldout_1000000"}, "train_union_proj_3x_2m"
        )
