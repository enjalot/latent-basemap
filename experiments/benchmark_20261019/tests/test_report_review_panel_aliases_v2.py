import pytest
from experiments.benchmark_20261019.review_method_comparison_report_output_v2 import normalize_panel_identity

@pytest.mark.parametrize("source,target", [
    ("ref-heldout", "ref_heldout_1000000"),
    ("3x-train-512k", "train_union_proj_3x"),
    ("ref-train-2m", "ref_train_2m"),
])
def test_equivalent_source_roles_only(source, target):
    identity = {"reference_panel": source, "truth_identity_sha256": "unchanged"}
    assert normalize_panel_identity(identity, target) == {"reference_panel": target, "truth_identity_sha256": "unchanged"}
    assert identity["reference_panel"] == source

@pytest.mark.parametrize("source,target", [
    ("ref-train-2m", "ref_train_4m"),
    ("ref-heldout", "ref_train_2m"),
    ("3x-train-512k", "train_union_proj_3x_2m"),
])
def test_changed_population_rejected(source, target):
    with pytest.raises(ValueError, match="ordered source population"):
        normalize_panel_identity({"reference_panel": source}, target)
