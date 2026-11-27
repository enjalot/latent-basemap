from experiments.benchmark_20261019.test_report_v2 import _expected_reference_roles


def test_512k_reference_roles_are_preserved():
    assert _expected_reference_roles("ref-train-512k") == ["train_512k"]
    assert _expected_reference_roles("ref_heldout_1000000") == ["ref_heldout"]
    assert _expected_reference_roles("train_union_proj_3x") == ["train_512k", "proj_1m"]


def test_2m_reference_roles_bind_exact_roles_and_union_order():
    assert _expected_reference_roles("ref_train_2m") == ["train_2m"]
    assert _expected_reference_roles("ref_heldout_1000000") == ["ref_heldout"]
    assert _expected_reference_roles("train_union_proj_3x_2m") == ["train_2m", "proj_4m"]
    assert _expected_reference_roles("train_union_proj_3x_2m") != ["proj_4m", "train_2m"]


def test_unknown_reference_panel_fails_closed():
    assert _expected_reference_roles("train_union_proj_3x_4m") is None
