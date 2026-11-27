import ast
import inspect

from experiments.benchmark_20261019 import density_curve_score, density_curve_score_v3


def _function_ast(module, name):
    return ast.dump(ast.parse(inspect.getsource(getattr(module, name))), include_attributes=False)


def test_native_receipt_method_derivation_is_explicit_and_dimension_checked():
    fit = {
        "schema": "openalex-native-fit-v1",
        "rows": 2_000_000,
        "dimension": 2,
        "role_manifest_id": "manifest-id",
        "role_manifest_sha256": "manifest-sha",
    }
    assert density_curve_score_v3._fit_metadata(fit) == (
        2_000_000, 2, "N2", "manifest-id", "manifest-sha")
    fit["dimension"] = 3
    assert density_curve_score_v3._fit_metadata(fit)[2] == "N3"


def test_density_numerical_entry_points_are_ast_identical_to_frozen_v1():
    for name in ("_exhaustive_scalar_witnesses", "_audit_all_query_arithmetic",
                 "score_density_curve_panel"):
        assert _function_ast(density_curve_score, name) == _function_ast(
            density_curve_score_v3, name)
