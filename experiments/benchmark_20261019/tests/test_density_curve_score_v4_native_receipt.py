import ast
import hashlib
import json
from pathlib import Path

import pytest

from experiments.benchmark_20261019 import density_curve_score_v3, density_curve_score_v4


def _write_json(path: Path, value: dict) -> Path:
    path.write_text(json.dumps(value, sort_keys=True, separators=(",", ":")) + "\n")
    return path


def _native_receipt_fixture(tmp_path: Path):
    manifest_sha = hashlib.sha256(b"role manifest").hexdigest()
    fit_path = _write_json(tmp_path / "fit_receipt.json", {
        "schema": "openalex-native-fit-v1", "status": "complete",
        "dataset": "openalex-denseon-rowwise-2m-N2", "rows": 2_000_000,
        "dimension": 2, "role_manifest_id": "manifest-2m",
        "role_manifest_sha256": manifest_sha,
    })
    fit_spec_path = _write_json(tmp_path / "N2.json", {
        "dataset": "openalex-denseon-rowwise-2m-N2", "dimension": 2,
    })
    binding = {
        "fit_receipt": {"path": str(fit_path), "sha256": density_curve_score_v4._sha(fit_path)},
        "fit_spec": {"path": str(fit_spec_path), "sha256": density_curve_score_v4._sha(fit_spec_path)},
    }
    return fit_path, binding


def test_v4_accepts_exact_reviewed_native_fit_receipt(tmp_path):
    path, reviewed = _native_receipt_fixture(tmp_path)
    receipt = json.loads(path.read_text())
    density_curve_score_v4._validate_coordinate_receipt(
        path, receipt, method_id="N2", training_rows=2_000_000,
        dimension=2, review_binding=reviewed)


@pytest.mark.parametrize("mutation", ["receipt_path", "receipt_hash", "rows", "dimension", "spec_method"])
def test_v4_rejects_substituted_or_corrupt_native_evidence(tmp_path, mutation):
    path, reviewed = _native_receipt_fixture(tmp_path)
    receipt = json.loads(path.read_text())
    if mutation == "receipt_path":
        other = _write_json(tmp_path / "other.json", receipt)
        path = other
    elif mutation == "receipt_hash":
        reviewed["fit_receipt"]["sha256"] = "0" * 64
    elif mutation == "rows":
        receipt["rows"] = 4_000_000
    elif mutation == "dimension":
        receipt["dimension"] = 3
    else:
        spec_path = Path(reviewed["fit_spec"]["path"])
        spec_path.write_text(json.dumps({"dataset": "openalex-denseon-rowwise-2m-N3", "dimension": 3}))
        reviewed["fit_spec"]["sha256"] = density_curve_score_v4._sha(spec_path)
    with pytest.raises(ValueError):
        density_curve_score_v4._validate_coordinate_receipt(
            path, receipt, method_id="N2", training_rows=2_000_000,
            dimension=2, review_binding=reviewed)


@pytest.mark.parametrize("missing", ["fit_receipt", "fit_spec"])
def test_v4_rejects_missing_reviewed_native_evidence(tmp_path, missing):
    path, reviewed = _native_receipt_fixture(tmp_path)
    receipt = json.loads(path.read_text())
    reviewed.pop(missing)
    with pytest.raises(ValueError):
        density_curve_score_v4._validate_coordinate_receipt(
            path, receipt, method_id="N2", training_rows=2_000_000,
            dimension=2, review_binding=reviewed)


def test_nonmetadata_density_functions_match_v3_ast():
    excluded = {"score_density_curve_panel", "_validate_coordinate_receipt"}
    for name, obj in vars(density_curve_score_v3).items():
        if not callable(obj) or not hasattr(obj, "__code__") or name in excluded:
            continue
        other = getattr(density_curve_score_v4, name, None)
        if other is not None and hasattr(other, "__code__"):
            old_tree = ast.parse(__import__("inspect").getsource(obj))
            new_tree = ast.parse(__import__("inspect").getsource(other))
            assert ast.dump(old_tree, include_attributes=False) == ast.dump(
                new_tree, include_attributes=False), name


def test_full_score_function_diff_is_only_coordinate_receipt_adapter():
    old_fn = ast.parse(__import__("inspect").getsource(
        density_curve_score_v3.score_density_curve_panel)).body[0]
    new_fn = ast.parse(__import__("inspect").getsource(
        density_curve_score_v4.score_density_curve_panel)).body[0]

    def find_node(tree, predicate):
        matches = [node for node in ast.walk(tree) if predicate(node)]
        assert len(matches) == 1
        return matches[0]

    old_check = find_node(old_fn, lambda node: isinstance(node, ast.If)
                          and any(isinstance(child, ast.Constant)
                                  and child.value == "coordinate receipt is incomplete or bound to another method/model"
                                  for child in ast.walk(node)))
    new_call = find_node(new_fn, lambda node: isinstance(node, ast.Expr)
                         and isinstance(node.value, ast.Call)
                         and isinstance(node.value.func, ast.Name)
                         and node.value.func.id == "_validate_coordinate_receipt")
    for index, node in enumerate(old_fn.body):
        if node is old_check:
            old_fn.body[index] = new_call
            break
    else:
        raise AssertionError("old coordinate receipt check was not a top-level scorer statement")
    assert ast.dump(old_fn, include_attributes=False) == ast.dump(
        new_fn, include_attributes=False)
