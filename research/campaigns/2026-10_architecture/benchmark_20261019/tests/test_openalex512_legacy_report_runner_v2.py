import ast
import hashlib
from pathlib import Path

import pytest

from experiments.benchmark_20261019 import (
    run_method_comparison_report_legacy_oa512_v2 as legacy,
    run_method_comparison_report_v3 as frozen,
)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def fit_fixture(tmp_path):
    accepted = tmp_path / "accepted-fit.json"
    legacy_alias = tmp_path / "legacy-fit.json"
    accepted.write_bytes(b'{"fit":1}\n')
    legacy_alias.write_bytes(b'{"fit":1}\n')
    digest = sha(accepted)
    review = tmp_path / "fit-review.json"
    review.write_text("{}\n")
    panel = {
        "fit_receipt_sha256": digest,
        "fit_receipt": {"path": str(accepted), "sha256": digest},
        "manager_reviewed_fit_receipt": {"path": str(accepted), "sha256": digest},
        "fit_alias_sha256_equivalent": True,
        "legacy_fit_metadata_fields": {
            "path_field": "fit_complete_receipt",
            "selected_path": str(legacy_alias),
            "accepted_reviewed_path": str(accepted),
            "same_bytes_as_accepted_review": True,
        },
        "fit_review": {"path": str(review), "sha256": sha(review)},
    }
    user = {
        "fit_complete_receipt": str(legacy_alias),
        "fit_complete_receipt_sha256": digest,
    }
    return accepted, legacy_alias, panel, user


def test_primary_fit_path_without_hash_rejects_and_does_not_fall_back(tmp_path):
    _, _, panel, user = fit_fixture(tmp_path)
    user["fit_receipt"] = str(tmp_path / "absent-or-wrong-primary.json")
    with pytest.raises(ValueError, match="present primary fit receipt is incomplete"):
        legacy._fit_artifact_binding(user, panel, tmp_path)


def test_primary_fit_with_bad_hash_rejects_even_if_legacy_alias_is_valid(tmp_path):
    _, _, panel, user = fit_fixture(tmp_path)
    user["fit_receipt"] = str(tmp_path / "primary.json")
    Path(user["fit_receipt"]).write_bytes(b"wrong primary\n")
    user["fit_receipt_sha256"] = sha(Path(user["fit_receipt"]))
    with pytest.raises(ValueError, match="fit receipt differs from staged input binding"):
        legacy._fit_artifact_binding(user, panel, tmp_path)


def test_valid_legacy_alias_requires_exact_manager_review_binding(tmp_path):
    accepted, _, panel, user = fit_fixture(tmp_path)
    fit_review = tmp_path / "fit-review.json"
    import json
    fit_review.write_text(json.dumps(
        {"status": "passed", "failures": [],
         "fit_receipt": {"path": str(accepted), "sha256": sha(accepted)}}
    ))
    panel["fit_review"] = {"path": str(fit_review), "sha256": sha(fit_review)}
    path, digest, proof = legacy._fit_artifact_binding(user, panel, tmp_path)
    assert path == Path(user["fit_complete_receipt"])
    assert digest == sha(accepted)
    assert proof["same_bytes_sha256"] is True


def _function(module_path, name):
    tree = ast.parse(Path(module_path).read_text())
    return next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == name)


def test_report_calculation_ast_is_identical_to_frozen_v3():
    base = Path(legacy.__file__).parent
    legacy_build = _function(base / "run_method_comparison_report_legacy_oa512_v2.py", "build_report")
    frozen_build = _function(base / "run_method_comparison_report_v3.py", "build_report")
    assert ast.dump(legacy_build, include_attributes=False) == ast.dump(frozen_build, include_attributes=False)
    assert Path(legacy.adapter.__file__).resolve() == Path(frozen.adapter.__file__).resolve()
    assert sha(Path(legacy.adapter.__file__)) == sha(Path(frozen.adapter.__file__))
