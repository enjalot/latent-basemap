import ast
import hashlib
import inspect
import json
from pathlib import Path

import numpy as np

import pytest

from experiments.benchmark_20261019 import registered_diagnostics_v3 as v2
from experiments.benchmark_20261019 import registered_diagnostics_v4 as v3


def _native(method, dimension=None, *, schema="openalex-native-fit-v1"):
    return {
        "schema": schema,
        "dataset": f"openalex-denseon-rowwise-2m-09c1a61ab1-{method}",
        "rows": 2_000_000,
        "dimension": dimension if dimension is not None else int(method[-1]),
        "role_manifest_id": "manifest-id",
        "role_manifest_sha256": "manifest-sha",
    }


@pytest.mark.parametrize(("method", "dimension"), [("N2", 2), ("N3", 3)])
def test_recognized_openalex_native_fit_identity(method, dimension):
    result = v3._fit_metadata(_native(method, dimension))
    assert result["method"] == method
    assert result["dimension"] == dimension
    assert result["training_rows"] == 2_000_000
    assert result["role_manifest_id"] == "manifest-id"
    assert result["role_manifest_sha256"] == "manifest-sha"


@pytest.mark.parametrize(
    ("method", "dimension"), [("N2", 3), ("N3", 2), ("N4", 4), ("other", 2)]
)
def test_native_suffix_and_dimension_must_be_registered_and_consistent(method, dimension):
    with pytest.raises(ValueError, match="suffix|dimension"):
        v3._fit_metadata(_native(method, dimension))


def test_native_schema_does_not_accept_unrecognized_dataset_suffix():
    fit = _native("N2", 2)
    fit["dataset"] = "openalex-denseon-train-2m-native2d"
    with pytest.raises(ValueError, match="suffix"):
        v3._fit_metadata(fit)


@pytest.mark.parametrize("field", ["method", "binding.method"])
def test_native_schema_rejects_explicit_method_conflicting_with_dataset(field):
    fit = _native("N2", 2)
    if field == "method":
        fit["method"] = "N3"
    else:
        fit["binding"] = {"method": "N3"}
    with pytest.raises(ValueError, match="conflicts"):
        v3._fit_metadata(fit)


def test_non_native_metadata_precedence_is_unchanged_for_umap_and_legacy():
    umap = {
        "schema": "umap-fit-receipt-v1",
        "rows": 524288,
        "parameters": {"dimension": 2},
        "method": "U2-d",
        "binding": {"role_manifest_id": "r", "role_manifest_sha256": "s"},
        "dataset": "irrelevant-N3",
    }
    assert v3._fit_metadata(umap) == v2._fit_metadata(umap)
    assert v3._fit_metadata(umap)["method"] == "U2-d"
    assert v3._fit_metadata(umap)["dimension"] == 2

    older_native = {
        "schema": "benchmark-native-fit-v1",
        "rows": 524288,
        "dimension": 2,
        "binding": {"method": "N2", "role_manifest_id": "r",
                    "role_manifest_sha256": "s"},
        "dataset": "uninspected-N3",
    }
    assert v3._fit_metadata(older_native) == v2._fit_metadata(older_native)


def test_known_two_and_four_million_score_panel_spellings_are_canonicalized():
    assert v3._canonical_scored_panel("ref_train_2m") == "ref-train-2m"
    assert v3._canonical_scored_panel("ref_train_4m") == "ref-train-4m"
    assert v3._canonical_scored_panel("train_union_proj_3x_2m") == "train_union_proj_3x"
    assert v3._canonical_scored_panel("train_union_proj_3x_4m") == "train_union_proj_3x"
    assert v3._canonical_scored_panel("ref_train_512k") == "ref-train-512k"
    assert v3._canonical_scored_panel("unregistered") == "unregistered"


def test_real_4m_preflight_rejects_wrong_registered_training_size(tmp_path):
    """Use current bound receipts and reject a wrong-size cell before data reads."""
    source_spec = Path(
        "/data2/latent-basemap-research/benchmark-20261019/jobs/specs/"
        "openalex-denseon-rowwise4m-N2-registered-diagnostics-v1.input.json"
    )
    if not source_spec.exists():
        pytest.skip("campaign-bound 4M diagnostics input is unavailable")
    spec = json.loads(source_spec.read_text())
    spec["training_rows"] = 2_000_000
    spec["implementation"] = {
        "path": str(Path(v3.__file__).resolve()),
        "sha256": hashlib.sha256(Path(v3.__file__).read_bytes()).hexdigest(),
    }
    spec["output"] = str(tmp_path / "must-not-exist.json")
    spec["source_artifact_path"] = str(tmp_path / "must-not-exist.npy")
    bad_spec = tmp_path / "wrong-size.json"
    bad_spec.write_text(json.dumps(spec))
    with pytest.raises(ValueError, match="fit, registration, or sealed-role contract mismatch"):
        v3.run(bad_spec)
    assert not Path(spec["output"]).exists()
    assert not Path(spec["source_artifact_path"]).exists()


def test_fitted_query_binding_requires_exact_train512_prefix(tmp_path):
    manifest_path = tmp_path / "manifest.json"
    train512_rows = np.arange(524288, dtype=np.int64)
    train2m_rows = np.concatenate([train512_rows[:4096], np.arange(524288, 2_000_000, dtype=np.int64)])
    train512_ids = np.arange(1000, 1000 + 524288, dtype=np.uint32)
    train2m_ids = np.concatenate([train512_ids[:4096], np.arange(524288, 2_000_000, dtype=np.uint32)])
    np.save(tmp_path / "train512.rows.npy", train512_rows, allow_pickle=False)
    np.save(tmp_path / "train512.ids.npy", train512_ids, allow_pickle=False)
    manifest = {
        "role_arrays": {"train_512k": "train512.rows.npy"},
        "role_id_arrays": {"train_512k": "train512.ids.npy"},
        "role_sizes": {"train_512k": 524288},
    }
    manifest["role_array_sha256"] = {
        "train_512k": hashlib.sha256((tmp_path / "train512.rows.npy").read_bytes()).hexdigest()
    }
    manifest["role_id_sha256"] = {
        "train_512k": hashlib.sha256((tmp_path / "train512.ids.npy").read_bytes()).hexdigest()
    }
    manifest_path.write_text(json.dumps(manifest))
    qitem = {
        "role": "train_512k", "rows_path": str(tmp_path / "train512.rows.npy"),
        "rows_sha256": manifest["role_array_sha256"]["train_512k"],
        "ids_path": str(tmp_path / "train512.ids.npy"),
        "ids_sha256": manifest["role_id_sha256"]["train_512k"],
        "rows": 4096, "prefix_rows": 4096,
    }
    roles = {"train_2m": {"selector": train2m_rows, "ids": train2m_ids}}
    v3._validate_fitted_query_prefix(qitem, "train_2m", roles, manifest, manifest_path)
    roles["train_2m"]["ids"] = train2m_ids.copy()
    roles["train_2m"]["ids"][0] += 1
    with pytest.raises(ValueError, match="exact train_N prefix"):
        v3._validate_fitted_query_prefix(qitem, "train_2m", roles, manifest, manifest_path)


def test_geometry_and_collapse_implementation_ast_is_unchanged_from_v3():
    old = ast.parse(inspect.getsource(v2))
    new = ast.parse(inspect.getsource(v3))
    excluded = {"_fit_metadata", "_canonical_scored_panel", "_validate_fitted_query_prefix",
                "_preflight_registered_coordinates"}

    def definitions(tree):
        return {
            node.name: ast.dump(node, include_attributes=False)
            for node in tree.body
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name not in excluded
        }

    old_defs, new_defs = definitions(old), definitions(new)
    assert old_defs.keys() == new_defs.keys()
    assert old_defs == new_defs
