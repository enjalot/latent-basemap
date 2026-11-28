import importlib.util
import json
import tempfile
from pathlib import Path

import pytest


REPO = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    "stage_matrix_templates", REPO / "experiments/benchmark_20261019/stage_matrix_templates.py")
stage = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(stage)


def test_frozen_matrix_is_eight_conditions_by_eleven_cells():
    assert len(stage.DATASETS) == 8
    assert len(stage.expected_matrix()) == 11
    assert len(stage.DATASETS) * len(stage.expected_matrix()) == 88
    assert stage.FROZEN_CELLS["2m"] == ("N2", "U2-d", "U2-n60", "N3", "U3-d")
    assert stage.FROZEN_CELLS["4m"] == ("N2", "U2-d", "U2-n60")


@pytest.mark.parametrize("rung,projection", [("512k", 1_048_576),
                                              ("2m", 4_000_000),
                                              ("4m", 8_000_000)])
def test_role_panel_is_exactly_train_n_and_projection_2n(rung, projection):
    names = stage.expected_role_names(rung)
    assert names["train"] == f"train_{rung}"
    assert names["projection"] in ("proj_1m", "proj_4m", "proj_8m")
    assert stage.PROJECTION_SIZES[rung] == projection
    expected = {"train": stage.TRAIN_SIZES[rung], "dev_queries": 4096,
                "ref_heldout": 1_000_000, "projection": projection}
    assert stage.validate_role_counts(expected, rung) is None
    wrong = {**expected, "projection": projection - 1}
    with pytest.raises(ValueError, match="frozen"):
        stage.validate_role_counts(wrong, rung)


def test_old_three_component_sampled_manifests_remain_blocked():
    assert stage.OLD_MANIFEST_IDS["openalex-denseon"]
    assert stage.OLD_MANIFEST_IDS["minilm-wikipedia-en"]
    assert stage.OLD_MANIFEST_IDS["jina-fineweb-en"]


def test_partial_role_manifest_stages_only_declared_full_panels():
    rungs, availability = stage.available_rungs({
        "schema": "latent-basemap-benchmark-partial-roles-v1",
        "available_benchmark_training_sizes": [524288, 2000000],
        "unavailable_training_sizes": [4000000],
        "missing_roles": ["proj_8m"],
    })
    assert rungs == ["512k", "2m"]
    assert availability["unavailable_training_sizes"] == [4000000]
    with pytest.raises(ValueError, match="partition"):
        stage.available_rungs({
            "schema": "latent-basemap-benchmark-partial-roles-v1",
            "available_benchmark_training_sizes": [524288],
            "unavailable_training_sizes": [4000000],
            "missing_roles": ["proj_8m"],
        })


def test_unstratified_conditions_require_row_priority_replay():
    with pytest.raises(ValueError, match="row_priority_replay"):
        stage.validate_allocation_audit("monet-clip", {}, {"train_512k": 524288})
    assert stage.validate_allocation_audit(
        "monet-clip", {"row_priority_replay": {"status": "passed"}},
        {"train_512k": 524288})["status"] == "passed"


def test_minilm_mix_requires_three_way_balanced_audit_quotas():
    audit = {"source_priority_replay": {"status": "passed"},
             "source_strata_audit": {"role_rows_by_source": {
        "train_512k": {"a": 174763, "b": 174763, "c": 174762},
        "dev_queries": {"a": 1366, "b": 1365, "c": 1365}}}}
    with pytest.raises(ValueError, match="source_priority_replay"):
        stage.validate_allocation_audit(
            "minilm-mix", {**audit, "source_priority_replay": {"status": "pending"}},
            {"train_512k": 524288, "dev_queries": 4096})
    result = stage.validate_allocation_audit(
        "minilm-mix", audit, {"train_512k": 524288, "dev_queries": 4096})
    assert result["gate"] == "source_priority_replay+source_strata_audit"
    audit["source_strata_audit"]["role_rows_by_source"]["dev_queries"]["a"] = 2000
    with pytest.raises(ValueError, match="quota"):
        stage.validate_allocation_audit(
            "minilm-mix", audit, {"train_512k": 524288, "dev_queries": 4096})


def test_small_synthetic_rung_preflight_stages_only_bound_templates(tmp_path):
    # This exercises template wiring without opening any production source or
    # sealed test arrays. Paths intentionally point at non-existent fixtures.
    roles = {
        "train": {"manifest_role": "train_512k", "rows": 524288,
                  "ids": "/fixture/train.ids.npy", "store_rows": "/fixture/train.rows.npy",
                  "ids_file_sha256": "a" * 64, "store_rows_file_sha256": "b" * 64},
        "dev_queries": {"manifest_role": "dev_queries", "rows": 4096,
                        "ids": "/fixture/dev.ids.npy", "store_rows": "/fixture/dev.rows.npy",
                        "ids_file_sha256": "c" * 64, "store_rows_file_sha256": "d" * 64},
        "ref_heldout": {"manifest_role": "ref_heldout", "rows": 1000000,
                        "ids": "/fixture/ref.ids.npy", "store_rows": "/fixture/ref.rows.npy",
                        "ids_file_sha256": "e" * 64, "store_rows_file_sha256": "f" * 64},
        "projection": {"manifest_role": "proj_1m", "rows": 1048576,
                       "ids": "/fixture/proj.ids.npy", "store_rows": "/fixture/proj.rows.npy",
                       "ids_file_sha256": "1" * 64, "store_rows_file_sha256": "2" * 64},
    }
    result = stage._stage_rung(
        "monet-clip", "512k", {"source": {"dtype": "<f4"}},
        Path("/fixture/manifest.json"), "a" * 64, "b" * 64,
        {"source_vector_store_manifest": {"fixture": True}}, {"fixture": True},
        roles, tmp_path / "synthetic")
    assert set(result["methods"]) == {"N2", "U2-d", "U2-n60"}
    assert set(result["first_stage_scheduler_templates"]) == {"gather", "graph", "U2-d", "U2-n60"}
    assert "source_search" not in result["first_stage_scheduler_templates"]
    assert "fuzzy" in result["deferred_stages"]
    param = json.loads((tmp_path / "synthetic/512k/specs/N2.json").read_text())
    assert "expected_horizon_updates" not in param
    assert "test_queries" not in param["roles"]
    assert param["output_dir"] == str(tmp_path / "synthetic/512k/N2")
    umap = json.loads((tmp_path / "synthetic/512k/specs/U2-d.json").read_text())
    assert umap["output_dir"] == str(tmp_path / "synthetic/512k/U2-d")
    gather = json.loads((tmp_path / "synthetic/512k/specs/gather.json").read_text())
    assert "output_dtype" not in gather


@pytest.mark.parametrize("dataset,rung,train_role,projection_role,expected_methods", [
    ("openalex-denseon", "2m", "train_2m", "proj_4m",
     {"N2", "U2-d", "U2-n60", "N3", "U3-d"}),
    ("monet-dino-pca768", "4m", "train_4m", "proj_8m",
     {"N2", "U2-d", "U2-n60"}),
])
def test_synthetic_larger_rungs_match_frozen_methods_and_dose(tmp_path, dataset, rung,
                                                              train_role, projection_role,
                                                              expected_methods):
    n = stage.TRAIN_SIZES[rung]
    p = stage.PROJECTION_SIZES[rung]
    roles = {
        "train": {"manifest_role": train_role, "rows": n, "ids": "/fixture/train.ids.npy",
                  "store_rows": "/fixture/train.rows.npy", "ids_file_sha256": "a" * 64,
                  "store_rows_file_sha256": "b" * 64},
        "dev_queries": {"manifest_role": "dev_queries", "rows": 4096,
                        "ids": "/fixture/dev.ids.npy", "store_rows": "/fixture/dev.rows.npy",
                        "ids_file_sha256": "c" * 64, "store_rows_file_sha256": "d" * 64},
        "ref_heldout": {"manifest_role": "ref_heldout", "rows": 1000000,
                        "ids": "/fixture/ref.ids.npy", "store_rows": "/fixture/ref.rows.npy",
                        "ids_file_sha256": "e" * 64, "store_rows_file_sha256": "f" * 64},
        "projection": {"manifest_role": projection_role, "rows": p,
                       "ids": "/fixture/proj.ids.npy", "store_rows": "/fixture/proj.rows.npy",
                       "ids_file_sha256": "1" * 64, "store_rows_file_sha256": "2" * 64},
    }
    rung_plan = stage._stage_rung(
        dataset, rung, {"source": {"dtype": "<f2"}}, Path("/fixture/manifest.json"),
        "a" * 64, "b" * 64, {"source_vector_store_manifest": {"fixture": True}},
        {"fixture": True}, roles, tmp_path / dataset)
    assert set(rung_plan["methods"]) == expected_methods
    n2 = json.loads((tmp_path / dataset / rung / "specs/N2.json").read_text())
    assert "updates" not in n2
    assert "model_seed" not in n2
    assert "expected_horizon_updates" not in n2
    assert rung_plan["methods"]["N2"]["environment_role"] == "parametric_torch"
    assert rung_plan["methods"]["N2"]["requires_fuzzy"] is True
    assert any("full-dose" in x for x in rung_plan["deferred_stages"].values())
    assert "test_queries" not in n2["roles"]

