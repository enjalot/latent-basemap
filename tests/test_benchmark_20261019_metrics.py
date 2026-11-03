import numpy as np
import pytest
import hashlib
import json
from pathlib import Path

from experiments.benchmark_20261019.metrics import (
    _test_panel_training_size, _validate_test_inference_receipt,
    paired_query_bootstrap, score_cohorts, score_exact,
)
from experiments.benchmark_20261019 import metrics as metrics_module
from experiments.benchmark_20261019.truth import build_truth
from experiments.benchmark_20261019.truth_roles import (
    _physical_reference_order, _select_query_prefix, _stage_reference_vectors,
)
from experiments.benchmark_20261019 import truth_roles
from experiments.benchmark_20261019.map_rank_tree import exact_map_rank_tree


def _case():
    # ID 99 is the query itself and has an exact source duplicate. It must not
    # enter source truth or map ranks. IDs 1, 2 and 3 tie at the top-k source
    # boundary (k=2), so all three must remain in truth with fractional mass.
    qsrc = np.array([[0.0]], dtype=np.float32)
    rsrc = np.array([[0.0], [1.0], [-1.0], [1.0], [3.0]], dtype=np.float32)
    qid = np.array([99], dtype=np.int64)
    rid = np.array([99, 1, 2, 3, 4], dtype=np.int64)
    qmap = np.array([[0.0, 0.0]], dtype=np.float32)
    rmap = np.array([[0.0, 0.0], [1.0, 0.0], [-1.0, 0.0], [1.0, 0.0], [3.0, 0.0]], dtype=np.float32)
    truth = build_truth(qsrc, rsrc, qid, rid, "squared_l2", k=2, chunk_rows=2)
    return qsrc, rsrc, qid, rid, qmap, rmap, truth


def test_physical_reference_sort_preserves_stable_id_join_and_is_permutation_invariant():
    rows = np.array([90, 7, 41, 15], dtype=np.int64)
    ids = np.array([900, 70, 410, 150], dtype=np.int64)
    sorted_rows, sorted_ids = _physical_reference_order(rows, ids)
    np.testing.assert_array_equal(sorted_rows, [7, 15, 41, 90])
    np.testing.assert_array_equal(sorted_ids, [70, 150, 410, 900])
    permuted_rows, permuted_ids = _physical_reference_order(rows[[2, 0, 3, 1]],
                                                              ids[[2, 0, 3, 1]])
    np.testing.assert_array_equal(sorted_rows, permuted_rows)
    np.testing.assert_array_equal(sorted_ids, permuted_ids)


@pytest.mark.parametrize("rows,ids", [
    (np.array([1, 2]), np.array([10])),
    (np.array([1, 1]), np.array([10, 11])),
    (np.array([1, 2]), np.array([10, 10])),
    (np.array([-1, 2]), np.array([10, 11])),
])
def test_physical_reference_sort_rejects_misaligned_or_duplicate_identity(rows, ids):
    with pytest.raises(ValueError):
        _physical_reference_order(rows, ids)


def test_query_prefix_selection_preserves_registered_order_and_rejects_bad_count():
    rows = np.array([12, 7, 99, 23], dtype=np.int64)
    ids = np.array([120, 70, 990, 230], dtype=np.int64)
    selected_rows, selected_ids = _select_query_prefix(rows, ids, 2)
    np.testing.assert_array_equal(selected_rows, [12, 7])
    np.testing.assert_array_equal(selected_ids, [120, 70])
    full_rows, full_ids = _select_query_prefix(rows, ids, None)
    np.testing.assert_array_equal(full_rows, rows)
    np.testing.assert_array_equal(full_ids, ids)
    with pytest.raises(ValueError, match="within the registered role"):
        _select_query_prefix(rows, ids, len(rows) + 1)


def test_sealed_truth_denial_happens_before_source_store_open(tmp_path, monkeypatch):
    manifest_path = tmp_path / "roles.json"
    manifest_path.write_text('{"dataset_id":"synthetic","source":{}}')
    monkeypatch.setattr(truth_roles, "validate_manifest", lambda *a, **k: None)
    monkeypatch.setattr(truth_roles, "_pairings", lambda: [("ref-train-512k", ["train_512k"])])

    def deny(*args, **kwargs):
        assert kwargs["context"] == {"reference_panel": "ref-train-512k", "training_size": 524288}
        raise ValueError("synthetic gate denial")

    def source_open(*args, **kwargs):
        raise AssertionError("source store must not open before gate acceptance")

    monkeypatch.setattr(truth_roles, "require_test_gate", deny)
    monkeypatch.setattr(truth_roles, "open_verified_store", source_open)
    with pytest.raises(ValueError, match="synthetic gate denial"):
        truth_roles.build_density_truth(
            manifest_path, tmp_path / "out", query_role="test_queries", training_size=524288,
            only_panels=["ref-train-512k"],
            test_gate_specs={"ref-train-512k": {"synthetic": True}},
            test_artifacts={"source_vectors": str(tmp_path / "unused.npy")})


def test_sealed_score_without_grant_fails_before_coordinate_load(tmp_path, monkeypatch):
    truth_dir = tmp_path / "truth"
    truth_dir.mkdir()
    (truth_dir / "truth.json").write_text('{"query_role":"test_queries"}')
    monkeypatch.setattr("sys.argv", [
        "metrics", "--query-map", str(tmp_path / "missing-query.npy"),
        "--reference-map", str(tmp_path / "missing-reference.npy"),
        "--query-ids", str(tmp_path / "missing-query-ids.npy"),
        "--reference-ids", str(tmp_path / "missing-reference-ids.npy"),
        "--truth-dir", str(truth_dir), "--out", str(tmp_path / "out"),
        "--query-identity", "query", "--reference-identity", "reference",
        "--code-id", "synthetic", "--config",
        '{"dataset_id":"synthetic","query_role":"test_queries",'
        '"training_rows":512000,"reference_panel":"ref-train-512k",'
        '"method":"native2d"}',
    ])
    with pytest.raises(ValueError, match="requires gate path/SHA/grant"):
        metrics_module._cli()


def test_truth_source_wrapper_accepts_verified_sharded_store_without_legacy_fields(tmp_path, monkeypatch):
    source = {
        "vector_manifest_path": str(tmp_path / "vectors.json"),
        "vector_manifest_sha256": "a" * 64,
        "vector_receipt_path": str(tmp_path / "verified.json"),
        "vector_receipt_sha256": "b" * 64,
        "shape": [12, 3], "dtype": "float16",
    }

    class Store:
        shape = (12, 3)
        dtype = np.dtype("float16")
        identity = {"backend": "verified-shards", "shard_count": 2}

        def close(self):
            raise AssertionError("valid synthetic source should stay open")

    observed = {}

    def open_store(given, read_chunk_rows):
        observed["source"] = given
        observed["read_chunk_rows"] = read_chunk_rows
        return Store()

    monkeypatch.setattr(truth_roles, "open_verified_store", open_store)
    store, binding, path = truth_roles._open_verified_source_store(tmp_path / "roles.json", source)
    assert path is None
    assert store.shape == (12, 3)
    assert binding == {"backend": "verified-shards", "shard_count": 2}
    assert observed == {"source": source, "read_chunk_rows": 8192}


def test_map_top15_source_excess_uses_stable_id_join_and_exact_source_arithmetic():
    from experiments.benchmark_20261019.report import exact_top15_source_distance_excess

    class Store:
        def __init__(self, values):
            self.values = np.asarray(values, dtype=np.float16)
            self.requested = None

        def read_rows(self, rows, dtype=None):
            self.requested = np.asarray(rows).copy()
            return self.values[rows].astype(dtype or self.values.dtype)

    store = Store([[1., 0.], [0., 1.], [-1., 0.]])
    got = exact_top15_source_distance_excess(
        np.array([[1., 0.]], dtype=np.float16),
        np.array([[1, 2, 3]], dtype=np.int64), np.array([99], dtype=np.int64),
        np.array([3, 1, 2], dtype=np.int64), np.array([2, 0, 1], dtype=np.int64),
        store, np.array([1.], dtype=np.float32), "cosine",
    )
    np.testing.assert_array_equal(store.requested, [0, 1, 2])
    np.testing.assert_allclose(got, [[0., 0., 1.]], atol=0, rtol=0)
    with pytest.raises(ValueError, match="own stable ID"):
        exact_top15_source_distance_excess(
            np.array([[1., 0.]], dtype=np.float16), np.array([[99]], dtype=np.int64),
            np.array([99], dtype=np.int64), np.array([99], dtype=np.int64),
            np.array([0], dtype=np.int64), store, np.array([1.], dtype=np.float32), "cosine",
        )


def test_cohort_support_uses_raw_labels_and_keeps_unknown_explicit():
    n = 35
    result = {"coverage": np.ones(n), "recall": np.ones((n, 3))}
    labels = np.array(["Known"] * 30 + ["Rare"] * 2 + [""] * 3)
    rows = score_cohorts(result, labels, min_queries=30)
    by_label = {row["cohort"]: row for row in rows}
    assert by_label["Known"]["status"] == "scored"
    assert by_label["Rare"]["status"] == "unsupported_minimum_queries"
    assert by_label[""]["status"] == "unsupported_unknown"
    # Unknown does not become supported even when its raw count clears 30.
    unknown = score_cohorts({"coverage": np.ones(31), "recall": np.ones((31, 1))},
                            np.array([""] * 31), min_queries=30)
    assert unknown[0]["status"] == "unsupported_unknown"
    with pytest.raises(ValueError, match="raw cohort labels"):
        score_cohorts(result, np.array(["__ineligible_lt30__"] * n), min_queries=30)


def test_source_topk_keeps_all_boundary_ids_fractionally_and_excludes_self():
    *_, rid, _, _, truth = _case()
    assert set(truth["ids"].tolist()) == {1, 2, 3}
    assert 99 not in truth["ids"]
    np.testing.assert_allclose(truth["weights"], [2 / 3, 2 / 3, 2 / 3], atol=1e-15, rtol=0)
    assert truth["weights"].sum() == 2


def test_ckdtree_rank_matches_exhaustive_oracle_with_duplicate_and_cutoff_ties():
    qsrc, rsrc, qid, rid, qmap, rmap, truth = _case()
    # Distinct IDs 1, 2, 3 share a map coordinate; the query self ID is removed.
    tree = exact_map_rank_tree(qmap, rmap, qid, rid, truth, k=2)
    oracle = score_exact(qmap, rmap, qid, rid, truth, budgets=[1, 2, 3], k=2)
    accelerated = score_exact(qmap, rmap, qid, rid, truth, budgets=[1, 2, 3], k=2,
                              rank_result=tree)
    np.testing.assert_array_equal(tree["rank_strictly_closer"], oracle["rank_strictly_closer"])
    np.testing.assert_array_equal(tree["rank_tie_count"], oracle["rank_tie_count"])
    tree_ids = np.where(tree["map_top15_reference_positions"] >= 0,
                        rid[np.maximum(tree["map_top15_reference_positions"], 0)], -1)
    np.testing.assert_array_equal(tree_ids, oracle["map_top15_reference_ids"])
    np.testing.assert_array_equal(tree["map_top15_distance_squared"], oracle["map_top15_distance_squared"])
    np.testing.assert_allclose(accelerated["recall"], oracle["recall"], atol=0, rtol=0)
    np.testing.assert_array_equal(accelerated["map_top15_reference_ids"], oracle["map_top15_reference_ids"])


def test_ckdtree_count_preflight_dispatches_sparse_and_dense_exact_paths_with_eligibility():
    qsrc = np.array([[0.0]], dtype=np.float32)
    rsrc = np.arange(1, 41, dtype=np.float32)[:, None]
    qid = np.array([999], dtype=np.int64)
    rid = np.arange(200, 240, dtype=np.int64)
    qmap = np.array([[0.0]], dtype=np.float32)
    rmap = np.arange(1, 41, dtype=np.float32)[:, None]
    rmap[:2, 0] = 1.0  # duplicate map coordinate at the source-truth boundary
    truth = build_truth(qsrc, rsrc, qid, rid, "squared_l2", k=2, chunk_rows=7)
    eligible_offsets = np.array([0, 35], dtype=np.int64)
    eligible_ids = rid[:35]
    oracle = score_exact(qmap, rmap, qid, rid, truth, budgets=[1, 2], k=2,
                         eligible_offsets=eligible_offsets, eligible_ids=eligible_ids)
    common = dict(eligible_offsets=eligible_offsets, eligible_ids=eligible_ids,
                  dense_chunk_rows=2, k=2)
    sparse = exact_map_rank_tree(qmap, rmap, qid, rid, truth,
                                 dense_candidate_fraction=1.0, **common)
    dense = exact_map_rank_tree(qmap, rmap, qid, rid, truth,
                                dense_candidate_fraction=0.1, **common)
    assert sparse["dispatch"]["sparse_query_count"] == 1
    assert sparse["dispatch"]["dense_query_count"] == 0
    assert dense["dispatch"]["dense_query_count"] == 1
    assert dense["dispatch"]["dense_candidate_count_threshold"] == 4
    for got in (sparse, dense):
        np.testing.assert_array_equal(got["rank_strictly_closer"], oracle["rank_strictly_closer"])
        np.testing.assert_array_equal(got["rank_tie_count"], oracle["rank_tie_count"])
        got_ids = np.where(got["map_top15_reference_positions"] >= 0,
                           rid[np.maximum(got["map_top15_reference_positions"], 0)], -1)
        np.testing.assert_array_equal(got_ids, oracle["map_top15_reference_ids"])
        np.testing.assert_array_equal(got["map_top15_distance_squared"],
                                      oracle["map_top15_distance_squared"])
    dense_score = score_exact(qmap, rmap, qid, rid, truth, budgets=[1, 2], k=2,
                              eligible_offsets=eligible_offsets, eligible_ids=eligible_ids,
                              rank_result=dense)
    np.testing.assert_array_equal(dense_score["recall"], oracle["recall"])


def test_dense_chunked_rank_bounds_a_large_source_tie_group():
    nref = 2048
    qsrc = np.zeros((1, 3), dtype=np.float32)
    rsrc = np.ones((nref, 3), dtype=np.float32)
    qid = np.array([999999], dtype=np.int64)
    rid = np.arange(10_000, 10_000 + nref, dtype=np.int64)
    qmap = np.zeros((1, 2), dtype=np.float32)
    rmap = np.tile(np.array([[1.0, 0.0]], dtype=np.float32), (nref, 1))
    truth = build_truth(qsrc, rsrc, qid, rid, "squared_l2", k=15, chunk_rows=256)
    dense = exact_map_rank_tree(qmap, rmap, qid, rid, truth, k=15,
                                dense_candidate_fraction=0.5, dense_chunk_rows=nref)
    assert dense["dispatch"]["dense_query_count"] == 1
    assert dense["rank_strictly_closer"].shape == (nref,)
    np.testing.assert_array_equal(dense["rank_strictly_closer"], np.zeros(nref, dtype=np.int64))
    np.testing.assert_array_equal(dense["rank_tie_count"], np.full(nref, nref, dtype=np.int64))
    np.testing.assert_array_equal(rid[dense["map_top15_reference_positions"][0]], rid[:15])


def test_ckdtree_rank_matches_oracle_under_permutation_and_restricted_empty_view():
    qsrc, rsrc, qid, rid, qmap, rmap, truth = _case()
    perm = np.array([4, 2, 0, 3, 1])
    mask = rid != 99
    tree = exact_map_rank_tree(qmap, rmap[perm], qid, rid[perm], truth,
                               eligible_ref_mask=mask[perm], k=2)
    oracle = score_exact(qmap, rmap[perm], qid, rid[perm], truth, budgets=[1, 2, 3],
                         eligible_ref_mask=mask[perm], k=2)
    np.testing.assert_array_equal(tree["rank_strictly_closer"], oracle["rank_strictly_closer"])
    np.testing.assert_array_equal(tree["rank_tie_count"], oracle["rank_tie_count"])
    tree_ids = np.where(tree["map_top15_reference_positions"] >= 0,
                        rid[perm][np.maximum(tree["map_top15_reference_positions"], 0)], -1)
    np.testing.assert_array_equal(tree_ids, oracle["map_top15_reference_ids"])
    empty = np.zeros(len(rid), dtype=bool)
    no_view = exact_map_rank_tree(qmap, rmap, qid, rid, truth,
                                  eligible_ref_mask=empty, k=2)
    no_view_oracle = score_exact(qmap, rmap, qid, rid, truth, budgets=[1],
                                 eligible_ref_mask=empty, k=2)
    np.testing.assert_array_equal(no_view["rank_strictly_closer"], no_view_oracle["rank_strictly_closer"])
    np.testing.assert_array_equal(no_view["rank_tie_count"], no_view_oracle["rank_tie_count"])


def test_ckdtree_rank_matches_oracle_on_random_coordinates_and_query_eligibility():
    rng = np.random.default_rng(18)
    qsrc = rng.normal(size=(4, 3)).astype(np.float32)
    rsrc = rng.normal(size=(35, 3)).astype(np.float32)
    qids = np.array([100, 101, 102, 103], dtype=np.int64)
    rids = np.arange(200, 235, dtype=np.int64)
    truth = build_truth(qsrc, rsrc, qids, rids, "squared_l2", k=5, chunk_rows=9)
    qmap = rng.normal(size=(4, 2)).astype(np.float32)
    rmap = rng.normal(size=(35, 2)).astype(np.float32)
    elig = [rids[:20], rids[5:25], rids[10:30], rids[15:]]
    offsets = np.array([0, 20, 40, 60, 80], dtype=np.int64)
    eligible_ids = np.concatenate(elig)
    tree = exact_map_rank_tree(qmap, rmap, qids, rids, truth,
                               eligible_offsets=offsets, eligible_ids=eligible_ids, k=5)
    oracle = score_exact(qmap, rmap, qids, rids, truth, budgets=[3, 15], k=5,
                         eligible_offsets=offsets, eligible_ids=eligible_ids)
    accelerated = score_exact(qmap, rmap, qids, rids, truth, budgets=[3, 15], k=5,
                              eligible_offsets=offsets, eligible_ids=eligible_ids,
                              rank_result=tree)
    np.testing.assert_array_equal(tree["rank_strictly_closer"], oracle["rank_strictly_closer"])
    np.testing.assert_array_equal(tree["rank_tie_count"], oracle["rank_tie_count"])
    tree_ids = np.where(tree["map_top15_reference_positions"] >= 0,
                        rids[np.maximum(tree["map_top15_reference_positions"], 0)], -1)
    np.testing.assert_array_equal(tree_ids, oracle["map_top15_reference_ids"])
    np.testing.assert_array_equal(tree["map_top15_distance_squared"], oracle["map_top15_distance_squared"])
    np.testing.assert_allclose(accelerated["recall"], oracle["recall"], atol=0, rtol=0)


def test_exact_map_ties_match_scalar_boundary_oracle_and_loss_identity():
    qsrc, rsrc, qid, rid, qmap, rmap, truth = _case()
    result = score_exact(qmap, rmap, qid, rid, truth, budgets=[1, 2, 3],
                         query_source=qsrc, reference_source=rsrc,
                         source_metric="squared_l2", chunk_rows=2, k=2)
    # At B=1, three equal-distance map candidates split one slot equally.
    np.testing.assert_allclose(result["recall"][0], [1/3, 2/3, 1], atol=1e-15, rtol=0)
    assert np.all(result["rank_tie_count"][result["rank_strictly_closer"] >= 0] == 3)
    assert result["coverage"][0] == 1
    np.testing.assert_allclose(result["excluded_mass"][:, None] + result["eligible_but_missed"] + result["recall"],
                               1.0, atol=1e-15, rtol=0)
    excess = result["top15_source_distance_excess"]
    assert excess.shape == (1, 5)
    assert np.nanmax(excess) == 8


def test_permutation_and_duplicate_coordinates_do_not_change_scores():
    qsrc, rsrc, qid, rid, qmap, rmap, truth = _case()
    base = score_exact(qmap, rmap, qid, rid, truth, budgets=[1, 2, 3], k=2)
    perm = np.array([4, 2, 0, 3, 1])
    moved_truth = build_truth(qsrc, rsrc[perm], qid, rid[perm], "squared_l2", k=2, chunk_rows=1)
    # Reference order may change because truth is keyed by stable ID; the ID set
    # must remain identical.
    moved = score_exact(qmap, rmap[perm], qid, rid[perm], truth, budgets=[1, 2, 3], k=2)
    np.testing.assert_allclose(base["recall"], moved["recall"], atol=0, rtol=0)
    np.testing.assert_allclose(base["coverage"], moved["coverage"], atol=0, rtol=0)
    # Duplicate map coordinates for distinct IDs are an exact rank tie.
    assert np.max(base["rank_tie_count"]) == 3


def test_empty_view_has_zero_coverage_and_undefined_conditional_recall():
    _, _, qid, rid, qmap, rmap, truth = _case()
    result = score_exact(qmap, rmap, qid, rid, truth, budgets=[1, 2],
                         eligible_ref_mask=np.zeros(len(rid), dtype=bool), k=2)
    np.testing.assert_array_equal(result["coverage"], [0.0])
    np.testing.assert_array_equal(result["recall"], [[0.0, 0.0]])
    assert np.isnan(result["conditional_recall"]).all()
    assert result["eligible_reference_count"][0] == 0
    np.testing.assert_array_equal(result["excluded_mass"], [1.0])


def test_restricted_view_keeps_global_truth_denominator():
    _, _, qid, rid, qmap, rmap, truth = _case()
    # Keep only two of the three source-tied neighbors; coverage remains 2/3.
    mask = np.isin(rid, [1, 2])
    result = score_exact(qmap, rmap, qid, rid, truth, budgets=[1, 2],
                         eligible_ref_mask=mask, k=2)
    np.testing.assert_allclose(result["coverage"], [2/3], atol=1e-15, rtol=0)
    assert np.all(result["recall"] <= result["coverage"][:, None] + 1e-15)
    np.testing.assert_allclose(result["excluded_mass"][:, None] + result["eligible_but_missed"] + result["recall"],
                               1.0, atol=1e-15, rtol=0)


def test_scaled_budgets_use_per_query_view_count_with_half_up_rounding():
    _, _, qid, rid, qmap, rmap, truth = _case()
    mask = np.isin(rid, [1, 2, 3, 4])
    result = score_exact(qmap, rmap, qid, rid, truth, budgets=[1],
                         eligible_ref_mask=mask, scaled_fractions=[0.125, 0.375], k=2)
    # Four eligible references: 0.5 rounds to 1 and 1.5 rounds to 2.
    np.testing.assert_array_equal(result["requested_budget"], [[1, 1, 2]])
    np.testing.assert_array_equal(result["actual_budget"], [[1, 1, 2]])
    assert result["budget_labels"].tolist() == ["B1", "fraction_12.5pct", "fraction_37.5pct"]


def test_scaled_budget_rounds_against_full_population_then_clips_to_view():
    _, _, qid, rid, qmap, rmap, truth = _case()
    mask = rid == 1  # one eligible map reference, four in the full nonself population
    result = score_exact(qmap, rmap, qid, rid, truth, budgets=[1],
                         eligible_ref_mask=mask, scaled_fractions=[0.5], k=2)
    np.testing.assert_array_equal(result["full_reference_count_after_self_exclusion"], [4])
    np.testing.assert_array_equal(result["eligible_reference_count"], [1])
    np.testing.assert_array_equal(result["requested_budget"], [[1, 2]])
    np.testing.assert_array_equal(result["actual_budget"], [[1, 1]])
    np.testing.assert_allclose(result["requested_budget_over_full_reference_count"], [[0.25, 0.5]])
    np.testing.assert_allclose(result["actual_budget_over_eligible_reference_count"], [[1.0, 1.0]])


def test_truth_query_order_and_reference_identity_are_enforced():
    qsrc = np.array([[0.0], [4.0]], dtype=np.float32)
    rsrc = np.array([[1.0], [2.0], [5.0]], dtype=np.float32)
    qids = np.array([10, 11], dtype=np.int64)
    rids = np.array([1, 2, 3], dtype=np.int64)
    qmap = qsrc.copy()
    rmap = rsrc.copy()
    truth = build_truth(qsrc, rsrc, qids, rids, "squared_l2", k=2)
    with pytest.raises(ValueError, match="query IDs/order"):
        score_exact(qmap[::-1], rmap, qids[::-1], rids, truth, budgets=[1], k=2)
    replaced = rids.copy(); replaced[-1] = 4
    with pytest.raises(ValueError, match="exact source-truth reference set"):
        score_exact(qmap, rmap, qids, replaced, truth, budgets=[1], k=2)


def test_nonfinite_map_coordinates_fail_even_outside_eligible_view():
    _, _, qid, rid, qmap, rmap, truth = _case()
    bad = rmap.copy(); bad[-1, 0] = np.nan
    mask = rid != 4
    with pytest.raises(ValueError, match="reference map coordinates must be finite"):
        score_exact(qmap, bad, qid, rid, truth, budgets=[1], eligible_ref_mask=mask, k=2)


def test_map_top15_tie_selection_is_stable_id_deterministic():
    qsrc = np.array([[0.0]], dtype=np.float32)
    rsrc = np.ones((20, 1), dtype=np.float32)
    qids = np.array([-1], dtype=np.int64)
    rids = np.arange(20, dtype=np.int64)[::-1]
    qmap = np.zeros((1, 2), dtype=np.float32)
    rmap = np.tile(np.array([[1.0, 0.0]], dtype=np.float32), (20, 1))
    truth = build_truth(qsrc, rsrc, qids, rids, "squared_l2", k=2, chunk_rows=3)
    got = score_exact(qmap, rmap, qids, rids, truth, budgets=[1, 2, 3], k=2, chunk_rows=4)
    np.testing.assert_array_equal(got["map_top15_reference_ids"][0], np.arange(15))


def test_paired_bootstrap_is_deterministic_and_keeps_pairing():
    a = np.array([0.8, 0.5, 0.2])
    b = np.array([0.7, 0.4, 0.1])
    first = paired_query_bootstrap(a, b, n_boot=100, seed=7)
    second = paired_query_bootstrap(a, b, n_boot=100, seed=7)
    assert first == second
    assert first["mean_difference"] == pytest.approx(0.1)


def test_registered_report_binds_fixed_cohort_ids_and_registration(tmp_path):
    import hashlib
    import json
    from experiments.benchmark_20261019.report import make_registered_report

    _, _, qids, rids, qmap, rmap, truth = _case()
    scored = score_exact(qmap, rmap, qids, rids, truth, budgets=[1, 2, 3], k=2)
    ids_path = tmp_path / "dev.ids.npy"
    rows_path = tmp_path / "dev.rows.npy"
    labels_path = tmp_path / "field_eligible30.u128.npy"
    np.save(ids_path, qids)
    np.save(rows_path, np.array([1], dtype=np.int64))
    np.save(labels_path, np.asarray(["a"], dtype="U8"))
    file_sha = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()
    cohort_receipt = {
        "role_manifest_id": "manifest-123",
        "role_manifest_sha256": "manifest-file-sha",
        "dev_role_path": str(rows_path), "dev_role_sha256": file_sha(rows_path),
        "checks": {"test_role_or_test_labels_opened": False},
        "outputs": {labels_path.name: {"sha256": file_sha(labels_path)}},
    }
    cohort_path = tmp_path / "cohorts.json"
    cohort_path.write_text(json.dumps(cohort_receipt))
    registration_path = tmp_path / "reporting.json"
    registration_path.write_text(json.dumps({
        "schema": "benchmark-development-reporting-v1", "query_role": "dev_queries",
        "primary_budgets": [15, 250, 2000],
        "cohorts": {"minimum_queries": 2},
        "uncertainty": {"bootstrap_replicates": 2000, "seed": 20261019},
    }))
    report = make_registered_report(
        scored, query_ids=qids, query_role_ids_path=ids_path,
        query_role_ids_sha256=file_sha(ids_path), cohort_labels_path=labels_path,
        cohort_receipt_path=cohort_path, query_role_rows_path=rows_path,
        role_manifest_sha256="manifest-file-sha", reporting_registration_path=registration_path,
        role_manifest_id="manifest-123", score_identity_sha256="score-sha",
    )
    assert report["binding"]["query_ids_sha256"]
    assert report["binding"]["cohort_minimum_queries"] == 2
    assert report["binding"]["test_role_or_test_labels_opened"] is False
    assert [x["status"] for x in report["cohorts"]] == ["unsupported_minimum_queries"]
    with pytest.raises(ValueError, match="query IDs/order"):
        make_registered_report(
            scored, query_ids=qids + 1, query_role_ids_path=ids_path,
            query_role_ids_sha256=file_sha(ids_path), cohort_labels_path=labels_path,
            cohort_receipt_path=cohort_path, query_role_rows_path=rows_path,
            role_manifest_sha256="manifest-file-sha", reporting_registration_path=registration_path,
            role_manifest_id="manifest-123", score_identity_sha256="score-sha",
        )


def test_registered_report_accepts_truthful_role_specific_metadata_binding(tmp_path):
    import hashlib
    import json
    from experiments.benchmark_20261019.report import make_registered_report

    _, _, qids, rids, qmap, rmap, truth = _case()
    scored = score_exact(qmap, rmap, qids, rids, truth, budgets=[1, 2, 3], k=2)
    ids_path, rows_path = tmp_path / "dev.ids.npy", tmp_path / "dev.rows.npy"
    labels_path = tmp_path / "field.raw.npy"
    np.save(ids_path, qids)
    np.save(rows_path, np.array([10], dtype=np.int64))
    np.save(labels_path, np.asarray(["field-a"], dtype="U16"))
    file_sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
    upstream = tmp_path / "source-cohorts.json"
    upstream.write_text(json.dumps({
        "status": "complete",
        "role_manifest": {"manifest_id": "manifest-123", "sha256": "manifest-file-sha"},
        "roles": {"dev_queries": {"dimensions": {"field": {
            "labels": {"path": str(labels_path), "sha256": file_sha(labels_path)},
        }}}, "test_queries": {}},
    }))
    audit_path = tmp_path / "role-audit.json"
    audit_path.write_text(json.dumps({"status": "passed", "failures": [],
                                     "manifest_id": "manifest-123",
                                     "manifest_sha256": "manifest-file-sha"}))
    receipt_path = tmp_path / "binding.json"
    receipt_path.write_text(json.dumps({
        "schema": "benchmark-report-cohort-label-binding-v1",
        "role": "dev_queries", "role_manifest_id": "manifest-123",
        "role_manifest_sha256": "manifest-file-sha",
        "dimension": "field",
        "dev_role_path": str(rows_path), "dev_role_sha256": file_sha(rows_path),
        "source_cohort_receipt": {"path": str(upstream), "sha256": file_sha(upstream)},
        "role_audit": {"path": str(audit_path), "sha256": file_sha(audit_path)},
        "labels": {"path": str(labels_path), "sha256": file_sha(labels_path)},
        "checks": {"embedding_values_opened": False, "model_outputs_opened": False,
                   "scores_or_outcomes_opened": False},
        "test_metadata_labels_accessed": True,
        "outputs": {labels_path.name: {"sha256": file_sha(labels_path)}},
    }))
    registration_path = tmp_path / "reporting.json"
    registration_path.write_text(json.dumps({
        "schema": "benchmark-development-reporting-v1", "query_role": "dev_queries",
        "primary_budgets": [15, 250, 2000], "cohorts": {"minimum_queries": 1},
        "uncertainty": {"bootstrap_replicates": 2000, "seed": 20261019},
    }))
    report = make_registered_report(
        scored, query_ids=qids, query_role_ids_path=ids_path,
        query_role_ids_sha256=file_sha(ids_path), cohort_labels_path=labels_path,
        cohort_receipt_path=receipt_path, query_role_rows_path=rows_path,
        role_manifest_sha256="manifest-file-sha", reporting_registration_path=registration_path,
        role_manifest_id="manifest-123", score_identity_sha256="score-sha",
    )
    assert report["binding"]["metadata_only_test_labels_accessed"] is True
    assert report["binding"]["test_role_or_test_labels_opened"] is True
    assert report["cohorts"][0]["status"] == "scored"
    invalid = json.loads(receipt_path.read_text())
    invalid["role"] = "test_queries"
    receipt_path.write_text(json.dumps(invalid))
    with pytest.raises(ValueError, match="role-specific cohort binding"):
        make_registered_report(
            scored, query_ids=qids, query_role_ids_path=ids_path,
            query_role_ids_sha256=file_sha(ids_path), cohort_labels_path=labels_path,
            cohort_receipt_path=receipt_path, query_role_rows_path=rows_path,
            role_manifest_sha256="manifest-file-sha", reporting_registration_path=registration_path,
            role_manifest_id="manifest-123", score_identity_sha256="score-sha",
        )


def test_report_recipe_resolves_new_role_paths_from_replacement_manifest(tmp_path):
    import hashlib
    from experiments.benchmark_20261019.report import make_registered_report_from_manifest

    _, _, qids, rids, qmap, rmap, truth = _case()
    scored = score_exact(qmap, rmap, qids, rids, truth, budgets=[1, 2, 3], k=2)
    fresh = tmp_path / "replacement-sample-v2"
    fresh.mkdir()
    ids_path, rows_path = fresh / "dev.ids.npy", fresh / "dev.rows.npy"
    labels_path = fresh / "field_raw.u128.npy"
    np.save(ids_path, qids)
    np.save(rows_path, np.array([801], dtype=np.int64))
    np.save(labels_path, np.asarray(["field-a"], dtype="U16"))
    file_sha = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()
    manifest = {
        "dataset_id": "synthetic", "manifest_id": "replacement-sample-v2",
        "identity_status": "verified", "role_sizes": {"dev_queries": 1},
        "role_arrays": {"dev_queries": rows_path.name},
        "role_array_sha256": {"dev_queries": file_sha(rows_path)},
        "role_id_arrays": {"dev_queries": ids_path.name},
        "role_id_sha256": {"dev_queries": file_sha(ids_path)},
    }
    manifest_path = fresh / "manifest.json"
    manifest_path.write_text(json.dumps(manifest))
    manifest_sha = file_sha(manifest_path)
    cohort_receipt_path = fresh / "cohorts.json"
    cohort_receipt_path.write_text(json.dumps({
        "role_manifest_id": "replacement-sample-v2",
        "role_manifest_sha256": manifest_sha,
        "dev_role_path": str(rows_path), "dev_role_sha256": file_sha(rows_path),
        "checks": {"test_role_or_test_labels_opened": False},
        "outputs": {labels_path.name: {"sha256": file_sha(labels_path)}},
    }))
    registration_path = fresh / "reporting.json"
    registration_path.write_text(json.dumps({
        "schema": "benchmark-development-reporting-v1", "query_role": "dev_queries",
        "primary_budgets": [15, 250, 2000], "cohorts": {"minimum_queries": 1},
        "uncertainty": {"bootstrap_replicates": 2000, "seed": 20261019},
    }))
    report = make_registered_report_from_manifest(
        scored, query_ids=qids, role_manifest_path=manifest_path,
        cohort_labels_path=labels_path, cohort_receipt_path=cohort_receipt_path,
        reporting_registration_path=registration_path, score_identity_sha256="fresh-score-id")
    assert report["binding"]["role_manifest_id"] == "replacement-sample-v2"
    assert report["binding"]["role_manifest_path"] == str(manifest_path.resolve())
    assert report["binding"]["query_role_rows_path"] == str(rows_path.resolve())


def test_fresh_manifest_job_templates_cover_frozen_matrix_and_keep_tests_inert():
    from experiments.benchmark_20261019.job_templates import (
        PANELS, ROLE_COUNTS, _reference_count, build_template_matrix,
    )

    plan = build_template_matrix()
    assert plan["cell_count"] == 88
    assert plan["dataset_count"] == 8
    assert len(plan["truth_templates"]["dev"]) == 8
    assert len(plan["truth_templates"]["fitted_query_diagnostic"]) == 8
    assert len(plan["truth_templates"]["test"]) == 56
    assert all(item["executable"] is False and item["argv_template"] is None
               for item in plan["truth_templates"]["test"])
    assert len(plan["score_templates"]["dev"]) == 264
    assert len(plan["score_templates"]["fitted_query_diagnostic"]) == 264
    assert len(plan["score_templates"]["test"]) == 264
    assert all(item["executable"] is False for item in plan["score_templates"]["test"])
    assert all(item["argv_template"] is None for item in plan["score_templates"]["test"])
    heldout_truth = [item for item in plan["truth_templates"]["test"]
                     if item["canonical_panel"] == "ref_heldout_1000000"]
    assert len(heldout_truth) == 8
    assert all(item["required_gate_context"]["training_size"] == 0 for item in heldout_truth)
    assert all(item["required_gate_context"]["training_size"] > 0
               for item in plan["truth_templates"]["test"]
               if item["canonical_panel"] != "ref_heldout_1000000")
    assert plan["diagnostics"]["uncertainty"]["bootstrap_replicates"] == 2000
    assert plan["diagnostics"]["uncertainty"]["seed"] == 20261019
    fitted = plan["score_templates"]["fitted_query_diagnostic"][0]
    assert fitted["query_identity_component_binding"]["prefix_count"] == 4096
    assert plan["test_policy"]["no_boolean_override"] is True
    assert _reference_count(("train_512k", "proj_1m"), 524288) == 1572864
    assert _reference_count(("train_2m", "proj_4m"), 2000000) == 6000000
    assert _reference_count(("train_4m", "proj_8m"), 4000000) == 12000000
    assert ROLE_COUNTS["proj_1m"] == 1048576
    for size in (524288, 2000000, 4000000):
        scored_panels = {item["reference_panel"]: item["reference_count"]
                         for item in plan["score_templates"]["dev"]
                         if item["training_rows"] == size}
        expected = {p[1]: _reference_count(p[2], size) for p in PANELS
                    if p[3] == size or p[1] == "ref_heldout_1000000"}
        assert scored_panels and set(scored_panels.values()) == set(expected.values())
    assert plan["diagnostics"]["cohorts"]["datasets"]["openalex-denseon"] == [
        "raw field", "year bin", "work type"]
    assert all(len(job["reference_populations"]) == 3
               for job in plan["diagnostics"]["coordinate_collapse"]["jobs"])
    density = plan["density_curve_templates"]
    assert len(density["dev_truth"]) == 24
    assert len(density["test_truth"]) == 24
    assert len(density["dev_scores"]) == 120
    assert len(density["test_scores"]) == 120
    assert {item["reference_count"] for item in density["dev_scores"]} == {1000000, 2000000, 4000000}
    assert all(item["training_rows"] == 2000000 for item in density["dev_scores"])
    assert all(item["executable"] is False and item["argv_template"] is None
               for item in density["test_scores"])


def test_template_matrix_binds_synthetic_fresh_manifest_with_exact_registered_counts(tmp_path):
    from experiments.benchmark_20261019.job_templates import ROLE_COUNTS, build_template_matrix

    component_paths, component_shas = {}, {}
    for role in ("dev_queries", "test_queries"):
        path = tmp_path / f"{role}.components.npy"
        np.save(path, np.array([1, 2, 3], dtype=np.uint64))
        component_paths[role] = path.name
        component_shas[role] = hashlib.sha256(path.read_bytes()).hexdigest()
    role_arrays, role_array_sha, role_id_arrays, role_id_sha = {}, {}, {}, {}
    for role in ROLE_COUNTS:
        rows_path = tmp_path / f"{role}.rows.bin"
        ids_path = tmp_path / f"{role}.ids.bin"
        rows_path.write_bytes(f"synthetic rows {role}".encode())
        ids_path.write_bytes(f"synthetic IDs {role}".encode())
        role_arrays[role] = rows_path.name
        role_id_arrays[role] = ids_path.name
        role_array_sha[role] = hashlib.sha256(rows_path.read_bytes()).hexdigest()
        role_id_sha[role] = hashlib.sha256(ids_path.read_bytes()).hexdigest()
    manifest = {
        "dataset_id": "openalex-denseon", "manifest_id": "synthetic-fresh-exact-counts",
        "identity_status": "verified", "role_arrays": role_arrays,
        "role_array_sha256": role_array_sha, "role_id_arrays": role_id_arrays,
        "role_id_sha256": role_id_sha,
        "role_sizes": ROLE_COUNTS, "role_identity_component_arrays": component_paths,
        "role_identity_component_sha256": component_shas, "cohort_artifacts": {},
    }
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(json.dumps(manifest))
    plan = build_template_matrix(manifest_paths={"openalex-denseon": str(manifest_path)})
    binding = plan["datasets"]["openalex-denseon"]
    assert binding["manifest_id"] == manifest["manifest_id"]
    assert binding["manifest_sha256"] == hashlib.sha256(manifest_path.read_bytes()).hexdigest()
    assert binding["role_identity_component_arrays"]["dev_queries"]["sha256"] == component_shas["dev_queries"]
    assert binding["role_artifacts"]["proj_1m"]["ids_sha256"] == role_id_sha["proj_1m"]
    alex_scores = [item for item in plan["score_templates"]["test"]
                   if item["dataset"] == "openalex-denseon"]
    assert all(item["query_identity_component_binding"]["path"] == str(
        (tmp_path / component_paths["test_queries"]).resolve()) for item in alex_scores)


def test_partial_role_manifest_keeps_available_frozen_cells_and_marks_missing_rung(tmp_path):
    from experiments.benchmark_20261019.job_templates import ROLE_COUNTS, build_template_matrix

    component_paths, component_shas = {}, {}
    for role in ("dev_queries", "test_queries"):
        path = tmp_path / f"{role}.components.npy"
        np.save(path, np.array([1, 2], dtype=np.uint64))
        component_paths[role] = path.name
        component_shas[role] = hashlib.sha256(path.read_bytes()).hexdigest()
    role_arrays, role_array_sha, role_id_arrays, role_id_sha = {}, {}, {}, {}
    for role, count in ROLE_COUNTS.items():
        if role == "proj_8m":
            continue
        rows_path = tmp_path / f"{role}.rows.bin"
        ids_path = tmp_path / f"{role}.ids.bin"
        rows_path.write_bytes(f"synthetic rows {role}".encode())
        ids_path.write_bytes(f"synthetic IDs {role}".encode())
        role_arrays[role] = rows_path.name
        role_id_arrays[role] = ids_path.name
        role_array_sha[role] = hashlib.sha256(rows_path.read_bytes()).hexdigest()
        role_id_sha[role] = hashlib.sha256(ids_path.read_bytes()).hexdigest()
    manifest = {
        "schema": "latent-basemap-benchmark-partial-roles-v1",
        "dataset_id": "minilm-wikipedia-en", "manifest_id": "synthetic-wiki-partial-v1",
        "identity_status": "verified", "role_arrays": role_arrays,
        "role_array_sha256": role_array_sha, "role_id_arrays": role_id_arrays,
        "role_id_sha256": role_id_sha,
        "role_sizes": {role: count for role, count in ROLE_COUNTS.items() if role != "proj_8m"},
        "role_identity_component_arrays": component_paths,
        "role_identity_component_sha256": component_shas, "cohort_artifacts": {},
        "missing_roles": ["proj_8m"], "unavailable_training_sizes": [4000000],
        "available_benchmark_training_sizes": [524288, 2000000],
    }
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(json.dumps(manifest))
    plan = build_template_matrix(manifest_paths={"minilm-wikipedia-en": str(manifest_path)})

    binding = plan["datasets"]["minilm-wikipedia-en"]
    assert binding["available_training_sizes"] == [524288, 2000000]
    assert binding["unavailable_training_sizes"] == [4000000]
    assert binding["missing_roles"] == ["proj_8m"]
    assert binding["role_sizes"]["proj_4m"] == 4000000
    assert binding["role_sizes"]["train_4m"] == 4000000
    assert "proj_8m" not in binding["role_artifacts"]
    wiki_cells = [cell for cell in plan["unavailable_cells"] if cell["dataset"] == "minilm-wikipedia-en"]
    assert len(wiki_cells) == 3
    assert {cell["training_rows"] for cell in wiki_cells} == {4000000}
    assert all(cell["status"] == "unavailable_in_partial_role_manifest" for cell in wiki_cells)
    wiki_dev_truth = next(item for item in plan["truth_templates"]["dev"]
                          if item["dataset"] == "minilm-wikipedia-en")
    assert [panel["canonical_panel"] for panel in wiki_dev_truth["panels"]] == [
        "ref-train-512k", "ref_train_2m", "ref_heldout_1000000",
        "train_union_proj_3x", "train_union_proj_3x_2m"]
    wiki_test_truth = [item for item in plan["truth_templates"]["test"]
                       if item["dataset"] == "minilm-wikipedia-en"]
    assert len(wiki_test_truth) == 5
    wiki_scores = [item for item in plan["score_templates"]["dev"]
                   if item["dataset"] == "minilm-wikipedia-en"]
    assert len(wiki_scores) == 24
    assert all(item["training_rows"] in (524288, 2000000) for item in wiki_scores)
    assert not any(item["reference_count"] == 8000000 for item in wiki_scores)


def test_template_artifact_publication_refuses_overwrite(tmp_path, monkeypatch):
    import sys
    from experiments.benchmark_20261019 import job_templates

    output = tmp_path / "template.json"
    output.write_text("preserve this published artifact\n")
    monkeypatch.setattr(sys, "argv", ["job_templates", "--out", str(output)])
    with pytest.raises(SystemExit) as err:
        job_templates.main()
    assert err.value.code == 2
    assert output.read_text() == "preserve this published artifact\n"


def test_verified_source_store_top15_path_checks_role_order_and_reads_only_returned_neighbors(tmp_path, monkeypatch):
    from experiments.benchmark_20261019 import source_store

    manifest_path = tmp_path / "roles.json"
    manifest_path.write_text(json.dumps({"dataset_id": "synthetic", "manifest_id": "manifest-x",
                                        "source": {"metric": "cosine", "shape": [8, 2]}}))
    role_data = {
        "dev_queries": (np.array([4, 1], dtype=np.int64), np.array([10, 11], dtype=np.uint32)),
        "train_512k": (np.array([6, 2], dtype=np.int64), np.array([20, 21], dtype=np.uint32)),
        "proj_1m": (np.array([0, 3], dtype=np.int64), np.array([22, 23], dtype=np.uint32)),
    }
    manifest = json.loads(manifest_path.read_text())
    manifest["role_array_sha256"] = {key: f"rows-{key}" for key in role_data}
    manifest["role_id_sha256"] = {key: f"ids-{key}" for key in role_data}
    manifest_path.write_text(json.dumps(manifest))

    class FakeStore:
        def __init__(self):
            self.data = np.array([[1, 0], [0, 1], [-1, 0], [0, -1],
                                  [1, 1], [-1, -1], [.8, .6], [.6, .8]], dtype=np.float16)
            self.shape, self.dtype = self.data.shape, self.data.dtype
            self.identity = {"source_sha256": "fixture-source"}
            self.reads = []

        def read_rows(self, rows, dtype=None):
            rows = np.asarray(rows, dtype=np.int64)
            self.reads.append(rows.copy())
            return self.data[rows].astype(dtype or self.dtype, copy=True)

        def release(self):
            pass

        def close(self):
            pass

        def release(self):
            pass

    store = FakeStore()
    monkeypatch.setattr(truth_roles, "validate_manifest", lambda *a, **k: None)
    monkeypatch.setattr(truth_roles, "_role_arrays", lambda path, manifest, role: (
        role_data[role][0], role_data[role][1], tmp_path / f"{role}.rows.npy", tmp_path / f"{role}.ids.npy"))
    monkeypatch.setattr(source_store, "open_verified_store", lambda source: store)

    opened, qsrc, ref_rows, identity = metrics_module._open_bound_source_roles(
        manifest_path, "dev_queries", ["train_512k", "proj_1m"],
        np.array([10, 11]), np.array([20, 21, 22, 23]))
    assert opened is store
    np.testing.assert_array_equal(ref_rows, [6, 2, 0, 3])
    assert identity["query"]["rows_sha256"] == "rows-dev_queries"
    assert identity["reference_roles"][1]["ids_sha256"] == "ids-proj_1m"
    assert store.reads[0].tolist() == [4, 1]
    assert len(store.reads) == 1  # reference role rows are not materialized

    result = {"map_top15_reference_positions": np.array([[0, 2, -1], [2, 3, -1]])}
    excess, receipt = metrics_module._top15_source_excess(
        store, ref_rows, qsrc, result, np.array([0.1, 0.2], dtype=np.float32), "cosine")
    assert np.isfinite(excess[:, :2]).all()
    assert np.isnan(excess[:, 2]).all()
    assert store.reads[1].tolist() == [6, 0, 3]
    assert receipt["unique_reference_positions"] == 3
    assert receipt["read_policy"] == "only unique returned map-top-15 source vectors"

    with pytest.raises(ValueError, match="query IDs/order"):
        metrics_module._open_bound_source_roles(
            manifest_path, "dev_queries", ["train_512k"],
            np.array([11, 10]), np.array([20, 21]))


def test_synthetic_cli_scores_map_ranks_through_source_excess_into_receipt(tmp_path, monkeypatch):
    import sys
    from experiments.benchmark_20261019.truth import save_truth

    class FakeStore:
        def __init__(self):
            self.data = np.array([
                [1.0, 0.0],  # query source vector
                [1.0, 0.0], [0.9, 0.1], [0.0, 1.0], [-1.0, 0.0], [0.0, -1.0],
            ], dtype=np.float16)
            self.shape, self.dtype = self.data.shape, self.data.dtype
            self.identity = {"backend": "synthetic-f16-store", "source_sha256": "fixture"}
            self.reads = []

        def read_rows(self, rows, dtype=None):
            rows = np.asarray(rows, dtype=np.int64)
            self.reads.append((rows.copy(), np.dtype(dtype or self.dtype)))
            return self.data[rows].astype(dtype or self.dtype, copy=True)

        def release(self):
            pass

        def close(self):
            pass

    store = FakeStore()
    qids = np.array([99], dtype=np.int64)
    rids = np.array([10, 11, 12, 13, 14], dtype=np.int64)
    qsrc = store.read_rows([0])
    rsrc = store.data[1:]
    truth = build_truth(qsrc, rsrc, qids, rids, "cosine", k=2)
    truth_dir = tmp_path / "truth"
    save_truth(truth, truth_dir)

    qmap = np.array([[0.0, 0.0]], dtype=np.float32)
    rmap = np.array([[0.0, 0.0], [0.5, 0.0], [1.0, 0.0],
                      [2.0, 0.0], [3.0, 0.0]], dtype=np.float32)
    query_map, reference_map = tmp_path / "qmap.npy", tmp_path / "rmap.npy"
    query_ids, reference_ids = tmp_path / "qids.npy", tmp_path / "rids.npy"
    np.save(query_map, qmap); np.save(reference_map, rmap)
    np.save(query_ids, qids); np.save(reference_ids, rids)
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(json.dumps({"dataset_id": "synthetic"}))
    output = tmp_path / "score"
    identity = {
        "manifest_path": str(manifest_path.resolve()), "manifest_sha256": "synthetic-manifest",
        "manifest_id": "synthetic-manifest-id", "source_store_identity": store.identity,
        "query": {"role": "dev_queries", "rows_sha256": "qrows", "ids_sha256": "qids"},
        "reference_roles": [{"role": "train_512k", "rows_sha256": "rrows", "ids_sha256": "rids"}],
        "arithmetic_metric": "cosine", "source_dtype": np.dtype(store.dtype).str,
        "source_shape": list(store.shape),
    }
    monkeypatch.setattr(metrics_module, "_open_bound_source_roles",
                        lambda *a, **k: (store, qsrc, np.arange(1, 6, dtype=np.int64), identity))
    monkeypatch.setattr(sys, "argv", [
        "metrics", "--query-map", str(query_map), "--reference-map", str(reference_map),
        "--query-ids", str(query_ids), "--reference-ids", str(reference_ids),
        "--truth-dir", str(truth_dir), "--out", str(output),
        "--query-identity", "query-ordered-hash", "--reference-identity", "reference-set-hash",
        "--code-id", "synthetic-code", "--config",
        json.dumps({"dataset_id": "synthetic", "method": "synthetic-map",
                    "training_rows": 5, "reference_panel": "ref-train-512k",
                    "query_role": "dev_queries", "role_manifest_id": "synthetic-manifest-id"}),
        "--map-device", "tree", "--role-manifest", str(manifest_path),
        "--query-source-role", "dev_queries", "--reference-source-role", "train_512k",
        "--source-metric", "cosine", "--k", "2",
    ])

    metrics_module._cli()

    summary = json.loads((output / "summary.json").read_text())
    positions = np.load(output / "map_top15_reference_positions.npy")
    ids = np.load(output / "map_top15_reference_ids.npy")
    excess = np.load(output / "top15_source_distance_excess.npy")
    np.testing.assert_array_equal(rids[positions[0]], ids[0])
    assert summary["source_distance_excess"]["source_dtype"] == "<f2"
    assert summary["identity"]["source_role_identity"]["query"]["role"] == "dev_queries"
    assert np.isfinite(excess[0]).all()
    assert all(dtype == np.dtype("float16") for _, dtype in store.reads)


def test_paired_method_comparison_requires_matching_provenance_and_reports_pp_ratio():
    from experiments.benchmark_20261019.report import compare_methods

    identity = {
        "query_ids_sha256": "q-order", "reference_ids_set_sha256": "r-set",
        "truth_identity_sha256": "truth", "map_dimensions": 2,
        "reference_count": 100, "training_rows": 50,
        "reference_panel": "ref-train", "query_role": "dev_queries",
    }
    a = {"budgets": np.array([15]), "recall": np.array([[0.8], [0.6]]),
         "comparison_identity": {**identity, "method": "N2"}}
    b = {"budgets": np.array([15]), "recall": np.array([[0.4], [0.4]]),
         "comparison_identity": {**identity, "method": "U2"}}
    result = compare_methods(a, b, budget=15, n_boot=100, seed=3)
    assert result["method_a_mean_recall"] == pytest.approx(0.7)
    assert result["method_b_mean_recall"] == pytest.approx(0.4)
    assert result["method_a_minus_b_percentage_points"] == pytest.approx(30)
    assert result["method_a_over_b_ratio"] == pytest.approx(1.75)
    assert result["paired_difference_percentage_points"]["mean_difference"] == pytest.approx(30)
    b_bad = {**b, "comparison_identity": {**b["comparison_identity"], "query_ids_sha256": "wrong"}}
    with pytest.raises(ValueError, match="registered query/reference identity"):
        compare_methods(a, b_bad, budget=15)
    b_zeros = {**b, "recall": np.zeros((2, 1))}
    result_zero = compare_methods(a, b_zeros, budget=15, n_boot=100, seed=3)
    assert result_zero["method_a_over_b_ratio"] is None


def test_paired_method_comparison_uses_family_groups_for_cohort_intervals():
    from experiments.benchmark_20261019.report import compare_methods

    identity = {
        "query_ids_sha256": "q", "reference_ids_set_sha256": "r",
        "truth_identity_sha256": "truth", "map_dimensions": 2,
        "reference_count": 100, "training_rows": 50,
        "reference_panel": "ref-train", "query_role": "dev_queries",
    }
    a = {"budgets": np.array([250]), "recall": np.array([[.8], [.8], [.2], [.2]]),
         "comparison_identity": {**identity, "method": "N2"}}
    b = {"budgets": np.array([250]), "recall": np.array([[.4], [.4], [.1], [.1]]),
         "comparison_identity": {**identity, "method": "U2"}}
    groups = np.array([10, 10, 20, 30])
    labels = np.array(["Supported", "Supported", "Supported", "Unknown"])
    report = compare_methods(a, b, budget=250, seed=20261019, n_boot=100,
                             groups=groups, cohort_labels=labels, cohort_min_queries=2)
    assert report["uncertainty"]["resampling_unit"] == "family"
    assert report["uncertainty"]["query_count"] == 4
    assert report["uncertainty"]["family_count"] == 3
    assert report["uncertainty"]["largest_family_query_count"] == 2
    rows = {row["cohort"]: row for row in report["cohort_comparisons"]}
    assert rows["Supported"]["status"] == "scored"
    assert rows["Supported"]["bootstrap_resampling_units"] == 2
    assert rows["Supported"]["family_count"] == 2
    assert rows["Supported"]["largest_family_query_count"] == 2
    assert rows["Supported"]["effect"]["paired_difference"]["unit"] == "group"
    assert rows["Unknown"]["status"] == "unsupported_unknown"


def test_exact_geometry_diagnostics_are_permutation_stable_and_report_boundary_ties():
    from experiments.benchmark_20261019.report import exact_geometry_diagnostics

    qsrc = np.array([[0.0]], dtype=np.float32)
    rsrc = np.array([[0.0], [1.0], [-1.0], [2.0]], dtype=np.float32)
    qmap = qsrc.astype(np.float32)
    rmap = rsrc.astype(np.float32)
    qids = np.array([10], dtype=np.int64)
    rids = np.array([10, 20, 30, 40], dtype=np.int64)
    result = exact_geometry_diagnostics(qsrc, rsrc, qmap, rmap, qids, rids,
                                        "squared_l2", k_values=(1, 2),
                                        reference_chunk_rows=2)
    assert result["metrics"]["1"]["trustworthiness"] == pytest.approx(1)
    assert result["metrics"]["1"]["continuity"] == pytest.approx(1)
    assert result["metrics"]["1"]["Q_NX"] == pytest.approx(1)
    assert result["metrics"]["1"]["R_NX"] == pytest.approx(1)
    assert result["metrics"]["1"]["source_boundary_tie_query_fraction"] == pytest.approx(1)
    assert result["query_reference_ids_same_set"] is False
    order = np.array([3, 1, 0, 2])
    permuted = exact_geometry_diagnostics(qsrc, rsrc[order], qmap, rmap[order], qids,
                                          rids[order], "squared_l2", k_values=(1, 2),
                                          reference_chunk_rows=3)
    assert permuted["metrics"] == result["metrics"]


def test_geometry_penalty_normalizer_has_zero_at_worst_rank_and_isometry_at_one():
    from experiments.benchmark_20261019.report import exact_geometry_diagnostics

    qsrc = np.array([[0.0]], dtype=np.float32)
    rsrc = np.array([[0.0], [1.0], [2.0], [3.0], [4.0]], dtype=np.float32)
    ids = np.array([10, 20, 30, 40, 50], dtype=np.int64)
    qids = ids[:1]
    qmap = np.array([[0.0]], dtype=np.float32)
    # Reverse the four non-self ranks: for M=4, k=1, the max penalty is 3
    # and trustworthiness/continuity must normalize to exactly zero.
    reversed_map = np.array([[0.0], [4.0], [3.0], [2.0], [1.0]], dtype=np.float32)
    worst = exact_geometry_diagnostics(qsrc, rsrc, qmap, reversed_map, qids, ids,
                                       "squared_l2", k_values=(1,))
    assert worst["metrics"]["1"]["trustworthiness"] == pytest.approx(0.0)
    assert worst["metrics"]["1"]["continuity"] == pytest.approx(0.0)
    identity = exact_geometry_diagnostics(qsrc, rsrc, qmap, rsrc.astype(np.float32), qids, ids,
                                         "squared_l2", k_values=(1,))
    assert identity["metrics"]["1"]["trustworthiness"] == pytest.approx(1.0)
    assert identity["metrics"]["1"]["continuity"] == pytest.approx(1.0)


def test_growth_stability_procrustes_and_exact_coordinate_collapse():
    from experiments.benchmark_20261019.report import (
        coordinate_collapse_diagnostics, growth_stability_diagnostics,
    )

    x = np.array([[0., 0.], [1., 0.], [0., 2.], [3., 4.]], dtype=np.float32)
    rotation = np.array([[0., -1.], [1., 0.]])
    y = (2.5 * x @ rotation + np.array([9., -3.])).astype(np.float32)
    ids = np.array([1, 2, 3, 4], dtype=np.int64)
    report = growth_stability_diagnostics(x, ids, y, ids, pair_count=100, seed=20261019)
    assert report["fitted_scale"] == pytest.approx(0.4, abs=1e-6)
    assert report["orthogonal_transform_determinant"] == pytest.approx(1.0)
    assert report["aligned_movement"]["p95"] < 1e-5
    assert report["distance_spearman"]["rho_2m_vs_4m"] == pytest.approx(1.0)

    coords = np.array([[0., 0.], [0., 0.], [1., 1.], [1., 1.], [1., 1.]], dtype=np.float32)
    digests = np.array([b"a", b"b", b"c", b"c", b"c"])
    collapsed = coordinate_collapse_diagnostics(coords, digests, np.arange(5, dtype=np.int64))
    assert collapsed["collapsed_groups"] == 1
    assert collapsed["affected_rows"] == 2
    assert collapsed["largest_group"] == 2


def test_registered_geometry_diagnostics_reject_unregistered_panel_parameters(tmp_path):
    import json
    from experiments.benchmark_20261019.report import bind_registered_diagnostics

    registration = {
        "schema": "benchmark-diagnostics-registration-v1",
        "bounded_geometry": {"panel": "all 4096 dev_queries in their frozen order",
                             "k_values": [5, 15, 50, 100, 250, 500, 1000]},
        "test_access": "sealed during development",
    }
    path = tmp_path / "diagnostics.json"
    path.write_text(json.dumps(registration))
    result = {"query_count": 4096, "k_values": [5, 15, 50, 100, 250, 500, 1000],
              "rank_tie_policy": "distance-then-canonical-stable-ID"}
    bound = bind_registered_diagnostics(
        result, path, diagnostic="bounded_geometry",
        panel=registration["bounded_geometry"]["panel"],
        artifact_sha256={"queries": "query-sha"},
    )
    assert bound["registration_binding"]["test_access"] == "sealed during development"
    assert bound["registration_binding"]["artifact_sha256"]["queries"] == "query-sha"
    with pytest.raises(ValueError, match="panel differs"):
        bind_registered_diagnostics(result, path, diagnostic="bounded_geometry",
                                    panel="test_queries")


def test_rank_override_matches_cpu_oracle_and_checks_identity_eligibility():
    qsrc, rsrc, qid, rid, qmap, rmap, truth = _case()
    oracle = score_exact(qmap, rmap, qid, rid, truth, budgets=[1, 2, 3], k=2)
    rank = {
        "query_ids_sha256": truth["query_ids_sha256"],
        "reference_ids_set_sha256": truth["reference_ids_set_sha256"],
        "rank_strictly_closer": oracle["rank_strictly_closer"],
        "rank_tie_count": oracle["rank_tie_count"],
        "map_top15_reference_positions": np.full_like(oracle["map_top15_reference_ids"], -1),
        "map_top15_distance_squared": oracle["map_top15_distance_squared"],
        "backend": "test-rank-override",
    }
    # Map stable IDs back to positions for the rank-result interface.
    id_to_position = {int(value): ix for ix, value in enumerate(rid)}
    for ix in np.ndindex(rank["map_top15_reference_positions"].shape):
        value = int(oracle["map_top15_reference_ids"][ix])
        rank["map_top15_reference_positions"][ix] = id_to_position[value] if value >= 0 else -1
    got = score_exact(qmap, rmap, qid, rid, truth, budgets=[1, 2, 3], k=2,
                      rank_result=rank)
    np.testing.assert_array_equal(got["rank_strictly_closer"], oracle["rank_strictly_closer"])
    np.testing.assert_array_equal(got["rank_tie_count"], oracle["rank_tie_count"])
    np.testing.assert_allclose(got["recall"], oracle["recall"], atol=0, rtol=0)
    np.testing.assert_array_equal(got["map_top15_reference_ids"], oracle["map_top15_reference_ids"])

    wrong = dict(rank)
    wrong["query_ids_sha256"] = "wrong-order"
    with pytest.raises(ValueError, match="GPU rank query identity"):
        score_exact(qmap, rmap, qid, rid, truth, budgets=[1], k=2, rank_result=wrong)


def test_gpu_distance_kernel_arithmetic_matches_scalar_map_oracle_on_cpu():
    torch = pytest.importorskip("torch")
    from experiments.benchmark_20261019.map_rank_gpu import _device_distances
    from experiments.benchmark_20261019.metrics import _map_distance
    rng = np.random.default_rng(17)
    for dims in (2, 3, 7):
        q = rng.normal(size=(4, dims)).astype(np.float64)
        refs = rng.normal(size=(19, dims)).astype(np.float64)
        got = _device_distances(torch, torch.as_tensor(q), torch.as_tensor(refs)).numpy()
        expected = np.stack([_map_distance(row, refs) for row in q])
        np.testing.assert_array_equal(got, expected)


def test_gpu_top15_selector_keeps_smallest_stable_ids_at_oversized_tie():
    torch = pytest.importorskip("torch")
    from experiments.benchmark_20261019.map_rank_gpu import _select_lex15
    ids = torch.arange(40, 0, -1, dtype=torch.int64)
    dist = torch.ones(40, dtype=torch.float64)
    pos = torch.arange(40, dtype=torch.int64)
    got_d, got_ids, got_pos = _select_lex15(torch, dist, ids, pos, 15)
    np.testing.assert_array_equal(got_ids.numpy(), np.arange(1, 16))
    np.testing.assert_array_equal(got_pos.numpy(), np.arange(39, 24, -1))
    np.testing.assert_array_equal(got_d.numpy(), np.ones(15))


def test_empty_gpu_rank_override_must_match_empty_eligibility():
    _, _, qid, rid, qmap, rmap, truth = _case()
    base = score_exact(qmap, rmap, qid, rid, truth, budgets=[1, 2], k=2,
                       eligible_ref_mask=np.zeros(len(rid), dtype=bool))
    rank = {
        "query_ids_sha256": truth["query_ids_sha256"],
        "reference_ids_set_sha256": truth["reference_ids_set_sha256"],
        "rank_strictly_closer": np.full_like(base["rank_strictly_closer"], -1),
        "rank_tie_count": np.zeros_like(base["rank_tie_count"]),
        "map_top15_reference_positions": np.full_like(base["map_top15_reference_ids"], -1),
        "map_top15_distance_squared": np.full_like(base["map_top15_distance_squared"], np.inf),
        "backend": "test-empty-ranks",
    }
    got = score_exact(qmap, rmap, qid, rid, truth, budgets=[1, 2], k=2,
                      eligible_ref_mask=np.zeros(len(rid), dtype=bool), rank_result=rank)
    np.testing.assert_array_equal(got["recall"], base["recall"])
    np.testing.assert_array_equal(got["coverage"], base["coverage"])
    with pytest.raises(ValueError, match="eligibility disagrees"):
        score_exact(qmap, rmap, qid, rid, truth, budgets=[1, 2], k=2,
                    eligible_ref_mask=np.ones(len(rid), dtype=bool), rank_result=rank)


def test_indexed_source_role_view_reads_only_requested_role_chunks(tmp_path):
    from experiments.benchmark_20261019.truth_roles import IndexedEmbeddingRole, _pairings
    source = np.arange(60, dtype=np.float16).reshape(20, 3)
    path = tmp_path / "source.npy"
    np.save(path, source)
    mapped = np.load(path, mmap_mode="r", allow_pickle=False)
    selected_rows = np.array([17, 2, 11, 5], dtype=np.int64)
    view = IndexedEmbeddingRole(mapped, selected_rows, gather_chunk_rows=2)
    assert view.shape == (4, 3)
    assert view.dtype == np.float16
    np.testing.assert_array_equal(view[1:3], source[[2, 11]].astype(np.float32))
    assert view[1:3].dtype == np.float32
    np.testing.assert_array_equal(np.asarray(view), source[selected_rows].astype(np.float32))
    pairs = dict(_pairings())
    assert pairs["ref-train-2m"] == ["train_2m"]
    assert pairs["3x-train-4m"] == ["train_4m", "proj_8m"]
    assert all("test_queries" not in roles for roles in pairs.values())


def test_source_dtype_staging_is_bounded_byte_identical_and_preserves_order(tmp_path):
    source = np.arange(120, dtype=np.float16).reshape(40, 3)
    path = tmp_path / "stage-source.npy"
    np.save(path, source)
    mapped = np.load(path, mmap_mode="r", allow_pickle=False)
    rows = np.array([1, 8, 17, 29], dtype=np.int64)
    staged, receipt = _stage_reference_vectors(mapped, rows, max_bytes=rows.size * 3 * 2,
                                              chunk_rows=2)
    assert receipt["enabled"] is True
    assert receipt["byte_identical_source_dtype"] is True
    assert receipt["dtype"] == "float16"
    assert staged.dtype == source.dtype
    assert receipt["sha256"] == __import__("hashlib").sha256(staged.tobytes()).hexdigest()
    np.testing.assert_array_equal(staged, source[rows])
    rejected, no_stage = _stage_reference_vectors(mapped, rows, max_bytes=staged.nbytes - 1)
    assert rejected is None and no_stage["enabled"] is False
    assert no_stage["bytes"] == staged.nbytes


def test_reference_outer_gpu_truth_passes_match_cpu_oracle_on_cpu_device():
    torch = pytest.importorskip("torch")
    from experiments.benchmark_20261019.truth_gpu import (
        _audit_full_truth_scalar, _capture_streamed_reference_outer, _truth_cutoff_gpu,
    )
    q = np.array([[0., 0.], [1., 1.]], dtype=np.float32)
    r = np.array([[0., 0.], [1., 0.], [-1., 0.], [1., 0.], [3., 0.]], dtype=np.float32)
    qi = np.array([99, 100], dtype=np.int64)
    ri = np.array([99, 1, 2, 3, 4], dtype=np.int64)
    cutoffs = _truth_cutoff_gpu(torch, q, r, qi, ri, "squared_l2", 2, 1, 2,
                                torch.device("cpu"), resident_reference_bytes=0)
    offsets, ids, weights, eligible, strict, ties = _capture_streamed_reference_outer(
        torch, q, r, qi, ri, cutoffs, "squared_l2", 2, 1, 2, torch.device("cpu"))
    oracle = build_truth(q, r, qi, ri, "squared_l2", k=2, chunk_rows=2)
    np.testing.assert_array_equal(cutoffs, oracle["cutoff"])
    np.testing.assert_array_equal(offsets, oracle["offsets"])
    np.testing.assert_array_equal(ids, oracle["ids"])
    np.testing.assert_array_equal(weights, oracle["weights"])
    np.testing.assert_array_equal(eligible, oracle["eligible_counts"])
    assert np.all(strict < 2) and np.all(ties > 0)
    witness = _audit_full_truth_scalar(torch, q, r, qi, ri, "squared_l2", 2,
                                       oracle, np.array([0]), 2, torch.device("cpu"))
    assert witness["passed"] and witness["exact_id_witnesses"] == 1


def test_test_score_inference_receipt_binds_method_train_ids_and_coordinates(tmp_path):
    coordinates = tmp_path / "test.coords.npy"
    ids = tmp_path / "test.ids.npy"
    np.save(coordinates, np.zeros((2, 2), dtype=np.float32))
    np.save(ids, np.array([10, 20], dtype=np.int64))
    from experiments.benchmark_20261019.truth import file_sha256

    receipt = {
        "status": "complete", "purpose": "inference", "dataset": "synthetic",
        "method": "N2", "training_size": 512000,
        "test_gate": {"purpose": "inference", "dataset": "synthetic",
                      "context": {"method": "N2", "training_size": 512000}},
        "test_ids_path": str(ids), "test_ids_sha256": file_sha256(ids),
        "coordinates": {"path": str(coordinates), "sha256": file_sha256(coordinates)},
    }
    _validate_test_inference_receipt(
        receipt, dataset="synthetic", method="N2", training_rows=512000,
        query_coordinates=str(coordinates), query_ids=str(ids))
    with pytest.raises(ValueError, match="method differs"):
        _validate_test_inference_receipt(
            receipt, dataset="synthetic", method="U2", training_rows=512000,
            query_coordinates=str(coordinates), query_ids=str(ids))
    with pytest.raises(ValueError, match="IDs differ"):
        _validate_test_inference_receipt(
            receipt, dataset="synthetic", method="N2", training_rows=512000,
            query_coordinates=str(coordinates), query_ids=str(tmp_path / "other.ids.npy"))


def test_test_gate_training_size_is_zero_only_for_training_independent_heldout():
    assert _test_panel_training_size("ref_heldout_1000000", 524288) == 0
    assert _test_panel_training_size("ref-train-512k", 524288) == 524288
    assert _test_panel_training_size("train_union_proj_3x", 524288) == 524288


def test_synthetic_truth_grant_metadata_flows_into_positive_score_consumer(tmp_path, monkeypatch):
    """Exercise authorized test truth, persisted gate metadata, then score gate."""
    import sys
    from experiments.benchmark_20261019.test_gate import require_test_gate

    def sha(path):
        h = hashlib.sha256()
        with Path(path).open("rb") as stream:
            for block in iter(lambda: stream.read(1 << 20), b""):
                h.update(block)
        return h.hexdigest()

    def bind(path):
        path = Path(path).resolve()
        return {"path": str(path), "sha256": sha(path)}

    def write_json(path, obj):
        path = Path(path)
        path.write_text(json.dumps(obj, sort_keys=True) + "\n")
        return path

    # A real synthetic role manifest and aligned selector/ID artifacts let the
    # same gate verifier used in production enforce the full binding contract.
    roles_dir = tmp_path / "roles"
    roles_dir.mkdir()
    query_rows_path, query_ids_path = roles_dir / "test.rows.npy", roles_dir / "test.ids.npy"
    ref_rows_path, ref_ids_path = roles_dir / "heldout.rows.npy", roles_dir / "heldout.ids.npy"
    np.save(query_rows_path, np.array([0], dtype=np.int64))
    np.save(query_ids_path, np.array([100], dtype=np.int64))
    np.save(ref_rows_path, np.arange(1, 17, dtype=np.int64))
    np.save(ref_ids_path, np.arange(11, 27, dtype=np.int64))
    source_receipt = write_json(tmp_path / "source-receipt.json", {"status": "verified"})
    manifest = {
        "dataset_id": "synthetic", "manifest_id": "synthetic-roles-v1",
        "identity_status": "verified", "role_arrays": {
            "test_queries": str(query_rows_path), "ref_heldout": str(ref_rows_path)},
        "role_array_sha256": {"test_queries": sha(query_rows_path), "ref_heldout": sha(ref_rows_path)},
        "role_id_arrays": {"test_queries": str(query_ids_path), "ref_heldout": str(ref_ids_path)},
        "role_id_sha256": {"test_queries": sha(query_ids_path), "ref_heldout": sha(ref_ids_path)},
        "role_sizes": {"test_queries": 1, "ref_heldout": 16},
        "source": {"metric": "cosine on L2-normalized source vectors",
                   "shape": [17, 2], "dtype": "float32"},
        "source_store_identity": {"verification_receipt_path": str(source_receipt),
                                  "verification_receipt_sha256": sha(source_receipt)},
    }
    manifest_path = write_json(roles_dir / "manifest.json", manifest)
    code_path = write_json(tmp_path / "gate-bound-code.json", {"version": "synthetic"})
    audit_path = write_json(tmp_path / "role-audit.json", {"status": "passed"})
    freeze_path = write_json(tmp_path / "freeze.json", {"status": "frozen"})

    def issue_gate(*, purpose, context, artifacts, grant_id):
        grant = {
            "id": grant_id, "dataset": "synthetic", "purpose": purpose,
            "context": context, "role_manifest": bind(manifest_path),
            "role_audit": bind(audit_path),
            "query_selector": bind(query_rows_path), "query_ids": bind(query_ids_path),
            "code": [bind(code_path)],
            "artifacts": {name: bind(path) for name, path in artifacts.items()},
        }
        grant["role_audit"]["manifest_sha256"] = sha(manifest_path)
        # The audited manifest digest is part of the role-audit content.
        audit_path.write_text(json.dumps({"status": "passed",
                                          "manifest_sha256": sha(manifest_path)}))
        grant["role_audit"] = bind(audit_path)
        gate_path = write_json(tmp_path / f"{grant_id}.gate.json", {
            "schema": "benchmark-sealed-test-gate-v1", "status": "authorized",
            "issued_by": "/root", "issued_utc": "2026-01-01T00:00:00+00:00",
            "stage": "frozen_evaluation",
            "policy": {"prior_sealed_roles_remain_excluded": True,
                       "no_recipe_selection_from_test": True,
                       "report_all_registered_completed": True},
            "freeze": bind(freeze_path), "grants": [grant],
        })
        return {"test_gate_path": str(gate_path), "test_gate_sha256": sha(gate_path),
                "test_gate_grant": grant_id}

    # Truth runner is stubbed only at the source/device boundary. The manager
    # gate and its saved receipt are real and hash checked.
    query_vectors = np.array([[1., 0.]], dtype=np.float32)
    reference_vectors = np.resize(np.array([[1., 0.], [0., 1.], [-1., 0.]], dtype=np.float32), (16, 2))
    source = np.concatenate([query_vectors, reference_vectors])
    source_shape, source_dtype = source.shape, source.dtype

    class Store:
        shape = source_shape
        ndim = 2
        dtype = source_dtype
        identity = {"backend": "synthetic"}

        def __getitem__(self, rows):
            return source[rows]

        def __len__(self):
            return source.shape[0]

        def close(self):
            pass

    monkeypatch.setattr(truth_roles, "validate_manifest", lambda *a, **k: None)
    monkeypatch.setattr(truth_roles, "_open_verified_source_store",
                        lambda *a, **k: (Store(), {"synthetic": True}, None))

    def role_arrays(_manifest_path, _manifest, role):
        if role == "test_queries":
            return np.array([0]), np.array([100]), query_rows_path, query_ids_path
        assert role == "ref_heldout"
        return np.arange(1, 17), np.arange(11, 27), ref_rows_path, ref_ids_path

    monkeypatch.setattr(truth_roles, "_role_arrays", role_arrays)
    monkeypatch.setattr(truth_roles, "_stage_reference_vectors", lambda *a, **k: (None, {"enabled": False}))

    from experiments.benchmark_20261019.truth import build_truth

    def fake_truth_gpu(q, r, qi, ri, metric, **kwargs):
        materialized_refs = r[:] if hasattr(r, "__getitem__") and not isinstance(r, np.ndarray) else r
        truth = build_truth(q, materialized_refs, qi, ri, metric, k=min(15, len(ri)))
        truth["cuda_receipt"] = {"global_scalar_witnesses": {"passed": True}}
        return truth

    monkeypatch.setattr(truth_roles, "build_truth_gpu", fake_truth_gpu)
    source_artifacts = {
        "source_verification_receipt": str(source_receipt),
        "test_query_selector": str(query_rows_path), "test_query_ids": str(query_ids_path),
        "reference_selector_ref_heldout": str(ref_rows_path),
        "reference_ids_ref_heldout": str(ref_ids_path),
    }
    truth_gate = issue_gate(
        purpose="truth", context={"reference_panel": "ref_heldout_1000000", "training_size": 0},
        artifacts=source_artifacts, grant_id="truth-grant")
    truth_roles.build_density_truth(
        manifest_path, tmp_path / "truth-output", only_panels=["ref-heldout"],
        query_role="test_queries", training_size=512000,
        test_gate_specs={"ref-heldout": truth_gate}, test_artifacts=source_artifacts)
    truth_dir = tmp_path / "truth-output" / "synthetic" / "test_queries__ref-heldout"
    truth_meta = json.loads((truth_dir / "truth.json").read_text())
    assert truth_meta["training_size"] == 0
    assert truth_meta["test_embeddings_opened"] is True
    assert truth_meta["test_query_vectors_opened"] is True
    assert truth_meta["test_gate"]["purpose"] == "truth"

    # Produce a test inference receipt with an independently checked inference
    # grant, then score it through the actual CLI and score-purpose grant.
    query_map, ref_map = tmp_path / "query-map.npy", tmp_path / "ref-map.npy"
    np.save(query_map, np.array([[0., 0.]], dtype=np.float32))
    np.save(ref_map, np.resize(np.array([[0., 0.], [1., 0.], [0., 1.]], dtype=np.float32), (16, 2)))
    inference_model = write_json(tmp_path / "inference-model.json", {"fixed": True})
    inference_artifacts = {"model": str(inference_model)}
    inference_gate = issue_gate(
        purpose="inference", context={"method": "N2", "training_size": 512000},
        artifacts=inference_artifacts, grant_id="inference-grant")
    inference_receipt = {
        "status": "complete", "purpose": "inference", "dataset": "synthetic",
        "method": "N2", "training_size": 512000,
        "test_gate": require_test_gate(
            inference_gate, purpose="inference", dataset="synthetic",
            role_manifest_path=manifest_path,
            context={"method": "N2", "training_size": 512000},
            artifacts=inference_artifacts),
        "test_ids_path": str(query_ids_path), "test_ids_sha256": sha(query_ids_path),
        "coordinates": {"path": str(query_map), "sha256": sha(query_map)},
    }
    inference_receipt_path = write_json(tmp_path / "inference-complete.json", inference_receipt)
    score_artifacts = {
        "query_coordinates": str(query_map), "reference_coordinates": str(ref_map),
        "query_ids": str(query_ids_path), "reference_ids": str(ref_ids_path),
        "coordinate_receipt": str(inference_receipt_path),
        "truth_manifest": str(truth_dir / "truth.json"),
        "truth_offsets": str(truth_dir / "offsets.i64.npy"),
        "truth_ids": str(truth_dir / "ids.i64.npy"),
        "truth_weights": str(truth_dir / "weights.f64.npy"),
        "truth_eligible_counts": str(truth_dir / "eligible-counts.i64.npy"),
        "truth_source_cutoff": str(truth_dir / "source-cutoff.f32.npy"),
        "source_selector_test_queries": str(query_rows_path),
        "source_ids_test_queries": str(query_ids_path),
        "source_selector_ref_heldout": str(ref_rows_path),
        "source_ids_ref_heldout": str(ref_ids_path),
        "source_verification_receipt": str(source_receipt),
    }
    score_gate = issue_gate(
        purpose="score", context={"reference_panel": "ref_heldout_1000000",
                                  "training_size": 0, "method": "N2"},
        artifacts=score_artifacts, grant_id="score-grant")

    class ScoreSourceStore:
        identity = {"backend": "synthetic-test-score-source"}
        shape = source.shape
        dtype = source.dtype

        def read_rows(self, rows, dtype=None):
            values = source[np.asarray(rows, dtype=np.int64)]
            return values.astype(dtype, copy=False) if dtype is not None else values

        def close(self):
            pass

        def release(self):
            pass

    fake_source_role_identity = {
        "manifest_id": "synthetic-roles-v1", "manifest_path": str(manifest_path.resolve()),
        "arithmetic_metric": "cosine", "source_dtype": "<f4", "source_shape": [17, 2],
        "source_store_identity": {"verification_receipt_path": str(source_receipt),
                                   "verification_receipt_sha256": sha(source_receipt)},
        "query": {"role": "test_queries", "rows": 1, "rows_path": str(query_rows_path),
                  "rows_sha256": sha(query_rows_path), "ids_path": str(query_ids_path),
                  "ids_sha256": sha(query_ids_path), "prefix_rows": None},
        "reference_roles": [{"role": "ref_heldout", "rows": 16,
                             "rows_path": str(ref_rows_path), "rows_sha256": sha(ref_rows_path),
                             "ids_path": str(ref_ids_path), "ids_sha256": sha(ref_ids_path)}],
    }

    score_source_opens = {"count": 0}

    def fake_open_test_score_source(*_args, **_kwargs):
        score_source_opens["count"] += 1
        return ScoreSourceStore(), source[:1], np.arange(1, 17, dtype=np.int64), fake_source_role_identity

    monkeypatch.setattr(metrics_module, "_open_bound_source_roles", fake_open_test_score_source)
    monkeypatch.setattr("sys.argv", [
        "metrics", "--query-map", str(query_map), "--reference-map", str(ref_map),
        "--query-ids", str(query_ids_path), "--reference-ids", str(ref_ids_path),
        "--truth-dir", str(truth_dir), "--out", str(tmp_path / "score-output"),
        "--query-identity", "synthetic-test-query", "--reference-identity", "synthetic-heldout",
        "--code-id", "synthetic", "--role-manifest", str(manifest_path),
        "--coordinate-receipt", str(inference_receipt_path),
        "--test-gate-path", score_gate["test_gate_path"],
        "--test-gate-sha256", score_gate["test_gate_sha256"],
        "--test-gate-grant", score_gate["test_gate_grant"],
        "--query-source-role", "test_queries", "--reference-source-role", "ref_heldout",
        "--source-metric", "cosine",
        "--config", json.dumps({"dataset_id": "synthetic", "identity_status": "verified",
                                "query_role": "test_queries", "training_rows": 512000,
                                "reference_panel": "ref_heldout_1000000", "method": "N2",
                                "source_metric": "cosine"}),
    ])
    metrics_module._cli()
    score_summary = json.loads((tmp_path / "score-output" / "summary.json").read_text())
    assert score_summary["test_gate"]["purpose"] == "score"
    assert score_summary["test_inference_receipt"]["sha256"] == sha(inference_receipt_path)
    assert score_summary["source_distance_excess"] is not None
    assert score_source_opens["count"] == 1

    # A substituted reference selector is rejected by the score gate before
    # the source-role adapter can open the vector store or read any rows.
    wrong_selector = tmp_path / "wrong-heldout-selector.npy"
    np.save(wrong_selector, np.arange(16, dtype=np.int64))
    bad_artifacts = dict(score_artifacts)
    bad_artifacts["source_selector_ref_heldout"] = str(wrong_selector)
    bad_score_gate = issue_gate(
        purpose="score", context={"reference_panel": "ref_heldout_1000000",
                                  "training_size": 0, "method": "N2"},
        artifacts=bad_artifacts, grant_id="score-grant-substituted-selector")
    bad_argv = list(sys.argv)
    bad_argv[bad_argv.index("--test-gate-path") + 1] = bad_score_gate["test_gate_path"]
    bad_argv[bad_argv.index("--test-gate-sha256") + 1] = bad_score_gate["test_gate_sha256"]
    bad_argv[bad_argv.index("--test-gate-grant") + 1] = bad_score_gate["test_gate_grant"]
    monkeypatch.setattr("sys.argv", bad_argv)
    with pytest.raises(ValueError, match="consumed artifact path mismatch"):
        metrics_module._cli()
    assert score_source_opens["count"] == 1

