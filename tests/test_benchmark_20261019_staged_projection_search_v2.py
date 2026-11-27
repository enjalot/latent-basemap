import numpy as np

from experiments.benchmark_20261019.qualify_staged_projection_search_v2 import compare_search_pair


def test_raw_candidate_order_change_does_not_fail_identical_final_results():
    source_candidates = np.array([[9, 3, 7, 5], [4, 1, 8, 2]], dtype=np.int64)
    staged_candidates = np.array([[7, 9, 5, 3], [2, 8, 1, 4]], dtype=np.int64)
    q = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32)
    neighbors = np.array([[3, 5], [1, 2]], dtype=np.int32)
    similarities = np.array([[0.9, 0.8], [0.95, 0.7]], dtype=np.float32)
    result = compare_search_pair(q, q.copy(), source_candidates, staged_candidates,
                                 neighbors, neighbors.copy(), similarities,
                                 similarities.copy())
    assert result["normalizer_byte_exact"]
    assert not result["raw_candidate_order_byte_equal"]
    assert result["raw_candidate_order_mismatch_rows"] == 2
    assert result["raw_candidate_order_mismatch_query_rows"] == [0, 1]
    assert result["candidate_set_equal"] and result["candidate_set_mismatch_rows"] == 0
    assert result["final_neighbors_byte_equal"] and result["final_similarities_byte_equal"]
    assert result["accepted"]


def test_final_neighbor_or_similarity_difference_rejects():
    candidates = np.array([[1, 2, 3]], dtype=np.int64)
    q = np.ones((1, 2), dtype=np.float32)
    neighbors = np.array([[1, 2]], dtype=np.int32)
    scores = np.array([[0.8, 0.6]], dtype=np.float32)
    different_neighbors = neighbors.copy(); different_neighbors[0, 0] = 3
    different_scores = scores.copy(); different_scores[0, 1] = 0.5
    a = compare_search_pair(q, q.copy(), candidates, candidates.copy(), neighbors,
                            different_neighbors, scores, scores.copy())
    b = compare_search_pair(q, q.copy(), candidates, candidates.copy(), neighbors,
                            neighbors.copy(), scores, different_scores)
    assert not a["accepted"] and not a["final_neighbors_byte_equal"]
    assert not b["accepted"] and not b["final_similarities_byte_equal"]


def test_normalized_input_mismatch_rejects_even_if_outputs_happen_to_match():
    candidates = np.array([[1, 2]], dtype=np.int64)
    qa = np.array([[1.0, 0.0]], dtype=np.float32)
    qb = np.array([[1.0, -0.0]], dtype=np.float32)
    neighbors = np.array([[1]], dtype=np.int32)
    scores = np.array([[1.0]], dtype=np.float32)
    result = compare_search_pair(qa, qb, candidates, candidates.copy(), neighbors,
                                 neighbors.copy(), scores, scores.copy())
    assert not result["normalizer_byte_exact"]
    assert not result["accepted"]


def test_candidate_set_change_is_diagnostic_if_final_results_match():
    q = np.array([[1.0, 0.0]], dtype=np.float32)
    source = np.array([[1, 2, 3]], dtype=np.int64)
    staged = np.array([[1, 2, 4]], dtype=np.int64)
    neighbors = np.array([[1, 2]], dtype=np.int32)
    scores = np.array([[1.0, 0.8]], dtype=np.float32)
    result = compare_search_pair(q, q.copy(), source, staged, neighbors,
                                 neighbors.copy(), scores, scores.copy())
    assert not result["candidate_set_equal"]
    assert result["candidate_set_mismatch_query_rows"] == [0]
    assert result["accepted"]


def test_signed_zero_similarity_bytes_are_a_final_mismatch():
    q = np.array([[1.0, 0.0]], dtype=np.float32)
    candidates = np.array([[1, 2]], dtype=np.int64)
    neighbors = np.array([[1]], dtype=np.int32)
    source_scores = np.array([[0.0]], dtype=np.float32)
    staged_scores = np.array([[-0.0]], dtype=np.float32)
    result = compare_search_pair(q, q.copy(), candidates, candidates.copy(), neighbors,
                                 neighbors.copy(), source_scores, staged_scores)
    assert not result["final_similarities_byte_equal"]
    assert result["final_similarity_mismatch_rows"] == [0]
    assert not result["accepted"]


def test_shape_or_dtype_mismatch_is_rejected():
    import pytest
    q = np.ones((1, 2), dtype=np.float32)
    candidates = np.array([[1, 2]], dtype=np.int64)
    neighbors = np.array([[1]], dtype=np.int32)
    scores = np.array([[0.8]], dtype=np.float32)
    with pytest.raises(ValueError, match="normalized query arrays"):
        compare_search_pair(q, q.astype(np.float64), candidates, candidates.copy(),
                            neighbors, neighbors.copy(), scores, scores.copy())
    with pytest.raises(ValueError, match="neighbor arrays"):
        compare_search_pair(q, q.copy(), candidates, candidates.copy(), neighbors,
                            neighbors.astype(np.int64), scores, scores.copy())
    with pytest.raises(ValueError, match="candidate arrays"):
        compare_search_pair(q, q.copy(), candidates, candidates[:, :1], neighbors,
                            neighbors.copy(), scores, scores.copy())
