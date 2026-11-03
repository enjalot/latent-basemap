import numpy as np

from build_spill_graph import merge_topk, row_lexsort


def test_row_lexsort_matches_numpy_for_repeated_keys():
    rng = np.random.default_rng(42)
    primary = rng.integers(0, 10, (512, 143))
    secondary = rng.integers(-2, 3, (512, 143))
    np.testing.assert_array_equal(row_lexsort(primary, secondary, np),
                                  np.lexsort((secondary, primary), axis=1))


def test_merge_matches_independent_dictionary_oracle():
    rng = np.random.default_rng(100)
    candidates = rng.integers(-1, 64, (32, 143))
    scores = rng.integers(-10, 11, candidates.shape).astype(np.float32) / 10
    scores[:, 0] = np.nan
    scores[:, 1] = np.inf
    rows = np.arange(32)
    empty = np.full((32, 15), 64, dtype=np.uint32)
    got, cosine = merge_topk(empty, np.full(empty.shape, -np.inf, dtype=np.float32),
                             candidates, scores, rows, 64)
    for i in rows:
        best = {}
        for key, value in zip(candidates[i], scores[i]):
            if 0 <= key < 64 and key != i and np.isfinite(value):
                best[key] = max(value, best.get(key, -np.inf))
        ordered = sorted(best, key=lambda key: (-best[key], key))[:15]
        np.testing.assert_array_equal(got[i], ordered)
        np.testing.assert_array_equal(cosine[i], [best[key] for key in ordered])


def test_merge_is_associative_and_excludes_self_duplicates_and_invalid_ids():
    old_ids = np.full((1, 3), 20, dtype=np.uint32)
    old_scores = np.full((1, 3), -np.inf)
    a = np.array([[0, 1, 1, 2, 20]])
    sa = np.array([[1., .8, .9, .7, 99.]])
    b = np.array([[3, 4, 1, -1]])
    sb = np.array([[.7, .95, .85, 99.]])
    first = merge_topk(old_ids, old_scores, a, sa, np.array([0]), 20)
    sequential = merge_topk(*first, b, sb, np.array([0]), 20)
    joint = merge_topk(old_ids, old_scores, np.concatenate([a,b],axis=1), np.concatenate([sa,sb],axis=1), np.array([0]), 20)
    np.testing.assert_array_equal(sequential[0], [[4,1,2]])
    np.testing.assert_array_equal(sequential[0], joint[0])
    np.testing.assert_allclose(sequential[1], joint[1])
