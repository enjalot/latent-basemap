import numpy as np

from qualify_selection import retained_pool_rows


def test_eval_is_fixed_all_matching_pool_rows_removed_and_priority_refills():
    # Ref/query a,b stay fixed, including any within-role repeats; the repeated
    # pool-only family c keeps its earliest priority. v16 includes embedded NULs.
    hashes = np.array([b'a', b'a', b'b', b'c', b'a', b'c', b'd', b'b', b'e'], dtype='V16')
    original = hashes.copy()
    keep = retained_pool_rows(hashes, 3)
    np.testing.assert_array_equal(keep, [3, 6, 8])
    np.testing.assert_array_equal(hashes, original)
    assert len(np.unique(hashes[keep])) == len(keep)
    assert not np.isin(hashes[keep], hashes[:3]).any()
    assert set(keep[:2]).issubset(keep[:3])
