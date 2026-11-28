import numpy as np
import pytest

from experiments.benchmark_20261019.derive_jina_multilingual_family_v4 import merge_family_block


def test_merge_replaces_only_requested_family_range():
    base = np.full(12, np.void(b"a" * 16), dtype="V16")
    replacement = np.full(12, np.void(b"b" * 16), dtype="V16")
    merged = merge_family_block(base, replacement, 4, 9)
    assert np.array_equal(merged[:4], base[:4])
    assert np.array_equal(merged[4:9], replacement[4:9])
    assert np.array_equal(merged[9:], base[9:])
    assert np.array_equal(base, np.full(12, np.void(b"a" * 16), dtype="V16"))


@pytest.mark.parametrize("start,stop", [(-1, 2), (2, 2), (2, 13)])
def test_merge_rejects_invalid_bounds(start, stop):
    keys = np.zeros(12, dtype="V16")
    with pytest.raises(ValueError):
        merge_family_block(keys, keys, start, stop)


def test_merge_rejects_wrong_dtype_or_shape():
    with pytest.raises(ValueError):
        merge_family_block(np.zeros(4, dtype="u8"), np.zeros(4, dtype="u8"), 0, 2)
    with pytest.raises(ValueError):
        merge_family_block(np.zeros(4, dtype="V16"), np.zeros(3, dtype="V16"), 0, 2)
