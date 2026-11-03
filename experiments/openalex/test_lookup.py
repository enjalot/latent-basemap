import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent))
from lookup import PAGE, RECORD, resolve


def test_lookup_pages_and_integer_precision():
    packed = np.array([(100, 9), (2**32 + 1, 2), (2**53 + 1, 8)], dtype=RECORD)
    directory = np.array([(100, 0, 2), (2**53 + 1, 2, 1)], dtype=PAGE)
    assert resolve(directory, packed, ["W99", "W100", "W4294967297", "W9007199254740993", "W9007199254740994"]) == [None, 9, 2, 8, None]


@pytest.mark.parametrize("key", ["W-1", "W1/foo", "W18446744073709551616", "bad"])
def test_malformed_ids_fail_before_binary_lookup(key):
    with pytest.raises(ValueError):
        resolve(np.zeros(0, dtype=PAGE), np.zeros(0, dtype=RECORD), [key])
