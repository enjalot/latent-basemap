import importlib.util
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import cohort


def test_projection_includes_flagged_retractions_but_no_nonsearchable_rows():
    flags = np.array([0, 1, 2, 3, 4, 5, 6, 7, 1], dtype="u1")
    rows = np.concatenate(list(cohort.selected_blocks(flags, block_rows=3)))
    assert rows.dtype == np.dtype("<u4")
    assert rows.tolist() == [1, 3, 5, 7, 8]
    original = np.arange(18, dtype="<f4").reshape(9, 2)
    compact = original[rows]
    assert compact[1].tobytes() == original[3].tobytes()
