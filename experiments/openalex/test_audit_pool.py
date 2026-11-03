from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from audit_pool import family_report


def test_family_audit_catches_distinct_rows_with_same_effective_input():
    hashes = np.array([b"a", b"b", b"c", b"c", b"b", b"d", b"d"], dtype="V16")
    roles = {"reference": {"offset": 0, "rows": 2}, "query": {"offset": 2, "rows": 1},
             "pool": {"offset": 3, "rows": 4}}
    result = family_report(hashes, roles)
    assert result["unique_families"] == 4
    assert result["duplicate_families"] == 3
    assert result["rows_in_duplicate_families"] == 6
    assert result["evaluation_pool_overlap_families"] == 2
    assert result["reference_query_overlap_families"] == 0
