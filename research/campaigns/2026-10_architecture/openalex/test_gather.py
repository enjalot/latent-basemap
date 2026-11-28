from pathlib import Path
import sys

import numpy as np
import pyarrow as pa
import pytest

sys.path.insert(0, str(Path(__file__).parent))
import gather


def test_scattered_source_rows_join_original_store_order():
    ids = np.array([100, 4, 12, 7, 200], dtype="<u4")
    order = np.argsort(ids)
    local, destinations = gather.group_selection(ids[order], order, {"row_min": 4, "row_max": 12})
    assert local.tolist() == [0, 3, 8]
    assert destinations.tolist() == [1, 3, 2]
    assert ids[destinations].tolist() == [4, 7, 12]
    assert gather.group_selection(ids[order], order, {"row_min": 20, "row_max": 99})[0].size == 0


def embedding_table(rows, vectors):
    return pa.table({"row": rows, "embedding": pa.FixedSizeListArray.from_arrays(
        pa.array(vectors.ravel(), type=pa.float16()), gather.DIMENSIONS)})


def test_vector_gather_preserves_half_precision_bits_and_checks_source_identity():
    vectors = np.zeros((3, gather.DIMENSIONS), dtype="<f2")
    vectors[0, 0], vectors[1, 0], vectors[2, 0] = 1, -1, .5
    group = {"row_min": 8, "row_max": 10}
    table = embedding_table([8, 9, 10], vectors)
    selected, norms = gather.decoded_vectors(table, np.array([0, 2]), group)
    assert selected.tobytes() == vectors[[0, 2]].tobytes()
    assert norms.tolist() == [1, .5]
    with pytest.raises(ValueError, match="source rows"):
        gather.decoded_vectors(embedding_table([9, 8, 10], vectors), np.array([0]), group)
    vectors[0, 0] = np.nan
    with pytest.raises(ValueError, match="finite"):
        gather.decoded_vectors(embedding_table([8, 9, 10], vectors), np.array([0]), group)
