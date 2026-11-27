import numpy as np
import pytest

from experiments.benchmark_20261019.repair_jina_pile_family_keys import (
    labels_and_omissions,
    labels_for_batches,
)


def _partition(values, cuts):
    files = []
    file_start = 0
    for file_stop in cuts:
        stream = values[file_start:file_stop]
        batches = [np.asarray(stream[i:i + 3], dtype=np.int64)
                   for i in range(0, len(stream), 3)]
        files.append(batches)
        file_start = file_stop
    if file_start < len(values):
        stream = values[file_start:]
        files.append([np.asarray(stream[i:i + 3], dtype=np.int64)
                      for i in range(0, len(stream), 3)])
    return files


def test_family_keys_are_invariant_to_batch_and_file_partitioning():
    # The ordered stream spans several documents. In particular, a no-reset
    # batch and a file boundary both begin in the middle of a document.
    rows = np.asarray([0, 1, 2, 3, 4, 5, 6, 0, 1, 2, 3, 4, 0, 1, 2, 3],
                      dtype=np.int64)
    reference = np.concatenate(list(labels_for_batches(_partition(rows, [5, 12]))) )

    for batch_rows in (1, 2, 3, 4, 7, 16):
        files = []
        # Same ordered source rows, but different batch and parquet boundaries.
        for left, right in ((0, 2), (2, 9), (9, len(rows))):
            file_values = rows[left:right]
            files.append([file_values[i:i + batch_rows]
                          for i in range(0, len(file_values), batch_rows)])
        observed = np.concatenate(list(labels_for_batches(files)))
        np.testing.assert_array_equal(observed, reference)
    assert len(np.unique(reference)) == 3
    assert np.all(reference[:7] == reference[0])
    assert np.all(reference[7:12] == reference[7])
    assert np.all(reference[12:] == reference[12])


def test_leading_continuation_and_batch_without_zero_keep_current_family():
    files = [
        [np.asarray([0, 1, 2], dtype=np.int64),
         np.asarray([3, 4, 5], dtype=np.int64)],
        [np.asarray([6, 7, 8, 9], dtype=np.int64)],
    ]
    observed = np.concatenate(list(labels_for_batches(files)))
    assert len(np.unique(observed)) == 1
    assert bytes(observed[0]).hex() == "aec3b271dcfa45aa2ee730233127ead4"


def test_discontinuous_chunk_index_fails_closed():
    files = [[np.asarray([0, 1, 3], dtype=np.int64)]]
    with pytest.raises(ValueError, match="discontinuity"):
        list(labels_for_batches(files))


def test_source_cannot_begin_with_ambiguous_continuation():
    with pytest.raises(ValueError, match="begins with a nonzero"):
        list(labels_for_batches([[np.asarray([5, 6], dtype=np.int64)]]))


def test_original_batch_prefix_mask_is_explicit_and_exact():
    files = [
        [np.asarray([0, 1, 2], dtype=np.int64),
         np.asarray([3, 4, 0, 1], dtype=np.int64)],
        [np.asarray([2, 3, 0], dtype=np.int64)],
    ]
    results = list(labels_and_omissions(files))
    masks = np.concatenate([omitted for _, omitted in results])
    # The old extractor omitted rows 3:5 and the first two rows in the next
    # file. The batch beginning with a new document is fully assigned.
    np.testing.assert_array_equal(masks, [False, False, False, True, True,
                                          False, False, True, True, False])
