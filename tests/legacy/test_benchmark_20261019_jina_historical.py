import numpy as np
import pytest

from experiments.benchmark_20261019.resolve_jina_historical_queries import translate


def test_preserved_shuffle_maps_through_corpus_samples_not_global_offsets():
    provenance = {'perm': np.array([5, 2, 0, 4, 1, 3]),
                  'fineweb_idx': np.array([7, 9]), 'rpj_idx': np.array([2, 4]),
                  'pile_idx': np.array([1, 8])}
    rows, corpus, local = translate(provenance, np.array([0, 1, 4]), [0, 100, 200])
    np.testing.assert_array_equal(rows, [208, 102, 9])
    np.testing.assert_array_equal(corpus, [2, 1, 0])
    np.testing.assert_array_equal(local, [8, 2, 9])
    provenance['perm'][-1] = 5
    with pytest.raises(ValueError, match='repeated or missing'):
        translate(provenance, np.array([0]), [0, 100, 200])
