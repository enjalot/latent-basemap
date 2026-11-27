import numpy as np
import pytest

from experiments.benchmark_20261019.method_comparison_report_3d_adapter_v1 import validate_pair_identity


def result(method, dims=3, *, train=2_000_000, query_role='dev_queries', query_sha='q',
           truth_sha='truth', panel='ref_train_2m'):
    n=4; budgets=6
    identity={'method':method,'map_dimensions':dims,'training_rows':train,
        'query_role':query_role,'query_ids_sha256':query_sha,'reference_panel':panel,
        'reference_count':2_000_000,'reference_ids_set_sha256':'refs',
        'truth_identity_sha256':truth_sha}
    return {'dataset_id':'openalex-denseon','comparison_identity':identity,
        'budget_labels':np.asarray(['B15','B250','B2000','fraction_0.01pct','fraction_0.1pct','fraction_1pct']),
        'budgets':np.asarray([15,250,2000,1,2,3]),
        'recall':np.zeros((n,budgets)), 'coverage':np.ones(n),
        'conditional_recall':np.zeros((n,budgets)), 'excluded_mass':np.zeros((n,budgets)),
        'eligible_but_missed':np.zeros((n,budgets)),
        'rank_min_one_based':np.ones(n,dtype=np.int32), 'rank_max_one_based':np.ones(n,dtype=np.int32),
        'truth_offsets':np.arange(n+1,dtype=np.int64), 'truth_ids':np.arange(n,dtype=np.int64),
        'truth_weights':np.ones(n),
        'categories_15_250_2000_beyond_excluded':np.zeros((n,4),dtype=np.int64)}


def test_accepts_exact_registered_three_dimensional_method_pair():
    assert validate_pair_identity(result('N3'),result('U3-d'))


@pytest.mark.parametrize('dims', [2, 4, None])
def test_rejects_non_three_dimensional_scores(dims):
    with pytest.raises(ValueError,match='dimension must be 3'):
        validate_pair_identity(result('N3',dims),result('U3-d'))


def test_rejects_wrong_method_pair():
    with pytest.raises(ValueError,match='exactly the N3 and U3-d'):
        validate_pair_identity(result('N2'),result('U3-d'))


def test_rejects_mismatched_training_size_or_query_population():
    with pytest.raises(ValueError,match='training_rows'):
        validate_pair_identity(result('N3'),result('U3-d',train=4_000_000))
    with pytest.raises(ValueError,match='query_ids_sha256'):
        validate_pair_identity(result('N3'),result('U3-d',query_sha='other'))
