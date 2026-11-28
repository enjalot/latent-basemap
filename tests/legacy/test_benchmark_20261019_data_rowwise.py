import hashlib
import json

import numpy as np
import pytest

from experiments.benchmark_20261019.data_rowwise import build_role_indices, global_source_row_indices


COUNTS = {
    'train_512k': 2, 'train_2m': 4, 'train_4m': 6,
    'dev_queries': 2, 'test_queries': 2, 'ref_heldout': 2,
    'proj_1m': 2, 'proj_4m': 4, 'proj_8m': 6,
}


def _sidecar(path, array):
    np.save(path, array, allow_pickle=False)
    return {'path': str(path), 'sha256': hashlib.sha256(path.read_bytes()).hexdigest()}


def _args(tmp_path, *, counts=COUNTS, n_components=18):
    n = n_components * 2
    row_ids = np.arange(n, dtype=np.uint64) + 1000
    family = np.repeat(np.arange(n_components, dtype=np.uint64), 2)
    vectors = np.repeat(np.arange(n_components, dtype=np.uint64), 2).astype('<u8')
    bindings = [_sidecar(tmp_path / f'{name}.npy', array) for name, array in
                [('ids', row_ids), ('family', family), ('vectors', vectors)]]
    return {
        'dataset_id': 'rowwise-smoke', 'output_dir': tmp_path / 'roles',
        'candidate_rows': np.arange(n, dtype=np.int64), 'row_ids': row_ids,
        'family_keys': {'family': family}, 'vector_digests': vectors,
        'protected_rows': np.empty(0, dtype=np.int64),
        'source': {'embedding_path': '/not/read/source.npy', 'shape': [n, 3],
                   'dtype': 'float32', 'metric': 'cosine', 'preprocessing': 'synthetic',
                   'row_id_path': '/not/read/ids.npy', 'row_id_dtype': 'uint64'},
        'identity_audit': {'status': 'verified_smoke', 'family_ids': {'family': 'synthetic'},
                           'exact_vector_digests': {'path': 'synthetic'},
                           'protected_exclusions': {'path': 'none'},
                           'receipt_sha256': 'f' * 64, 'sidecars': bindings},
        'seed': 13, 'role_counts': counts,
    }


def test_rowwise_builder_binds_ordering_and_exact_nested_roles(tmp_path):
    args = _args(tmp_path)
    manifest = build_role_indices(**args)
    assert manifest['role_policy']['ordering_id'] == 'uniform-row-priority-component-ownership-v1'
    assert len(manifest['role_policy']['allocation_code_sha256']) == 64
    assert len(manifest['role_policy']['rowwise_allocator_code_sha256']) == 64
    assert manifest['selection_receipt']['rowwise_sampling']['permutation_cursor_final'] <= 36
    roles = {name: np.load(args['output_dir'] / path, allow_pickle=False)
             for name, path in manifest['role_arrays'].items()}
    np.testing.assert_array_equal(roles['train_512k'], roles['train_2m'][:2])
    np.testing.assert_array_equal(roles['train_2m'], roles['train_4m'][:4])
    np.testing.assert_array_equal(roles['proj_1m'], roles['proj_4m'][:2])
    np.testing.assert_array_equal(roles['proj_4m'], roles['proj_8m'][:4])
    assert manifest['selection_receipt']['rowwise_sampling']['sampling_claim'].endswith('not iid')


def test_candidate_source_index_is_hash_bound_and_matches_executed_rows(tmp_path):
    args = _args(tmp_path)
    index = args['candidate_rows']
    index_path = tmp_path / 'candidate-index.npy'
    np.save(index_path, index.astype(np.uint32), allow_pickle=False)
    args['source']['source_index_path'] = str(index_path)
    args['source']['source_index_sha256'] = hashlib.sha256(index_path.read_bytes()).hexdigest()
    manifest = build_role_indices(**args)
    assert manifest['source']['source_index_path'] == str(index_path)
    assert manifest['source']['source_index_sha256'] == hashlib.sha256(index_path.read_bytes()).hexdigest()
    assert manifest['manifest_id'] != build_role_indices(**_args(tmp_path))['manifest_id']
    np.save(index_path, index[::-1].astype(np.uint32), allow_pickle=False)
    with pytest.raises(ValueError, match='candidate source index path/hash binding failed'):
        build_role_indices(**args)


def test_global_uint32_ids_are_converted_to_values_not_reinterpreted_bits():
    expected = np.array([0, 1, 2, 2**31, 2**32 - 1], dtype=np.int64)
    np.testing.assert_array_equal(global_source_row_indices(expected.astype(np.uint32)), expected)
    np.testing.assert_array_equal(global_source_row_indices(expected.astype(np.uint64)), expected)
    with pytest.raises(ValueError, match='exceed the supported int64'):
        global_source_row_indices(np.array([2**63], dtype=np.uint64))


def test_capacity_failure_receipt_keeps_only_completed_exact_prefixes(tmp_path):
    counts = {'train_512k': 2, 'train_2m': 3, 'train_4m': 4,
              'dev_queries': 2, 'test_queries': 2, 'ref_heldout': 2,
              'proj_1m': 1, 'proj_4m': 2, 'proj_8m': 3}
    args = _args(tmp_path, counts=counts, n_components=4)
    with pytest.raises(ValueError, match='cannot fill exact test_queries'):
        build_role_indices(**args)
    receipt_path = args['output_dir'] / 'allocation-failure-receipt.json'
    receipt = json.loads(receipt_path.read_text())
    assert receipt['status'] == 'infeasible_exact_role_capacity'
    assert receipt['attempted_role'] == 'test_queries'
    assert receipt['attempted_exact_count'] == 2
    assert receipt['final_permutation_cursor'] == receipt['candidate_permutation_count']
    assert receipt['completed_exact_role_counts'] == {
        'train_512k': 2, 'train_2m': 3, 'train_4m': 4,
        'dev_queries': 2,
    }
    assert 'test_queries' not in receipt['completed_exact_roles']
    assert receipt['no_complete_role_manifest_written'] is True
    assert not (args['output_dir'] / 'manifest.json').exists()
