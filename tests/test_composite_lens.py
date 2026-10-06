"""Optional composite contracts and routing; synthetic arrays only."""
import copy
import numpy as np
import pytest
from basemap.composite_lens import CompositeLens
from basemap.composite_lens import composite as api


def fixture_lens():
    lens = object.__new__(CompositeLens)
    lens.coordinate_identities = {'display2': 'd2', 'display3': 'd3',
                                  'cluster96_unit': 'c96', 'retrieval192_unit': 'r192'}
    lens.manifest = {'cluster': {'identity': 'own-small96'}}
    calls = []
    lens._input = lambda rows, contract: calls.append('input')
    def network(rows):
        calls.append('network')
        return {'display2': np.zeros((len(rows), 2), 'f4'),
                'display3': np.zeros((len(rows), 3), 'f4'),
                'cluster96_unit': np.full((len(rows), 96), 3, 'f4')}
    def pca(rows):
        calls.append('pca')
        return np.full((len(rows), 192), 7, 'f4')
    def assign(z):
        assert z.shape[1] == 96 and (z == 3).all()
        calls.append('assign96')
        return {'policy__level': np.ones(len(z), dtype='i4')}
    lens._display, lens._pca, lens._assign = network, pca, assign
    return lens, calls


@pytest.mark.parametrize('ids', [np.array([9, 1, 9], 'i8'), np.empty(0, 'i8')])
def test_one_projection_and_own_partition(ids):
    lens, calls = fixture_lens()
    rows = np.ones((len(ids), 1536), 'f4')
    rows.flags.writeable = False
    before = rows.tobytes()
    result = lens.project_and_assign(rows, input_contract='fixture', row_ids=ids)
    assert calls == ['input', 'network', 'pca', 'assign96']
    assert rows.tobytes() == before
    assert np.array_equal(result['row_ids'], ids)
    assert not np.shares_memory(result['row_ids'], ids)
    assert result['cluster_identity'] == 'own-small96'
    assert result['coordinates']['retrieval192_unit'].shape == (len(ids), 192)


@pytest.mark.parametrize('ids', [np.array([1], 'i4'), np.array([[1]], 'i8'), [1]])
def test_invalid_row_ids_rejected_before_projection(ids):
    lens, calls = fixture_lens()
    with pytest.raises(ValueError):
        lens.project_and_assign(np.ones((1, 1536), 'f4'), input_contract='fixture', row_ids=ids)
    assert calls == []


def test_no_public_external_coordinate_assignment():
    assert not hasattr(CompositeLens, 'assign')
    assert not hasattr(CompositeLens, 'assign_coordinates')


def test_unit_zero_and_dtype():
    x = np.array([[0., 0.], [3., 4.]], 'f4')
    out = api.unit(x)
    assert out.dtype == np.float32
    assert np.array_equal(out, np.array([[0., 0.], [.6, .8]], 'f4'))


@pytest.mark.parametrize('value', [True, 0, 2, '1'])
def test_closed_policy(value):
    with pytest.raises(ValueError):
        api.runtime_for(value)


def test_input_contract_rejected_before_runtime_check():
    lens = object.__new__(CompositeLens)
    with pytest.raises(ValueError, match='contract'):
        lens._input(np.ones((1, 1536), 'f4'), 'unknown')


def test_frozen_assignment_ties_use_fit_positions():
    from basemap.composite_lens.assignment import exact_incoming
    indices, distances = exact_incoming(np.zeros((10, 96), 'f4'), np.zeros((2, 96), 'f4'))
    assert np.array_equal(indices, np.broadcast_to(np.arange(5), (2, 5)))
    assert np.array_equal(distances, np.zeros((2, 5)))
