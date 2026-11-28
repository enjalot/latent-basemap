import numpy as np
import pytest

from experiments.benchmark_20261019.rowwise_allocator import RowwiseComponentAllocator


def test_large_component_does_not_overshoot_exact_role_boundary():
    # Component 0 has eight rows; selecting two rows must accept only the first
    # two rows in seeded priority order, not materialize the whole component.
    components = np.array([0] * 8 + [8] * 3 + [11], dtype=np.int64)
    rows = np.arange(len(components), dtype=np.int64)
    order = np.array([0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11], dtype=np.int64)
    allocator = RowwiseComponentAllocator(rows, components, row_order=order)
    got = allocator.take(2, 'train_512k')
    np.testing.assert_array_equal(got, [0, 1])


def test_interleaved_component_follows_uniform_row_priority():
    # The large component occurs at every other row.  The role must still take
    # the first two rows of the uniform priority order; it must not group the
    # large component first or skip it because its full size exceeds the role.
    components = np.array([0, 1, 0, 3, 0, 5, 6, 7], dtype=np.int64)
    rows = np.arange(len(components), dtype=np.int64)
    order = np.array([0, 1, 2, 3, 4, 5, 6, 7], dtype=np.int64)
    allocator = RowwiseComponentAllocator(rows, components, row_order=order)
    got = allocator.take(2, 'train_512k')
    np.testing.assert_array_equal(got, [0, 1])


def test_component_owner_prevents_cross_role_family_leakage():
    components = np.repeat(np.arange(8, dtype=np.int64), 2)
    rows = np.arange(16, dtype=np.int64)
    order = np.array([0, 2, 4, 6, 8, 10, 12, 14, 1, 3, 5, 7, 9, 11, 13, 15], dtype=np.int64)
    allocator = RowwiseComponentAllocator(rows, components, row_order=order)
    roles = allocator.take_nested([
        ('train_512k', 1), ('train_2m', 2), ('dev_queries', 1),
        ('test_queries', 1), ('ref_heldout', 1), ('proj_1m', 1),
    ])
    assert list(map(len, roles.values())) == [1, 3, 1, 1, 1, 1]
    assert roles['train_512k'].tolist() == [0]
    np.testing.assert_array_equal(roles['train_2m'][:1], roles['train_512k'])
    # Nested training/projection prefixes intentionally reuse their own group;
    # independent primary groups remain disjoint.
    primary = {
        'train': set(components[roles['train_2m']].tolist()),
        'dev_queries': set(components[roles['dev_queries']].tolist()),
        'test_queries': set(components[roles['test_queries']].tolist()),
        'ref_heldout': set(components[roles['ref_heldout']].tolist()),
        'projection': set(components[roles['proj_1m']].tolist()),
    }
    names = list(primary)
    for i, left in enumerate(names):
        for right in names[i + 1:]:
            assert primary[left].isdisjoint(primary[right])


def test_row_order_must_be_a_permutation_of_candidates():
    components = np.arange(4)
    with pytest.raises(ValueError, match='permutation'):
        RowwiseComponentAllocator(np.arange(4), components, row_order=np.array([0, 1, 1, 3]))
