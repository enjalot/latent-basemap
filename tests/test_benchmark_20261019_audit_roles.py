import numpy as np
import pytest

from experiments.benchmark_20261019.audit_roles import component_labels, evidence_bindings, key_edges, propagate, seed_external_keys, replay_row_priority, replay_source_priority


def test_additional_protected_selector_seeds_non_candidate_bridge(tmp_path):
    from experiments.benchmark_20261019.audit_roles import protected_arrays, file_sha
    primary, additional = tmp_path / 'primary.npy', tmp_path / 'additional.npy'
    np.save(primary, np.array([4], dtype=np.uint32))
    np.save(additional, np.array([0], dtype=np.uint32))
    bound = {str(p): file_sha(p) for p in (primary, additional)}
    identity = {'protected_exclusions': {'path': str(primary), 'sha256': bound[str(primary)],
                'additional_paths': [{'path': str(additional), 'sha256': bound[str(additional)]}]}}
    checked = []
    def verify(path, digest):
        assert file_sha(path) == digest
        checked.append(path)
    labels = np.array([0, 0, 1, 2, 0], dtype=np.uint8)
    for rows in protected_arrays(identity, bound, len(labels), verify):
        labels[rows] |= 32
    # Non-candidate 0 connects through non-candidate 1 to selected row 2.
    propagate(labels, [key_edges(np.array([10, 10, 12, 13, 14])),
                       key_edges(np.array([20, 21, 21, 23, 24]))])
    np.testing.assert_array_equal(labels, [33, 33, 33, 2, 32])
    assert checked == [str(primary), str(additional)]
    with pytest.raises(ValueError, match='lacks a bound'):
        protected_arrays(identity, {str(primary): bound[str(primary)]}, 5, verify)
    identity['protected_exclusions']['additional_paths'][0]['sha256'] = 'incorrect'
    with pytest.raises(AssertionError):
        protected_arrays(identity, bound, 5, verify)


@pytest.mark.parametrize('rows', [np.array([-1]), np.array([5]), np.array([1.5]), np.array([[1]])])
def test_protected_selector_rejects_invalid_source_rows(tmp_path, rows):
    from experiments.benchmark_20261019.audit_roles import protected_arrays, file_sha
    path = tmp_path / 'rows.npy'
    np.save(path, rows)
    with pytest.raises(ValueError, match='valid full-source row'):
        protected_arrays({'protected_exclusions': str(path)}, {str(path): file_sha(path)},
                         5, lambda *_: None)


def test_independent_audit_follows_non_candidate_transitive_bridges():
    # Row 1 is not selected. It connects role rows 0 and 2 through two identities.
    edges = [key_edges(np.array([11, 11, 12, 13])), key_edges(np.array([20, 21, 21, 22]))]
    labels = np.array([1, 0, 2, 32], dtype=np.uint8)
    propagate(labels, edges)
    np.testing.assert_array_equal(labels, [3, 3, 3, 32])
    components, _ = component_labels(4, edges)
    np.testing.assert_array_equal(components, [0, 0, 0, 3])


def test_evidence_binds_protected_array_as_well_as_receipt():
    evidence = {"protected": {"path": "receipt.json", "sha256": "a",
                              "protected_rows_path": "rows.npy", "protected_rows_sha256": "b"}}
    assert set(evidence_bindings(evidence)) == {("receipt.json", "a"), ("rows.npy", "b")}


def test_monotone_numeric_identity_fast_path_checks_chunk_boundary():
    keys = np.arange(1_000_002, dtype=np.uint32)
    assert all(len(value) == 0 for value in key_edges(keys))
    keys[1_000_000] = keys[999_999]
    left, right = key_edges(keys)
    np.testing.assert_array_equal(left, [999_999])
    np.testing.assert_array_equal(right, [1_000_000])


def test_external_protection_follows_full_source_bridge_and_ignores_missing():
    # Only row 2 is selected, and the external family key matches only row 0.
    family = np.array([b"a", b"a", b"b", b"", b"c", b"z"], dtype="S1")
    vectors = np.array([11, 12, 12, 13, 14, 15])
    labels = np.array([0, 0, 1, 2, 4, 0], dtype=np.uint8)
    assert seed_external_keys(labels, family, np.array([b"", b"a", b"missing"], dtype="S1"), 2) == 2
    propagate(labels, [key_edges(family), key_edges(vectors)])
    np.testing.assert_array_equal(labels, [33, 33, 33, 2, 4, 0])


def test_external_vector_membership_includes_last_key_and_full_void_bytes():
    keys = np.array([bytes([value]) * 16 for value in (0, 1, 2, 3)], dtype="V16")
    labels = np.zeros(4, dtype=np.uint8)
    assert seed_external_keys(labels, keys, keys[[0, 3]], 1) == 1
    np.testing.assert_array_equal(labels, [0, 0, 0, 32])


def test_row_priority_replay_detects_component_emission_and_preserves_cursor():
    # Fixed random priority includes interleaved large components. Construct a
    # scalar oracle here, while production audit uses chunked vector filtering.
    components = np.repeat(np.arange(30, dtype=np.uint32) * 3, 3)
    candidates = np.arange(90, dtype=np.uint32)[::-1]
    labels = np.zeros(90, dtype=np.uint8)
    labels[components == 0] = 32
    seed = 123
    eligible = candidates[labels[candidates] == 0]
    priority = eligible[np.random.default_rng(seed).permutation(len(eligible))]
    owner = {}
    cursor = 0
    roles = {}
    for name, count in [('train_4m', 5), ('dev_queries', 2), ('test_queries', 2),
                        ('ref_heldout', 3), ('proj_8m', 4)]:
        accepted = []
        while len(accepted) < count:
            row = int(priority[cursor]); cursor += 1
            component = int(components[row])
            if owner.setdefault(component, name) == name:
                accepted.append(row)
        roles[name] = np.array(accepted)
    for chunk in (1, 4, 100):
        replay = replay_row_priority(candidates, labels, components, roles, seed, chunk)
        assert replay['status'] == 'passed'
        assert replay['roles']['proj_8m']['permutation_cursor'] == cursor
    broken = {name: value.copy() for name, value in roles.items()}
    broken['train_4m'][0], broken['train_4m'][1] = broken['train_4m'][1], broken['train_4m'][0]
    assert replay_row_priority(candidates, labels, components, broken, seed)['status'] == 'failed'


def test_independent_source_priority_replays_nested_boundary_remainders():
    from experiments.benchmark_20261019.data import _ComponentAllocator
    candidates = np.arange(600, dtype=np.uint32)
    strata = np.tile(np.arange(3, dtype=np.uint8), 200)
    components = np.repeat(np.arange(200, dtype=np.uint32) * 3, 3)
    protected = np.zeros(600, dtype=np.uint8)
    protected[:3] = 32
    counts = dict(train_512k=8, train_2m=20, train_4m=31,
                  dev_queries=4, test_queries=5, ref_heldout=16,
                  proj_1m=11, proj_4m=23, proj_8m=40)
    seed = 88
    producer = _ComponentAllocator(candidates[3:], components, seed, strata, counts)
    roles = {}
    for group in [('train_512k', 'train_2m', 'train_4m'), ('dev_queries',),
                  ('test_queries',), ('ref_heldout',), ('proj_1m', 'proj_4m', 'proj_8m')]:
        prefix = np.empty(0, dtype=np.int64)
        for role in group:
            prefix = np.concatenate((prefix, producer.take(counts[role] - len(prefix), role)))
            roles[role] = prefix.copy()
    for chunk in (1, 7, 1000):
        assert replay_source_priority(candidates, protected, components, roles, strata, seed, chunk)['status'] == 'passed'
    roles['proj_8m'][0], roles['proj_8m'][3] = roles['proj_8m'][3], roles['proj_8m'][0]
    assert replay_source_priority(candidates, protected, components, roles, strata, seed)['status'] == 'failed'
