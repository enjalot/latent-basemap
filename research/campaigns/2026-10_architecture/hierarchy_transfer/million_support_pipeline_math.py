"""Fixed support-scale contrasts, role replay, and compact storage accounting."""
import numpy as np
from common import H, read, sha

N, PREFIX = 1048576, 262144


def contains(values, keys):
    keys = np.unique(keys)
    if not len(keys):
        return np.zeros(len(values), bool)
    positions = np.searchsorted(keys, values)
    return (positions < len(keys)) & (keys[np.minimum(positions, len(keys)-1)] == values)

BUDGETS = {'current1M': [15, 250, 2000, 16000, 64000],
           'prefix262K': [15, 250, 2000, 16000]}
CELLS = ['million200', 'large200', 'large800']


def columns():
    return [{'candidate': 'million200', 'control': control, 'truth': population, 'budget': b}
            for population, budgets in BUDGETS.items()
            for control in CELLS[1:] for b in budgets]


def contrasts(scores):
    result = np.column_stack([scores[c['truth']][c['candidate']][:, BUDGETS[c['truth']].index(c['budget'])]
                              - scores[c['truth']][c['control']][:, BUDGETS[c['truth']].index(c['budget'])]
                              for c in columns()])
    assert result.shape[1] == 18 and np.isfinite(result).all()
    return result


def exclusion_check(name):
    root = H/'million-support-roles-v1'/name
    receipt = read(root/'complete.json')
    bindings = {}
    def load(root, filename):
        r = read(root/'complete.json')
        assert sha(root/filename) == r['files'][filename]
        bindings[str(root/'complete.json')] = sha(root/'complete.json')
        bindings[str(root/filename)] = r['files'][filename]
        return np.load(root/filename)
    loaded = {}
    for filename in ['family.npy', 'vector-digest.v16.npy', 'source-rows.u32.npy']:
        assert sha(root/filename) == receipt['files'][filename]
        loaded[filename] = np.load(root/filename)
        assert len(loaded[filename]) == N
    roles, wide = H/'evaluation-panels-v1'/name, H/'wide-roles-v2'/name
    families = [load(roles, 'query-family.npy'), load(roles, 'reference-family.npy'), load(wide, 'extra-family.npy')]
    hashes = [load(roles, 'query-vector-digest.v16.npy')]
    registry_path = H/'validation-reserved-role-registry-v1.json'
    assert sha(registry_path) == read(H/'million-support-intent-v1.json')['fresh_validation_registry_sha256']
    registry = read(registry_path)
    assert registry['status'] == 'reserved_unopened_for_quality'
    bindings[str(registry_path)] = sha(registry_path)
    compatible = next(g for g in registry['compatible_corpus_groups'].values() if name in g)
    fresh_checks = []
    for role in registry['roles']:
        if role['name'] not in compatible:
            continue
        for field, hashfield in [('family_path', 'family_sha256'), ('vector_digest_path', 'vector_digest_sha256')]:
            assert sha(role[field]) == role[hashfield]
            bindings[role[field]] = role[hashfield]
        family, digest = np.load(role['family_path']), np.load(role['vector_digest_path'])
        assert not contains(loaded['family.npy'], family).any()
        assert not contains(loaded['vector-digest.v16.npy'], digest).any()
        families.append(family)
        hashes.append(digest)
        fresh_checks.append({'representation': role['name'], 'reserved_queries': len(family),
                             'all_training_family_overlap': 0, 'all_training_vector_clone_overlap': 0})
    assert len(fresh_checks) == len(compatible)
    assert not contains(loaded['family.npy'], np.concatenate(families)).any()
    assert not contains(loaded['vector-digest.v16.npy'], np.concatenate(hashes)).any()
    assert len(np.unique(loaded['source-rows.u32.npy'])) == N
    prefix = H/'training-panels-v1'/name
    np.testing.assert_array_equal(loaded['source-rows.u32.npy'][:PREFIX], load(prefix, 'source-rows.u32.npy'))
    np.testing.assert_array_equal(loaded['vector-digest.v16.npy'][:PREFIX], load(prefix, 'vector-digest.v16.npy'))
    family_filename = 'source-rows.u32.npy' if name == 'openalex' else 'family.npy'
    np.testing.assert_array_equal(loaded['family.npy'][:PREFIX], load(prefix, family_filename))
    return {'status': 'passed', 'rows_checked': N, 'role_receipt_sha256': sha(root/'complete.json'),
            'current_and_reserved_family_overlap': 0, 'development_and_reserved_query_clone_overlap': 0,
            'compatible_reserved_roles': fresh_checks, 'bindings': bindings,
            'fresh_query_vectors_or_quality_opened': False}


def incremental_bytes():
    seen, total = set(), 0
    for root in H.glob('million-support-*'):
        if not root.is_dir():
            continue
        for p in root.rglob('*'):
            if p.is_file():
                st = p.stat()
                key = (st.st_dev, st.st_ino)
                if key not in seen:
                    total += st.st_blocks*512
                    seen.add(key)
    assert total < 14*2**30, 'registered combined million-support peak cap'
    return total


def fixture():
    rng = np.random.default_rng(202610182610)
    scores = {pop: {cell: rng.uniform(size=(37, len(budgets))) for cell in CELLS}
              for pop, budgets in BUDGETS.items()}
    delta = contrasts(scores)
    for q in range(37):
        for j, c in enumerate(columns()):
            i = BUDGETS[c['truth']].index(c['budget'])
            expected = float(scores[c['truth']]['million200'][q, i])-float(scores[c['truth']][c['control']][q, i])
            assert delta[q, j] == expected
    zeros = {pop: {cell: np.ones((37, len(budgets))) for cell in CELLS} for pop, budgets in BUDGETS.items()}
    np.testing.assert_array_equal(contrasts(zeros), np.zeros((37, 18)))
    assert len({tuple(sorted(c.items())) for c in columns()}) == 18
    return {'status': 'passed', 'scalar_contrast_checks': 37*18,
            'population_specific_score_indices_checked': True, 'identical_cell_zero_control': True}
