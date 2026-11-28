"""Fixed factorial contrasts and mandatory reserved-query exclusions."""
import numpy as np
from common import H, read, sha

CELL_NAMES = ['small200', 'small800', 'large200', 'large800']
CONTRAST_NAMES = ['dose_effect_small', 'dose_effect_large', 'support_effect_200',
                  'support_effect_800', 'support_by_dose_interaction']
BUDGETS = [15, 250, 2000, 16000]


def contrasts(cells):
    s0, s1, l0, l1 = [np.asarray(cells[n], np.float64) for n in CELL_NAMES]
    assert s0.shape == s1.shape == l0.shape == l1.shape
    assert s0.ndim == 2 and s0.shape[1] == len(BUDGETS)
    return np.concatenate([s1 - s0, l1 - l0, l0 - s0, l1 - s1,
                           (l1 - l0) - (s1 - s0)], axis=1)


def exclusion_check(name):
    intent = read(H / 'support-dose-factorial-intent-v1.json')
    path = H / 'validation-reserved-role-registry-v1.json'
    assert sha(path) == intent['fresh_validation_exclusion_registry_sha256']
    registry = read(path)
    assert registry['status'] == 'reserved_unopened_for_quality'
    compatible = next(names for names in registry['compatible_corpus_groups'].values() if name in names)
    training = H / 'training-panels-v1' / name
    tr = read(training / 'complete.json')
    family_file = 'source-rows.u32.npy' if name == 'openalex' else 'family.npy'
    for filename in [family_file, 'vector-digest.v16.npy']:
        assert sha(training / filename) == tr['files'][filename]
    tf = np.load(training / family_file)
    th = np.load(training / 'vector-digest.v16.npy')
    assert len(tf) == len(th) == 262144
    checks = []
    for role in registry['roles']:
        if role['name'] not in compatible:
            continue
        assert sha(role['family_path']) == role['family_sha256']
        assert sha(role['vector_digest_path']) == role['vector_digest_sha256']
        rf, rh = np.load(role['family_path']), np.load(role['vector_digest_path'])
        assert len(np.intersect1d(tf, rf)) == len(np.intersect1d(th, rh)) == 0
        checks.append({'reserved_representation': role['name'], 'queries': len(rf),
                       'family_overlap': 0, 'exact_vector_digest_overlap': 0})
    assert len(checks) == len(compatible)
    return {'status': 'passed', 'training_rows_checked': len(tf),
            'registry_sha256': sha(path), 'training_receipt_sha256': sha(training / 'complete.json'),
            'compatible_reserved_roles': checks, 'fresh_query_vectors_or_quality_opened': False}


def fixture():
    rng = np.random.default_rng(202610182520)
    cells = {n: rng.uniform(size=(37, 4)) for n in CELL_NAMES}
    got = contrasts(cells)
    expected = np.empty_like(got)
    for q in range(37):
        for b in range(4):
            s0, s1, l0, l1 = [float(cells[n][q, b]) for n in CELL_NAMES]
            expected[q, b] = s1 - s0
            expected[q, 4 + b] = l1 - l0
            expected[q, 8 + b] = l0 - s0
            expected[q, 12 + b] = l1 - s1
            expected[q, 16 + b] = (l1 - s1) - (l0 - s0)
    np.testing.assert_allclose(got, expected, atol=5e-16, rtol=0)
    constant = np.ones((37, 4))
    np.testing.assert_array_equal(contrasts({n: constant for n in CELL_NAMES}), np.zeros((37, 20)))
    return {'status': 'passed', 'independent_scalar_contrasts': 37 * 20,
            'interaction_verified_by_both_algebraic_forms': True, 'identical_cell_zero_control': True}
