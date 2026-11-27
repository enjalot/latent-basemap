"""Crossed parent-recipe and local-training schedule contrasts."""
import numpy as np
from common import H

CELLS = ['parent100_local33', 'parent100_local100', 'parent200_local33', 'parent200_local100']
NEW = ['parent100_local33', 'parent200_local100']
BASE = {'parent100_local33': 'parent100_local100', 'parent200_local100': 'parent200_local33'}
EFFECTS = ['local_effect_parent100', 'local_effect_parent200', 'parent_effect_local33',
           'parent_effect_local100', 'parent_by_local_interaction']
B4 = [15, 250, 2000, 16000]


def columns():
    return ([{'contrast': effect, 'space': 'exclusive_fine', 'budget': b} for effect in EFFECTS for b in [15, 250]]
            + [{'candidate': cell, 'control': 'flat263_long', 'space': 'multilevel_policy', 'budget': b}
               for cell in NEW for b in B4])


def contrasts(fine, policies):
    a, b, c, d = [fine[cell] for cell in CELLS]
    fine_delta = [b-a, d-c, c-a, d-b, (d-c)-(b-a)]
    policy_delta = [policies[cell]-policies['flat263_long'] for cell in NEW]
    result = np.concatenate(fine_delta+policy_delta, axis=1)
    assert result.shape[1] == 18 and np.isfinite(result).all()
    return result


def bytes_guard():
    seen, total = set(), 0
    for root in H.glob('hierarchy-duration-*'):
        if not root.is_dir():
            continue
        for p in root.rglob('*'):
            if p.is_file():
                st = p.stat()
                key = (st.st_dev, st.st_ino)
                if key not in seen:
                    total += st.st_blocks*512
                    seen.add(key)
    assert total < 2*2**30
    return total


def fixture():
    rng = np.random.default_rng(202610182700)
    fine = {cell: rng.uniform(size=(37, 2)) for cell in CELLS}
    policy = {cell: rng.uniform(size=(37, 4)) for cell in CELLS+['flat263_long']}
    result = contrasts(fine, policy)
    for q in range(37):
        for b in range(2):
            a, z, c, d = [float(fine[cell][q, b]) for cell in CELLS]
            expected = [z-a, d-c, c-a, d-z, (d-z)-(c-a)]
            np.testing.assert_allclose(result[q, b:10:2], expected, atol=5e-16, rtol=0)
        for j, cell in enumerate(NEW):
            for b in range(4):
                assert result[q, 10+4*j+b] == float(policy[cell][q, b])-float(policy['flat263_long'][q, b])
    np.testing.assert_array_equal(contrasts({c: np.ones((37, 2)) for c in CELLS},
                                          {c: np.ones((37, 4)) for c in CELLS+['flat263_long']}), np.zeros((37, 18)))
    return {'status': 'passed', 'scalar_contrast_checks': 666, 'interaction_alternative_algebra': True,
            'identical_cells_zero_control': True}
