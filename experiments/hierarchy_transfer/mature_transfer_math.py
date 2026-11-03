"""Fixed transfer policy and controls; development-only, no fresh-role access."""
import numpy as np
from common import H

ALLOCATION = 'parent200_local33'
BUDGETS = [15, 250, 2000, 16000]
CONTROLS = ['flat263_long', 'small_fine15', 'small_whole250']


def columns():
    return [{'candidate': 'mature_fine15', 'control': c, 'budget': b}
            for c in CONTROLS for b in BUDGETS]


def policy(fine, coarse):
    assert fine.shape == (len(coarse), 2) and coarse.shape[1] == 4
    return np.column_stack([fine[:, 0], coarse[:, 1:]])


def contrasts(scores):
    return np.concatenate([scores['mature_fine15']-scores[c] for c in CONTROLS], axis=1)


def fixture():
    rng = np.random.default_rng(202610183000)
    fine, coarse = rng.uniform(size=(37, 2)), rng.uniform(size=(37, 4))
    p = policy(fine, coarse)
    for q in range(37):
        assert p[q, 0] == fine[q, 0]
        for j in range(1, 4):
            assert p[q, j] == coarse[q, j]
    scores = {c: rng.uniform(size=(37, 4)) for c in CONTROLS}
    scores['mature_fine15'] = p
    got = contrasts(scores)
    for q in range(37):
        for i, c in enumerate(CONTROLS):
            for j in range(4):
                assert got[q, 4*i+j] == float(p[q, j])-float(scores[c][q, j])
    np.testing.assert_array_equal(contrasts({c: p for c in CONTROLS+['mature_fine15']}), np.zeros((37, 12)))
    return {'status': 'passed', 'scalar_policy_checks': 148, 'scalar_contrast_checks': 444,
            'identity_control_zero': True}


def bytes_guard():
    total = sum(p.stat().st_size for root in H.glob('mature-transfer-*-v*') if root.is_dir()
                for p in root.rglob('*') if p.is_file())
    assert total < 4*2**30, '4GiB mature-transfer artifact cap'
    return total
