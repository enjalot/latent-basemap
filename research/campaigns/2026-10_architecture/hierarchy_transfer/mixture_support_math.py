"""One registered coverage quota, fixed controls and incremental disk guard."""
import numpy as np
from common import H

BUDGETS = [15, 250, 2000, 16000]


def select(prefix, reservoir_rows=262144, training_rows=65536):
    prefix = np.asarray(prefix, np.int32)
    assert prefix.ndim == 1 and len(np.unique(prefix)) == len(prefix)
    assert len(prefix) <= training_rows <= reservoir_rows
    assert np.all((prefix >= 0) & (prefix < reservoir_rows))
    available = np.ones(reservoir_rows, bool)
    available[prefix] = False
    uniform = np.flatnonzero(available)[:training_rows-len(prefix)].astype(np.int32)
    selected = np.sort(np.r_[prefix, uniform])
    assert len(selected) == training_rows and np.all(np.diff(selected) > 0)
    return selected, uniform


def columns():
    return [{'candidate': 'mixed25', 'control': control, 'budget': b}
            for control in ['uniform_whole250', 'farthest_first'] for b in BUDGETS]


def contrasts(mixed, uniform, farthest):
    assert mixed.shape == uniform.shape == farthest.shape
    assert mixed.ndim == 2 and mixed.shape[1] == 4
    return np.concatenate([mixed-uniform, mixed-farthest], axis=1)


def fixtures():
    cases = [[], [0, 1, 2], [17, 19, 23], [0, 19, 4]]
    for prefix in cases:
        observed, uniform = select(prefix, 29, 11)
        expected_uniform = [i for i in range(29) if i not in prefix][:11-len(prefix)]
        assert uniform.tolist() == expected_uniform
        assert observed.tolist() == sorted(prefix+expected_uniform)
    rng = np.random.default_rng(202610182900)
    m, u, f = rng.uniform(size=(3, 37, 4))
    delta = contrasts(m, u, f)
    for q in range(37):
        for j in range(4):
            assert delta[q, j] == float(m[q, j])-float(u[q, j])
            assert delta[q, j+4] == float(m[q, j])-float(f[q, j])
    np.testing.assert_array_equal(contrasts(m, m, m), np.zeros((37, 8)))
    return {'status': 'passed', 'independent_priority_selection_cases': len(cases),
            'independent_scalar_contrasts': 296, 'identity_control_zero': True}


def bytes_guard():
    total = sum(p.stat().st_size for root in H.glob('mixture-support-*-v*')
                if root.is_dir() for p in root.rglob('*') if p.is_file())
    assert total < 4*2**30, '4GiB mixture incremental artifact cap'
    return total
