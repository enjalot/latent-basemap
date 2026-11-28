"""One fixed local-training extension, replicated across four other spaces."""
import numpy as np
from common import H

ALLOCATION = 'parent200_local100'
BASE = 'parent200_local33'

def columns():
    return ([{'candidate': 'local100', 'control': 'local33', 'space': 'exclusive_fine', 'budget': b} for b in [15, 250]]
        + [{'candidate': 'mature_fine15', 'control': 'flat263_long', 'space': 'multilevel_policy', 'budget': b}
           for b in [15, 250, 2000, 16000]])

def contrasts(fine, old, policy, flat):
    return np.column_stack([fine-old, policy-flat])

def fixture():
    rng = np.random.default_rng(202610183300)
    a, b, c, d = [rng.uniform(size=(37, n)) for n in [2, 2, 4, 4]]
    got = contrasts(a, b, c, d)
    for q in range(37):
        for j in range(6):
            assert got[q, j] == (float(a[q, j])-float(b[q, j]) if j < 2 else float(c[q, j-2])-float(d[q, j-2]))
    np.testing.assert_array_equal(contrasts(a, a, c, c), np.zeros((37, 6)))
    return {'status': 'passed', 'scalar_checks': 222, 'identity_zero': True}

def bytes_guard():
    total = sum(p.stat().st_blocks*512 for root in H.glob('long-local-transfer-*-v*') if root.is_dir()
                for p in root.rglob('*') if p.is_file())
    assert total < 2*2**30
    return total
