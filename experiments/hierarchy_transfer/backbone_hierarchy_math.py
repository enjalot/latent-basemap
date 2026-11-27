"""Fixed stronger-parent recipe and equal-row-epoch flat comparison."""
import numpy as np
from common import H, guard

PART = 'parent263_local100'
PREFIX = 'backbone-hierarchy-'
BUDGETS = [15, 250, 2000, 16000]
SEED = 202610183600
CORE = ['monet-clip512', 'monet-dino1536', 'openalex', 'jina-fineweb']


def columns():
    return ([{'candidate': 'fine263', 'control': 'fine200', 'space': 'exclusive_fine', 'budget': b} for b in [15, 250]]
        + [{'candidate': 'backbone_fine15', 'control': 'flat263_long', 'space': 'multilevel_policy', 'budget': 15}]
        + [{'candidate': 'backbone_fine15', 'control': 'flat413_long', 'space': 'multilevel_policy', 'budget': b} for b in BUDGETS]
        + [{'candidate': 'flat413_long', 'control': 'flat263_long', 'space': 'global', 'budget': b} for b in BUDGETS])


def contrasts(scores):
    return np.column_stack([scores[c['candidate']][:, ([15, 250] if c['space'] == 'exclusive_fine' else BUDGETS).index(c['budget'])]
        - scores[c['control']][:, ([15, 250] if c['space'] == 'exclusive_fine' else BUDGETS).index(c['budget'])] for c in columns()])


def old_fine(name, d):
    key = f'{name}-{d}d'
    if name in CORE:
        return H/'hierarchy-duration-evaluation-v1'/key, 'parent200_local100-fine-recall.f64.npy'
    return H/'long-local-transfer-evaluation-v1'/key, 'fine-recall.f64.npy'


def bytes_guard():
    guard()
    # Count physical files only once, including hardlinked reused coordinates.
    seen, total = set(), 0
    for root in H.glob(PREFIX+'*-v1'):
        if not root.is_dir(): continue
        for p in root.rglob('*'):
            if p.is_file():
                s = p.stat(); identity = (s.st_dev, s.st_ino)
                if identity not in seen: total += s.st_blocks*512; seen.add(identity)
    assert total < 6*2**30, 'Stronger-parent study artifact cap'
    return total
