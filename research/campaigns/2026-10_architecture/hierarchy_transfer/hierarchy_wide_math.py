"""Preregistered 1M-reference transfer of long-local and stronger-parent fits."""
import numpy as np
from common import H, guard
from wide_context_math import artifact_bytes

PREFIX = 'hierarchy-wide-extension-'
INTENT = 'hierarchy-wide-extension-intent-v1.json'
BUDGETS = [15, 250, 2000, 16000, 64000]
SEED = 202610183700
CORE = ['monet-clip512', 'monet-dino1536', 'openalex', 'jina-fineweb']


def columns():
    return ([{'candidate': 'fine200long', 'control': 'fine200short', 'space': 'exclusive_fine', 'budget': b} for b in [15, 250]]
        + [{'candidate': 'long_local_fine15', 'control': 'flat263_long', 'space': 'multilevel_policy', 'budget': b} for b in BUDGETS]
        + [{'candidate': 'fine263long', 'control': 'fine200long', 'space': 'exclusive_fine', 'budget': b} for b in [15, 250]]
        + [{'candidate': 'backbone_fine15', 'control': 'flat413_long', 'space': 'multilevel_policy', 'budget': b} for b in BUDGETS]
        + [{'candidate': 'flat413_long', 'control': 'flat263_long', 'space': 'global', 'budget': b} for b in BUDGETS]
        + [{'candidate': 'backbone_fine15', 'control': 'flat263_long', 'space': 'multilevel_policy', 'budget': 15}])


def contrasts(scores):
    return np.column_stack([scores[c['candidate']][:, ([15, 250] if c['space'] == 'exclusive_fine' else BUDGETS).index(c['budget'])]
        - scores[c['control']][:, ([15, 250] if c['space'] == 'exclusive_fine' else BUDGETS).index(c['budget'])] for c in columns()])


def bytes_guard():
    guard()
    size = artifact_bytes([p for p in H.glob(PREFIX+'*-v*') if p.is_dir()])
    assert size < 4*2**30, '1M-reference extension incremental artifact cap'
    return size
