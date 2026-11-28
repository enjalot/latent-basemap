"""L1 no-layout baselines: label and tolerance scores straight from each lookup's nearest references.

For every lookup, the 2,000 nearest of all 4M references by the lookup's own reconstruction
(decoded vector . exact query), with no map involved. This is what a plain neighbor list built
from the same bytes gives; arm minus baseline is the cost of placing on the map, and baseline
minus the exact embedding is the cost of compression.
"""
import sys, time

import numpy as np

from basemap.ruler import score as S
from experiments.ruler_20261109 import l1_lookup as L
from experiments.ruler_20261109.l0_score import L0, Units, setup

N = 4000000
K = 2000


def neighbors(look):
    q = L.queries(); best_s = np.full((4096, K), -np.inf, np.float32); best_i = np.zeros((4096, K), np.int64)
    decode = look.decode if hasattr(look, 'decode') else L.unit
    for a in range(0, N, 262144):
        idx = np.arange(a, min(a + 262144, N)); s = q @ decode(idx).T
        cs = np.concatenate([best_s, s], axis=1); ci = np.concatenate([best_i, np.broadcast_to(idx, s.shape)], axis=1)
        p = np.argpartition(-cs, K - 1, axis=1)[:, :K]
        best_s = np.take_along_axis(cs, p, 1); best_i = np.take_along_axis(ci, p, 1)
    o = np.argsort(-best_s, axis=1, kind='stable')
    return np.take_along_axis(best_i, o, 1)


def run(name):
    t = time.monotonic(); look = L.lookup(name)
    target = L0 / 'per-query' / f'LOOKUP_{name}' / f'{N}.npz'
    if target.exists():
        return
    qids, rids, ctx, truth, ql, rl = setup(N)
    I = neighbors(look)
    res = S.per_query_scores(I, ctx, L.queries(), Units(N), ql, rl)
    true15 = ctx['top_idx'][:, :15]
    res['overlap15_with_true'] = np.array([len(np.intersect1d(a, b)) / 15 for a, b in zip(I[:, :15], true15)], np.float32)
    res['top15'] = I[:, :15].astype(np.int32)
    target.parent.mkdir(parents=True, exist_ok=True); np.savez_compressed(target, **res)
    print('baseline', name, {k: round(float(np.nanmean(res[k])) * 100, 2) for k in ('vote_topic', 'in_top_0.1%', 'in_top_1%', 'sim_retention', 'overlap15_with_true')}, round(time.monotonic() - t), 's', flush=True)


if __name__ == '__main__':
    for n in sys.argv[1:]:
        run(n)
