"""R1 MONET second opinion: score DINO maps' 15 nearest by similarity in CLIP space."""
import csv, json
from pathlib import Path

import numpy as np

from experiments.ruler_20261109 import r1

POOL = np.load('/data2/monet/pool-20m/clip512.f32.npy', mmap_mode='r')
COMP = np.load('/data2/monet/pool-complement-88m/clip512.f32.npy', mmap_mode='r')
NP = POOL.shape[0]


def read(rows):
    out = np.empty((len(rows), 512), np.float32)
    order = np.argsort(rows, kind='stable')
    for b in range(0, len(order), 65536):
        pos = order[b:b + 65536]; r = rows[pos]
        lo = r < NP
        if lo.any():
            out[pos[lo]] = POOL[r[lo]]
        if (~lo).any():
            out[pos[~lo]] = COMP[r[~lo] - NP]
    n = np.linalg.norm(out, axis=1, keepdims=True)
    assert (n > 0).all()
    return out / n


def main():
    qrows = r1.queries('monet')[2]
    rrows = np.load(r1.UC / 'monet/roles/reference_clean.rows.u32.npy', mmap_mode='r')[:4000000].astype(np.int64)
    Cq = read(qrows); Cr = read(np.asarray(rrows))
    rows = []
    for N in r1.TIERS['monet']:
        ctx = np.load(r1.OUT / 'context/monet' / f'context-{N}.npz')
        rnd = ctx['random_rows']
        rand = (Cq @ Cr[rnd].T).mean(1)
        def mean_cos(top):
            return np.einsum('qd,qkd->qk', Cq, Cr[top.ravel()].reshape(len(top), 15, -1)).mean(1)
        truth = mean_cos(ctx['top_idx'][:, :15])
        shuffled = mean_cos(np.roll(ctx['top_idx'][:, :15], 1, axis=0))
        print(N, 'CLIP cos: DINO-truth neighbors', truth.mean(), 'random refs', rand.mean(), 'neighbors of another query', shuffled.mean(), flush=True)
        for arm in r1.MAPS['monet']:
            m = mean_cos(np.load(r1.OUT / 'per-query/monet' / arm / f'{N}.npz')['top15'])
            ret = (m - rand) / (truth - rand)
            rows.append(dict(map=arm, references=N, clip_cos_map=float(m.mean()), clip_cos_dino_truth=float(truth.mean()), clip_cos_random=float(rand.mean()), clip_cos_other_query=float(shuffled.mean()), clip_retention=float(((m - rand).mean()) / ((truth - rand).mean()))))
            print(rows[-1], flush=True)
    with open(r1.OUT / 'monet-clip-second-opinion.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)


main()
