"""Collect R1 per-query scores into one CSV, with retention and paired intervals; check against saved measurement."""
import csv, json, sys
from pathlib import Path

import numpy as np

from basemap.coarse.scoring import METRICS
from basemap.ruler import score as S
from experiments.ruler_20261109 import r1

MEASURE = '/home/enjalot/code/latent-labs/research/campaigns/basemap-coarse-20261109/experiments/measurement-all-metrics.csv'
OUT = r1.OUT


def embedding(ds, N):
    p = OUT / 'per-query' / ds / '_embedding' / f'{N}.npz'
    if p.exists():
        return dict(np.load(p))
    Qv, qi, _, _ = r1.queries(ds)
    ctx = dict(np.load(OUT / 'context' / ds / f'context-{N}.npz'))
    lab = r1.labels(ds)
    res = {}
    if lab:
        ql, rl = lab
        rl = {k: v[:N] for k, v in rl.items()}
        ids = np.asarray(r1.reference_ids(ds))[:N].astype(np.int64)
        truth = r1.truth_for(ds, N, ctx)
        order = np.argsort(ids, kind='stable')
        positions = order[np.searchsorted(ids[order], truth['ids'])]
        res = S.embedding_scores(ctx, dict(offsets=truth['offsets'], positions=positions, weights=truth['weights']), Qv, ql, rl)
    p.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(p, **res)
    return res


def collect():
    rows = []
    check = {}
    with open(MEASURE) as f:
        for r in csv.reader(f):
            if r[0] == 'absolute':
                check[r[1], r[2]] = float(r[3])
    worst = 0.0
    for ds in ('openalex', 'monet'):
        for N in r1.TIERS[ds]:
            emb = embedding(ds, N)
            for arm in (r1.MAPS[ds] if N <= 4000000 else r1.FULL_MAPS):
                p = OUT / 'per-query' / ds / arm / f'{N}.npz'
                if not p.exists():
                    print('missing', ds, arm, N); continue
                z = np.load(p)
                for m in z.files:
                    if m == 'top15':
                        continue
                    v = z[m].astype(float)
                    if m in emb and np.isfinite(emb[m]).any():
                        e = emb[m].astype(float)
                        a, b, ret, lo, hi, n = S.bootstrap_ratio(v, e, seed=20261109 + N % 1000)
                    else:
                        a = float(np.nanmean(v)); b = lo = hi = np.nan; ret = np.nan; n = int(np.isfinite(v).sum())
                    rows.append(dict(dataset=ds, map=arm, references=N, metric=m, value=a, embedding=b, retention=ret, retention_lo=lo, retention_hi=hi, n=n))
                    if m in METRICS and (key := (f'{ds}/{arm}/{N}', m)) in check:
                        worst = max(worst, abs(a - check[key]))
    print('max deviation from saved measurement CSV across scored maps:', worst)
    with open(OUT / 'r1-scores.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)
    return rows


if __name__ == '__main__':
    collect()
