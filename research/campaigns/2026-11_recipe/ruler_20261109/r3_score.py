"""R3 scoring: R1 scores at 2M and 4M references for each seed fit, seed-pair agreement, spread."""
import itertools, json, sys, time
from pathlib import Path

import numpy as np

from basemap.ruler import score as S
from experiments.ruler_20261109 import r1

R3 = Path('/data2/latent-basemap-research/ruler-20261109/r3')
PHASE_A = Path('/data2/latent-basemap-research/structured-basemap-20261031/phase-a/projections')
TIERS = (2000000, 4000000)
KS = (15, 250, 2000)


def cells():
    out = []
    for ds in ('openalex', 'monet'):
        for dim, seeds in ((2, (42, 43, 44, 45)), (3, (42, 43, 44))):
            for s in seeds:
                out.append((ds, dim, s))
    return out


def coords(ds, dim, seed):
    if dim == 2 and seed == 42:  # the structured campaign's controls
        d = PHASE_A / f'{ds}-n2000000-v1/w1024-u650874'
        return np.load(d / 'queries.npy', mmap_mode='r'), np.load(d / 'reference-clean.npy', mmap_mode='r')
    d = R3 / 'fits' / f'{ds}-A2000000-w1024-d{dim}-s{seed}'
    if not (d / 'fit.json').exists():
        return None
    return np.load(d / 'query.npy', mmap_mode='r'), np.load(d / 'reference.npy', mmap_mode='r')


def score_cell(ds, dim, seed):
    c = coords(ds, dim, seed)
    if c is None:
        return
    Qv, qi, _, _ = r1.queries(ds)
    lab = r1.labels(ds)
    ql, rl = lab if lab else ({}, {})
    for N in TIERS:
        target = R3 / 'per-query' / ds / f'd{dim}-s{seed}' / f'{N}.npz'
        if target.exists():
            continue
        t = time.monotonic()
        ids = np.asarray(r1.reference_ids(ds))[:N].astype(np.int64)
        ctx = dict(np.load(r1.OUT / 'context' / ds / f'context-{N}.npz'))
        truth = r1.truth_for(ds, N, ctx)
        R = np.load(r1.NEXT / 'shared' / f'{ds}-reference/scratch/canonical.npy', mmap_mode='r')
        res, I = S.score_map(np.array(c[0][:S.DEV], np.float32), np.array(c[1][:N], np.float32), ids, qi, truth, ctx, Qv, R, ql, {k: v[:N] for k, v in rl.items()})
        res['top2000'] = I.astype(np.int32)
        target.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(target, **res)
        print('scored', ds, dim, seed, N, round(time.monotonic() - t), flush=True)


def score_all():
    for c in cells():
        score_cell(*c)


def _pair_overlap(a, b, truth_top):
    n = len(a)
    out = {}
    for k in KS:
        out[f'map_overlap@{k}'] = float(np.mean([len(np.intersect1d(a[i, :k], b[i, :k], assume_unique=True)) / k for i in range(n)]))
    ra = [np.intersect1d(truth_top[i], a[i, :15]) for i in range(n)]
    rb = [np.intersect1d(truth_top[i], b[i, :15]) for i in range(n)]
    both = np.mean([len(np.intersect1d(x, y)) for x, y in zip(ra, rb)]) / 15
    out['recovered_a'] = float(np.mean([len(x) for x in ra]) / 15)
    out['recovered_by_both'] = float(both)
    return out


def pairs():
    rows = []
    for ds in ('openalex', 'monet'):
        for dim in (2, 3):
            seeds = (42, 43, 44, 45) if dim == 2 else (42, 43, 44)
            for N in TIERS:
                loaded = {}
                for s in seeds:
                    p = R3 / 'per-query' / ds / f'd{dim}-s{s}' / f'{N}.npz'
                    if p.exists():
                        loaded[s] = np.load(p)['top2000']
                ctx = np.load(r1.OUT / 'context' / ds / f'context-{N}.npz')
                ttop = ctx['top_idx'][:, :15]
                for a, b in itertools.combinations(sorted(loaded), 2):
                    r = _pair_overlap(loaded[a], loaded[b], ttop)
                    rows.append(dict(dataset=ds, dimension=dim, references=N, seed_a=a, seed_b=b, **r))
                    print(rows[-1], flush=True)
    (R3 / 'pairwise.json').write_text(json.dumps(rows, indent=1))


if __name__ == '__main__':
    globals()[sys.argv[1]](*sys.argv[2:])
