"""L0 scoring: R1 measures for the October tile cells and UC_W2048_D3 on the same benchmark queries and references."""
import csv, json, sys, time
from pathlib import Path

import numpy as np

from basemap.ruler import score as S
from experiments.ruler_20261109 import l0_data as D

L0 = D.OUT
S48 = Path('/data/latent-basemap/sandbox/openalex-scale48-20261024')
WIN = Path('/data/latent-basemap/sandbox/openalex-windows-20261024/placements/scale2m-N2-metis256-s42-tsne15_heavy-s42/micro_source10')
TILE = 'support4m-reference4m-direct512-cold1000-s42'
LABEL_METRICS = ('vote_field', 'vote_subfield', 'vote_topic')


def coordinates(m, N):
    if m == 'UC_W2048_D3':
        q = np.load(L0 / 'coords/UC_W2048_D3/query.npy'); r = np.load(L0 / 'coords/UC_W2048_D3/reference.npy', mmap_mode='r')[:N]
    elif m.startswith('L2_'):
        d = Path('/data2/latent-basemap-research/ruler-20261109/l2') / m[3:]
        q = np.load(d / 'query.npy'); r = np.load(d / 'reference.npy')[:N]
    elif m.startswith('C_'):
        d = Path('/data2/latent-basemap-research/ruler-20261109/c') / m[2:]
        q = np.load(d / 'query.npy'); r = np.load(d / 'reference.npy', mmap_mode='r')[:N]
    elif m.startswith('E_'):  # Part E cells
        d = Path('/data2/latent-basemap-research/ruler-20261109/e') / m[2:]
        q = np.load(d / 'query.npy'); r = np.load(d / 'reference.npy', mmap_mode='r')[:N]
    elif m.startswith('F_'):  # Part F cells
        d = Path('/data2/latent-basemap-research/ruler-20261109/f') / m[2:]
        q = np.load(d / 'query.npy'); r = np.load(d / 'reference.npy', mmap_mode='r')[:N]
    elif m == 'FROZEN2M_micro_source10':
        q = np.load(WIN / 'dev_queries.00000000-4096.npy')
        r = np.concatenate([np.load(WIN / f'proj_8m.{a:08d}-1000000.npy') for a in range(0, N, 1000000)])[:N]
    else:
        assert N == 4000000
        r = np.load(S48 / 'fits' / TILE / 'coordinates.f64.npy')
        q = np.load(S48 / 'placements' / TILE / 'queryrace_halving8to4/dev_queries.00000000-4096.npy') if m == 'TILE_october_saved' else \
            np.load(L0 / 'chain' / m.replace('TILE_', '') / 'queryrace_halving8to4.npy')
    assert len(q) == 4096 and len(r) == N and np.isfinite(q).all()
    return np.asarray(q, np.float64), np.asarray(r, np.float64)


def setup(N):
    qrows, qids = D.rows('dev_queries'); _, rids = D.rows('proj_8m'); rids = rids[:N]
    ctx = dict(np.load(L0 / 'context' / f'context-{N}.npz'))
    truth = S.load_truth_dir(D.TRUTH / f'projection-{N}')
    lab = np.load(L0 / 'labels.npz')
    ql = {lv: lab[f'q_{lv}'] for lv in S.LEVELS}; rl = {lv: lab[f'r_{lv}'][:N] for lv in S.LEVELS}
    return qids, rids, ctx, truth, ql, rl


class Units:
    """Unit reference vectors on demand from the float16 scratch copy."""
    def __init__(self, N):
        self.x = np.load(D.SCR / 'proj8m.f16.npy', mmap_mode='r'); self.shape = (N, 768)
    def __getitem__(self, idx):
        idx = np.asarray(idx); flat = idx.ravel(); order = np.argsort(flat, kind='stable')
        v = np.empty((len(flat), 768), np.float32); v[order] = np.asarray(self.x[flat[order]], np.float32)
        v /= np.linalg.norm(v, axis=1, keepdims=True)
        return v.reshape(*idx.shape, 768)


def embedding(N):
    p = L0 / 'per-query/_embedding' / f'{N}.npz'
    if p.exists():
        return dict(np.load(p))
    qids, rids, ctx, truth, ql, rl = setup(N)
    order = np.argsort(rids, kind='stable'); positions = order[np.searchsorted(rids[order], truth['ids'])]
    assert (rids[positions] == truth['ids']).all()
    res = S.embedding_scores(ctx, dict(offsets=truth['offsets'], positions=positions, weights=truth['weights']), np.load(L0 / 'queries.f32.npy'), ql, rl)
    p.parent.mkdir(parents=True, exist_ok=True); np.savez_compressed(p, **res)
    return res


def score(m, N):
    N = int(N); target = L0 / 'per-query' / m / f'{N}.npz'
    if target.exists():
        return
    t = time.monotonic()
    qids, rids, ctx, truth, ql, rl = setup(N)
    qm, rm = coordinates(m, N)
    res, I = S.score_map(qm, rm, rids, qids, truth, ctx, np.load(L0 / 'queries.f32.npy'), Units(N), ql, rl)
    res['top15'] = I[:, :15].astype(np.int32)
    target.parent.mkdir(parents=True, exist_ok=True); np.savez_compressed(target, **res)
    print('scored', m, N, 'B15', float(np.mean(res['B15'])), round(time.monotonic() - t), 's', flush=True)


def paired_gain(a, b, e, reps=2000, seed=20261111):
    """Retention gain mean(a)/mean(e) - mean(b)/mean(e), paired over queries, with a bootstrap interval."""
    keep = ~(np.isnan(a) | np.isnan(b) | np.isnan(e)); a, b, e = a[keep], b[keep], e[keep]
    rng = np.random.Generator(np.random.PCG64(seed)); ix = rng.integers(0, len(a), size=(reps, len(a)))
    g = (a[ix].mean(1) - b[ix].mean(1)) / e[ix].mean(1)
    return float((a.mean() - b.mean()) / e.mean()), *map(float, np.quantile(g, [.025, .975]))


def report(maps, base='UC_W2048_D3'):
    rows = []
    for N in D.TIERS:
        emb = embedding(N)
        bz = L0 / 'per-query' / base / f'{N}.npz'
        if not bz.exists():
            continue
        b = np.load(bz)
        for m in maps:
            p = L0 / 'per-query' / m / f'{N}.npz'
            if not p.exists():
                continue
            z = np.load(p)
            for k in z.files:
                if k == 'top15':
                    continue
                if k not in b.files:
                    rows.append(dict(map=m, references=N, metric=k, value=float(np.nanmean(z[k].astype(float))) * 100)); continue
                v = z[k].astype(float); row = dict(map=m, references=N, metric=k, value=float(np.nanmean(v)) * 100)
                if k in emb:
                    e = emb[k].astype(float)
                    _, _, ret, lo, hi, n = S.bootstrap_ratio(v, e)
                    g, glo, ghi = paired_gain(v, b[k].astype(float), e)
                    row.update(embedding=float(np.nanmean(e)) * 100, retention=ret * 100, retention_lo=lo * 100, retention_hi=hi * 100,
                               gain_vs_uc=g * 100, gain_lo=glo * 100, gain_hi=ghi * 100)
                else:
                    d = v - b[k].astype(float); d = d[~np.isnan(d)]
                    rng = np.random.Generator(np.random.PCG64(20261111)); ix = rng.integers(0, len(d), size=(2000, len(d)))
                    row.update(diff_vs_uc=float(d.mean()) * 100, diff_lo=float(np.quantile(d[ix].mean(1), .025)) * 100, diff_hi=float(np.quantile(d[ix].mean(1), .975)) * 100)
                rows.append(row)
    fields = ['map', 'references', 'metric', 'value', 'embedding', 'retention', 'retention_lo', 'retention_hi', 'gain_vs_uc', 'gain_lo', 'gain_hi', 'diff_vs_uc', 'diff_lo', 'diff_hi']
    with open(L0 / 'l0-scores.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fields, restval=''); w.writeheader(); w.writerows(rows)
    for r in rows:
        if r['metric'] in ('B15', 'B2000', 'R1%', 'in_top_0.1%', 'in_top_1%', 'sim_retention', *LABEL_METRICS):
            extra = f"ret {r['retention']:.1f} [{r['retention_lo']:.1f},{r['retention_hi']:.1f}] gain {r['gain_vs_uc']:+.1f} [{r['gain_lo']:+.1f},{r['gain_hi']:+.1f}]" if 'retention' in r else \
                    (f"diff {r['diff_vs_uc']:+.2f} [{r['diff_lo']:+.2f},{r['diff_hi']:+.2f}]" if 'diff_vs_uc' in r else '')
            print(f"{r['map']:28s} {r['references']//1000000}M {r['metric']:14s} {r['value']:7.2f} {extra}")
    return rows


if __name__ == '__main__':
    cmd = sys.argv[1]
    if cmd == 'score':
        for spec in sys.argv[2:]:
            m, N = spec.split('@'); score(m, int(N))
    elif cmd == 'report':
        report(sys.argv[2:])
